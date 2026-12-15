"""Train a subword BiLSTM or tune the final transformer block on cached token states."""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from dataset import LABELS, ROOT, SEEDS, load_data, read_csv, save_json
from evaluate_consistency import ARTIFACTS, RESULTS, export, hashes, scores
from limited import headroom


def train_tokenizer(rows):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=8000, min_frequency=3, show_progress=False,
                                  special_tokens=['<pad>', '<unk>'])
    tok.train_from_iterator((r['text'] for r in rows), trainer=trainer)
    tok.enable_truncation(max_length=128)
    return tok


class BiLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.dropout = nn.Dropout(0.3)
        self.rnn = nn.LSTM(128, 96, bidirectional=True, batch_first=True)
        self.head = nn.Linear(384, len(LABELS))

    def forward(self, tokens, lengths):
        x = self.dropout(self.embedding(tokens))
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        output, _ = self.rnn(packed)
        states, _ = pad_packed_sequence(output, batch_first=True)
        valid = torch.arange(states.shape[1])[None, :] < lengths[:, None]
        mean = states.sum(dim=1) / lengths[:, None]
        maximum = states.masked_fill(~valid[..., None], -torch.inf).amax(dim=1)
        return self.head(self.dropout(torch.cat((mean, maximum), dim=-1)))


class FinalBlock(nn.Module):
    def __init__(self, name, pretrained=True):
        super().__init__()
        from transformers import AutoConfig
        from transformers.models.bert.modeling_bert import BertLayer
        from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaLayer
        from cache_encoder import cache_dir
        from fetch_models import REVISIONS
        cfg = AutoConfig.from_pretrained(ROOT / 'models' / name / REVISIONS[name][1], local_files_only=True)
        cfg._attn_implementation = 'sdpa'
        layer = BertLayer if name == 'muril' else XLMRobertaLayer
        self.layer = layer(cfg, layer_idx=cfg.num_hidden_layers - 1)
        if pretrained:
            self.layer.load_state_dict(torch.load(cache_dir(name) / 'last.pt', weights_only=True, map_location='cpu'))
        self.head = nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Dropout(0.2),
                                  nn.Linear(cfg.hidden_size, len(LABELS)))

    def forward(self, states, lengths):
        mask = torch.arange(states.shape[1])[None, :] < lengths[:, None]
        # Pad keys out of attention and exclude padding from the sentence mean.
        output = self.layer(states.float(), attention_mask=mask[:, None, None, :])
        pooled = (output * mask[:, :, None]).sum(1) / lengths[:, None]
        return self.head(pooled)


def cached(name, split, size):
    from cache_encoder import cache_dir, inputs
    folder = cache_dir(name)
    meta = json.loads((folder / f'{split}.json').read_text())
    if meta['spec'] != inputs(name, split) or sorted(meta['order']) != list(range(size)):
        raise ValueError(f'Stale {name} states for {split}. Run cache_encoder.py again.')
    weights = np.memmap(folder / f'{split}.f16', dtype=np.float16, mode='r').reshape(-1, 768)
    if sum(meta['lengths']) != len(weights):
        raise ValueError('Incomplete token state file')
    offset = 0
    sequences = [None] * size
    for idx, length in zip(meta['order'], meta['lengths'], strict=True):
        sequences[idx] = weights[offset:offset+length]
        offset += length
    return sequences


def batches(features, batch_size, rng=None):
    # Shuffled length buckets limit padding without imposing a curriculum.
    order = list(range(len(features)))
    if rng:
        rng.shuffle(order)
    order.sort(key=lambda i: len(features[i]))
    bucketed = [order[i:i+batch_size] for i in range(0, len(order), batch_size)]
    if rng:
        rng.shuffle(bucketed)
    for ids in bucketed:
        headroom()
        items = [features[i] for i in ids]
        lengths = torch.tensor([len(x) for x in items])
        if isinstance(items[0], np.ndarray):
            batch = np.zeros((len(items), max(map(len, items)), 768), dtype=np.float32)
            for n, seq in enumerate(items):
                batch[n, :len(seq)] = seq
            yield ids, torch.from_numpy(batch), lengths
        else:
            yield ids, pad_sequence(items, batch_first=True), lengths


@torch.inference_mode()
def predict(model, features):
    model.eval()
    output = [None] * len(features)
    for ids, x, sizes in batches(features, 48):
        logits = model(x, sizes)
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite prediction')
        for idx, label in zip(ids, logits.argmax(dim=1).tolist()):
            output[idx] = LABELS[label]
    return output


def train_seed(name, seed, data, features, vocab_size, augmented):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = BiLSTM(vocab_size) if name == 'bilstm' else FinalBlock(name)
    run = name + ('_augmented' if augmented else '')
    output = ARTIFACTS / run
    output.mkdir(parents=True, exist_ok=True)
    # Keep each best model locally and publish one predeclared seed per architecture.
    checkpoint = (output if seed == SEEDS[0] else ROOT / 'checkpoints' / run) / f'{seed}.safetensors'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if name == 'bilstm':
        epochs, batch_size, patience = 12, 64, 3
        optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, foreach=False)
        options = dict(vocab_size=vocab_size, embedding=128, hidden=96, dropout=0.3, lr=0.002)
    else:
        import transformers
        from fetch_models import REVISIONS
        epochs, batch_size, patience = 3, 48, 2
        optim = torch.optim.AdamW([{'params': model.layer.parameters(), 'lr': 5e-5},
                                   {'params': model.head.parameters(), 'lr': 0.001}],
                                  weight_decay=0.01, foreach=False)
        options = dict(encoder=REVISIONS[name][0], revision=REVISIONS[name][1], frozen_blocks=11,
                       tuned_blocks=1, dropout=0.2, layer_lr=5e-5, head_lr=0.001,
                       transformers=transformers.__version__, cache_dtype='float16')
    labels = torch.tensor([LABELS.index(r['sentiment']) for r in data['train']])
    truth = [r['sentiment'] for r in data['validation']]
    config = dict(model=name, seed=seed, device='cpu', torch=str(torch.__version__),
                  n_train=len(labels), max_tokens=128, augmentation=augmented, max_epochs=epochs,
                  patience=patience, batch_size=batch_size, optimizer='AdamW', weight_decay=0.01,
                  parameters=sum(p.numel() for p in model.parameters()), **options)
    history, best, best_epoch = [], -1, 0
    for epoch in range(1, epochs+1):
        start = time.monotonic()
        model.train()
        total, correct = 0., 0
        for ids, x, sizes in batches(features['train'], batch_size, rng):
            optim.zero_grad(set_to_none=True)
            y = labels[ids]
            logits = model(x, sizes)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
            optim.step()
            total += loss.item() * len(y)
            correct += int((logits.detach().argmax(1) == y).sum())
        val = scores(truth, predict(model, features['validation']))
        record = dict(epoch=epoch, train_loss=total/len(labels), train_accuracy=correct/len(labels),
                      val_accuracy=val['accuracy'], val_macro_f1=val['macro_f1'],
                      seconds=round(time.monotonic()-start, 2))
        print(run, seed, record, flush=True)
        history.append(record)
        if val['macro_f1'] > best:
            best, best_epoch = val['macro_f1'], epoch
            save_file(model.state_dict(), checkpoint)
        elif epoch-best_epoch >= patience:
            break
    config['best_epoch'] = best_epoch
    model.load_state_dict(load_file(checkpoint))
    pred = {k: predict(model, features[k]) for k in ('validation', 'test', 'triplets')}
    if scores(truth, pred['validation'])['macro_f1'] != best:
        raise ValueError('Checkpoint reload did not reproduce validation predictions')
    export(f'{run}/seed_{seed}', config, data, pred, history)


def selected_transformer():
    # No test scores or triplet predictions participate in this choice.
    per_model = {}
    for name in ('muril', 'xlmr'):
        values = []
        for seed in SEEDS:
            folder = RESULTS / name / f'seed_{seed}'
            if json.loads((folder / 'config.json').read_text())['data_sha256'] != hashes():
                raise ValueError(f'Stale experiment {name} {seed}')
            values.append(max(float(r['val_macro_f1']) for r in read_csv(folder / 'training_history.csv')))
        per_model[name] = float(np.mean(values))
    winner = max(per_model, key=per_model.get)
    save_json(RESULTS / 'augmentation_selection.json', {'validation_macro_f1': per_model, 'selected': winner})
    return winner


def train(name, seeds, augmented=False):
    data = load_data()
    vocab_size = None
    if name == 'bilstm':
        tokenizer = train_tokenizer(data['train'])
        vocab_size = tokenizer.get_vocab_size()
        folder = ARTIFACTS / name
        folder.mkdir(exist_ok=True, parents=True)
        tokenizer.save(str(folder / 'tokenizer.json'))
        features = {k: [torch.tensor(item.ids) for item in tokenizer.encode_batch([r['text'] for r in rs])]
                    for k, rs in data.items()}
    else:
        features = {k: cached(name, k, len(rs)) for k, rs in data.items()}
    if augmented:
        from augment_training import variants
        from cache_encoder import VARIANTS
        extra = read_csv(VARIANTS)
        if extra != variants(data['train']):
            raise ValueError('Stale augmentation')
        features['train'] += cached(name, 'variants', len(extra))
        data['train'] += extra
    for seed in seeds:
        train_seed(name, seed, data, features, vocab_size, augmented)
        gc.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['bilstm', 'muril', 'xlmr', 'augmented', 'select'])
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    if args.model == 'select':
        print(selected_transformer())
    else:
        augmented = args.model == 'augmented'
        train(selected_transformer() if augmented else args.model, args.seeds, augmented)
