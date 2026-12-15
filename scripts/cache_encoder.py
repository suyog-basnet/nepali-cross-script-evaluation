"""Run frozen transformer blocks once. Save the token states for last-block fine-tuning."""
import argparse
import gc
import json
import time
import warnings

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.utils import logging

from dataset import DATA, ROOT, SPLITS, TRIPLETS, digest, load_data, read_csv, save_json
from fetch_models import REVISIONS, fetch
from limited import headroom


VARIANTS = DATA / 'augmented/train_variants.csv'
MAX_LEN = 128


def cache_dir(name):
    return ROOT / 'models' / 'states' / name


def inputs(name, split):
    path = {**SPLITS, 'triplets': TRIPLETS, 'variants': VARIANTS}[split]
    return {'sha256': digest(path), 'model_revision': REVISIONS[name][1], 'max_tokens': MAX_LEN}


@torch.inference_mode()
def state_batches(model, tokenizer, texts, max_length=MAX_LEN):
    """Use identical length buckets and attention masks for caching and fresh inference."""
    ids = tokenizer(texts, truncation=True, max_length=max_length,
                    return_attention_mask=False, return_token_type_ids=False)['input_ids']
    order = sorted(range(len(texts)), key=lambda n: len(ids[n]))
    lengths = [len(ids[n]) for n in order]
    start = 0
    while start < len(order):
        headroom()
        end = min(start + 48, len(order))
        while (end - start) * lengths[end-1] > 1152 and end > start + 1:
            end -= 1
        tokens = [torch.tensor(ids[i]) for i in order[start:end]]
        batch = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True,
                                                padding_value=tokenizer.pad_token_id)
        mask = torch.arange(batch.shape[1])[None, :] < torch.tensor(lengths[start:end])[:, None]
        states = model(input_ids=batch, attention_mask=mask.long()).last_hidden_state[mask]
        if not torch.isfinite(states).all():
            raise ValueError('Invalid hidden state')
        yield order[start:end], lengths[start:end], states.half().numpy()
        start = end


def encode(model, tokenizer, rows, folder, split, spec):
    t0 = time.monotonic()
    order, lengths = [], []
    target = folder / f'{split}.f16'
    temp = target.with_suffix('.partial')
    print(split, len(rows), 'rows', flush=True)
    with temp.open('wb') as f:
        for indices, sizes, states in state_batches(model, tokenizer, [r['text'] for r in rows]):
            order.extend(indices)
            lengths.extend(sizes)
            states.tofile(f)
    temp.replace(target)
    seconds = round(time.monotonic() - t0, 2)
    save_json(folder / f'{split}.json', dict(spec=spec, order=order, lengths=lengths, seconds=seconds))
    print(f'{split} cached {sum(lengths)} tokens in {seconds}s', flush=True)


def encoder(name):
    """Memory-map XLM-R weights to avoid copying its entire vocabulary at load."""
    path = fetch(name)
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    if name == 'xlmr':
        # Windows reserves commit for a copy-on-write mapping of the entire model.
        # Read-only views keep the verified frozen tensors file-backed instead.
        weights = path / 'model.safetensors'
        with weights.open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(size))
        buf = np.memmap(weights, mode='r', offset=8+size, dtype=np.uint8)
        state = {}
        for key, spec in header.items():
            if not key.startswith(('roberta.embeddings.', 'roberta.encoder.')):
                continue
            if spec['dtype'] != 'F32':
                raise ValueError('Unexpected type in pinned XLM-R weights')
            begin, end = spec['data_offsets']
            array = buf[begin:end].view('<f4').reshape(spec['shape'])
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
                state[key.removeprefix('roberta.')] = torch.from_numpy(array)
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        with torch.device('meta'):
            model = AutoModel.from_config(cfg, add_pooling_layer=False)
        model.load_state_dict(state, strict=True, assign=True)
        # Non-persistent buffers are absent from the checkpoint.
        model.embeddings.position_ids = torch.arange(cfg.max_position_embeddings).unsqueeze(0)
        model.embeddings.token_type_ids = torch.zeros_like(model.embeddings.position_ids)
        model.requires_grad_(False)
    else:
        model, info = AutoModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False,
                                              output_loading_info=True, weights_only=True)
        if info['missing_keys'] or info['mismatched_keys'] or info['error_msgs']:
            raise RuntimeError(str(info))
    model.eval()
    return model, AutoTokenizer.from_pretrained(path, local_files_only=True)


def build(name, splits):
    folder = cache_dir(name)
    folder.mkdir(exist_ok=True, parents=True)
    work = []
    for split in splits:
        meta = folder / f'{split}.json'
        if meta.exists() and (folder / f'{split}.f16').exists() and (folder / 'last.pt').exists():
            if json.loads(meta.read_text())['spec'] == inputs(name, split):
                continue
        work.append(split)
    if not work:
        print('All requested states are cached')
        return
    model, tokenizer = encoder(name)
    last_layer = model.encoder.layer.pop(-1)
    torch.save(last_layer.state_dict(), folder / 'last.pt')
    del last_layer
    gc.collect()
    data = load_data()
    if 'variants' in work:
        data['variants'] = read_csv(VARIANTS)
    for split in work:
        encode(model, tokenizer, data[split], folder, split, inputs(name, split))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=REVISIONS)
    parser.add_argument('splits', nargs='*', default=['train', 'validation', 'test', 'triplets'])
    args = parser.parse_args()
    build(args.model, args.splits)
