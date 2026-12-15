"""Predict new sentences or replay held-out predictions directly from fitted weights."""
import argparse
import json

import numpy as np

from dataset import ROOT, SEEDS, SPLITS, digest, load_data, read_csv
from evaluate_consistency import ARTIFACTS, RESULTS, verify_run


def checkpoint(name, seed):
    folder = ARTIFACTS if seed == SEEDS[0] else ROOT / 'checkpoints'
    return folder / name / f'{seed}.safetensors'


def run_path(name, seed):
    if name in ('logreg', 'svm'):
        from baselines import run_name
        return run_name(name, seed)
    return f'{name}/seed_{seed}'


def infer_seeds(name, text, seeds):
    """Encode the input once per model. No saved predictions or cached states are inputs."""
    if not text or any(not x.strip() for x in text):
        raise ValueError('Provide nonempty sentences')
    configs = [json.loads((RESULTS / run_path(name, seed) / 'config.json').read_text(encoding='utf-8'))
               for seed in seeds]
    cfg = configs[0]
    shared = ('model', 'max_tokens', 'revision', 'selected_features', 'labels', 'data_sha256')
    for seed, config in zip(seeds, configs, strict=True):
        if seed != config['seed'] or any(config.get(k) != cfg.get(k) for k in shared):
            raise ValueError(f'Incompatible settings for {name} seed {seed}')
    if digest(SPLITS['train']) != cfg['data_sha256']['train']:
        raise ValueError('Training data changed. Rebuild splits or retrain first.')
    if name in ('logreg', 'svm'):
        from baselines import vectorizer, weight_path
        vec = vectorizer(cfg['selected_features'])
        vec.fit([r['text'] for r in read_csv(SPLITS['train'])])
        features = vec.transform(text)
        for seed in seeds:
            with np.load(weight_path(name, seed), allow_pickle=False) as weights:
                if str(weights['features']) != cfg['selected_features'] or weights['labels'].tolist() != cfg['labels']:
                    raise ValueError(f'Unexpected feature or label order for {name} seed {seed}')
                logits = features @ weights['weights'].T + weights['bias']
                yield seed, weights['labels'][logits.argmax(1)].tolist()
        return

    import torch
    from safetensors.torch import load_file
    from neural import BiLSTM, FinalBlock, predict
    if name == 'bilstm':
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(ARTIFACTS / name / 'tokenizer.json'))
        model = BiLSTM(tokenizer.get_vocab_size())
        features = [torch.tensor(seq.ids) for seq in tokenizer.encode_batch(text)]
    else:
        from cache_encoder import encoder, state_batches
        from fetch_models import REVISIONS
        if cfg['revision'] != REVISIONS[cfg['model']][1]:
            raise ValueError('Pretrained revision mismatch')
        base, tokenizer = encoder(cfg['model'])
        base.encoder.layer.pop(-1)
        features = [None] * len(text)
        for indices, sizes, states in state_batches(base, tokenizer, text, cfg['max_tokens']):
            offset = 0
            for i, size in zip(indices, sizes, strict=True):
                features[i] = states[offset:offset + size]
                offset += size
        del base
        model = FinalBlock(cfg['model'], pretrained=False)
    for seed in seeds:
        model.load_state_dict(load_file(checkpoint(name, seed)))
        yield seed, predict(model, features)


def infer(name, text, seed=SEEDS[0]):
    return next(infer_seeds(name, text, [seed]))[1]


def verify(name, all_runs=False):
    data = load_data()
    seeds = SEEDS if all_runs else SEEDS[:1]
    saved = {seed: verify_run(run_path(name, seed), data) for seed in seeds}
    for split in (('validation', 'test', 'triplets') if all_runs else ('triplets',)):
        texts = [r['text'] for r in data[split]]
        for seed, actual in infer_seeds(name, texts, seeds):
            expected = [r['predicted_sentiment'] for r in saved[seed][split]]
            if actual != expected:
                raise ValueError(f'{name} seed {seed}: reloaded {split} predictions differ from saved results')
            print(name, seed, 'verified', len(actual), split, 'predictions', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['logreg','svm','bilstm','xlmr','muril','xlmr_augmented','muril_augmented'])
    parser.add_argument('text', nargs='*')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--verify', action='store_true', help='Re-predict the seed-42 triplets')
    checks.add_argument('--verify-all', action='store_true', help='Re-predict all held-out rows for every seed')
    args = parser.parse_args()
    if args.verify or args.verify_all:
        verify(args.model, args.verify_all)
    else:
        print(json.dumps(infer(args.model, args.text)))
