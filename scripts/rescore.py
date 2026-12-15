"""Update controlled scores after a new freeze without refitting or changing test results."""
import gc
import json

from compare import BASELINES, NAMES, runs
from dataset import CONTROL, DATA, SPLITS, digest, load_data, read_csv, save_csv, save_json
from evaluate_consistency import RESULTS, agreement, hashes, metrics, predictions
from predict import checkpoint, infer


def rescore():
    data = load_data()
    freeze = json.loads((CONTROL / 'FROZEN.json').read_text(encoding='utf-8'))
    selected = json.loads((RESULTS / 'augmentation_selection.json').read_text())['selected']
    current = hashes()
    work = []
    for model in [*NAMES, selected + '_augmented']:
        for run in runs(model):
            folder = RESULTS / run
            cfg = json.loads((folder / 'config.json').read_text())
            if any(cfg['data_sha256'][k] != current[k] for k in SPLITS):
                raise ValueError(f'Split change requires retraining {run}')
            if cfg.get('augmentation') and cfg['variant_sha256'] != digest(DATA / 'augmented/train_variants.csv'):
                raise ValueError(f'Training variants changed for {run}')
            if (cfg['data_sha256'] == current and cfg['provisional'] == freeze['provisional'] and
                    cfg['human_verified'] == freeze['human_verified']):
                continue
            old = read_csv(folder / 'predictions_triplets.csv')
            by_text = {r['text']: r['predicted_sentiment'] for r in old}
            texts = [r['text'] for r in data['triplets'] if r['text'] not in by_text]
            if texts and model not in BASELINES and not checkpoint(model, cfg['seed']).is_file():
                raise FileNotFoundError(f'Retrain {run} to recover its local checkpoint for new texts')
            work.append((run, model, cfg, by_text, texts))

    # Finish inference for all runs before updating any versioned result.
    for run, model, cfg, by_text, texts in work:
        if texts:
            labels = infer(model, texts, cfg['seed'])
            by_text.update(zip(texts, labels, strict=True))
            gc.collect()
        print(run, len(texts), 'new sentences')
    for run, model, cfg, by_text, texts in work:
        folder = RESULTS / run
        rows = predictions(run, data['triplets'], [by_text[r['text']] for r in data['triplets']])
        result = json.loads((folder / 'metrics.json').read_text())
        result['triplets'] = metrics(rows)
        result['consistency'], groups = agreement(rows)
        result['provisional'] = freeze['provisional']
        cfg.update(data_sha256=current, human_verified=freeze['human_verified'], provisional=freeze['provisional'])
        save_csv(folder / 'predictions_triplets.csv', rows)
        save_csv(folder / 'triplet_groups.csv', groups)
        save_json(folder / 'metrics.json', result)
        save_json(folder / 'config.json', cfg)
    print('Refreshed controlled predictions for', len(work), 'runs')


if __name__ == '__main__':
    rescore()
