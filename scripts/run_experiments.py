"""Run a complete experiment, or reproduce the report from saved predictions."""
import argparse
import json
import os
import subprocess
import sys

from dataset import ROOT


def run(script, *args):
    command = [sys.executable, '-X', 'utf8']
    if sys.platform == 'win32':
        command.append('scripts/limited.py')
    print('Running', script, *args, flush=True)
    subprocess.run([*command, 'scripts/' + script, *args], cwd=ROOT, check=True)


def selected():
    return json.loads((ROOT / 'results/augmentation_selection.json').read_text())['selected']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--train', action='store_true', help='Rebuild data, fit all models and replace saved results')
    actions.add_argument('--rescore', action='store_true', help='Apply a new review freeze with existing models')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--verify-models', action='store_true', help='Reload every seed-42 model and verify triplets')
    checks.add_argument('--verify-all', action='store_true', help='Replay all predictions from all local checkpoints')
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ.setdefault(key, '4')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if args.train:
        run('prepare_splits.py')
        run('augment_training.py')
    run('check_splits.py', '--report')
    if args.train:
        run('baselines.py')
        run('neural.py', 'bilstm')
        for model in ('xlmr', 'muril'):
            run('cache_encoder.py', model)
            run('neural.py', model)
        run('neural.py', 'select')
        run('cache_encoder.py', selected(), 'variants')
        run('neural.py', 'augmented')
    if args.rescore:
        run('rescore.py')
    if args.verify_models or args.verify_all:
        for model in ('logreg', 'svm', 'bilstm', 'xlmr', 'muril', selected() + '_augmented'):
            run('predict.py', model, '--verify-all' if args.verify_all else '--verify')
    run('compare.py')


if __name__ == '__main__':
    main()
