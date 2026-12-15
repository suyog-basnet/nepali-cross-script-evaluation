"""Fetch pinned, public Hugging Face files without loading remote Python code."""
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    'muril': ('google/muril-base-cased', 'afd9f36c7923d54e97903922ff1b260d091d202f',
              'vocab.txt', 'pytorch_model.bin',
              'e65e3b7aaa3ce16d23fc4218783efd0417880655f8f398e6cb1a111a0de0c95f'),
    'xlmr': ('FacebookAI/xlm-roberta-base', 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089',
             'tokenizer.json', 'model.safetensors',
             '6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb'),
}


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected weights in {path}')


def fetch(name):
    repo, rev, tokenizer, weights, digest = REVISIONS[name]
    folder = ROOT / 'models' / name / rev
    folder.mkdir(parents=True, exist_ok=True)
    for filename in ['config.json', 'tokenizer_config.json', tokenizer, weights]:
        target = folder / filename
        if target.exists():
            if filename == weights:
                verify(target, digest)
            continue
        print('Fetching', repo, filename, flush=True)
        tmp = target.with_suffix('.part')
        with urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{filename}', timeout=90) as response:
            with tmp.open('wb') as f:
                shutil.copyfileobj(response, f, 1024 * 256)
        if filename == weights:
            verify(tmp, digest)
        tmp.replace(target)
    return folder


if __name__ == '__main__':
    for model in REVISIONS:
        print(fetch(model), flush=True)
