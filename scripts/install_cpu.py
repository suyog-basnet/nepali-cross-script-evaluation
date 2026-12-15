"""Use a CPU-only torch wheel locally without changing the existing GPU environment."""
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    target = Path(__file__).resolve().parents[1] / 'models/cpu'
    if sys.version_info[:2] != (3, 14) or sys.platform != 'win32':
        raise SystemExit('The optional local CPU wheel is for Python 3.14 on Windows x64')
    if not (target / 'torch').exists():
        subprocess.run([sys.executable, '-m', 'pip', '--disable-pip-version-check', 'install',
                        '--no-cache-dir', '--no-deps', '--no-compile', '--target', str(target),
                        'https://download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp314-cp314-win_amd64.whl'
                        '#sha256=8c145170f1ad54edd1ef1da3c872a4a8ada202e24894893df4ed2fc75a8322af'], check=True)
