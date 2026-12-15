"""Run a single Python experiment under a Windows Job Object, before importing ML libraries."""
import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import runpy
import sys
import time

import psutil


_last_check = 0


def reserve_bytes(total, fraction):
    """Optionally reserve a fixed amount of available RAM on shared machines."""
    mb = os.environ.get('EXPERIMENT_RESERVE_MB')
    if mb is None:
        return int(total * fraction)
    if int(mb) < 2048:
        raise ValueError('EXPERIMENT_RESERVE_MB must be at least 2048')
    return int(mb) * 2**20


def headroom():
    """Yield between batches if the rest of the computer is busy."""
    global _last_check
    if time.monotonic() - _last_check < 1:
        return
    for _ in range(120):
        mem = psutil.virtual_memory()
        if mem.available > reserve_bytes(mem.total, 0.24) and psutil.cpu_percent() < 72:
            _last_check = time.monotonic()
            return
        time.sleep(1)
    raise RuntimeError('System under sustained pressure, resume when resources are free')


class BasicLimits(ct.Structure):
    _fields_ = [("process_time", ct.c_longlong), ("job_time", ct.c_longlong),
                ("flags", wt.DWORD), ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t),
                ("processes", wt.DWORD), ("affinity", ct.c_size_t),
                ("priority", wt.DWORD), ("scheduling", wt.DWORD)]


class ExtendedLimits(ct.Structure):
    _fields_ = [("basic", BasicLimits), ("io", ct.c_ulonglong * 6),
                ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
                ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t)]


def enforce(min_mb=768):
    if sys.platform != "win32":
        raise RuntimeError("This resource limiter needs Windows Job Objects")
    proc = psutil.Process()
    cpus = proc.cpu_affinity()
    selected = cpus[::2][:6]
    if len(selected) > len(cpus) * 0.5:
        raise RuntimeError("At least two logical processors required")
    # Reserve 22% of RAM at launch by default. Cap the job at 4 GiB.
    for attempt in range(120):
        mem = psutil.virtual_memory()
        reserve = reserve_bytes(mem.total, 0.22)
        budget = min(4096 * 2**20, mem.available - reserve)
        if budget >= min_mb * 2**20 and psutil.cpu_percent(interval=0.25) <= 48:
            break
        if not attempt:
            print(f'Waiting for {min_mb} MiB above {reserve // 2**20} MiB reserve and CPU <=48%', flush=True)
        time.sleep(5)
    else:
        raise RuntimeError('Insufficient CPU or RAM headroom for this job')
    kernel = ct.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.restype = wt.HANDLE
    job = wt.HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ct.WinError(ct.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x10 | 0x200  # JOB_OBJECT_LIMIT_AFFINITY | JOB_OBJECT_LIMIT_JOB_MEMORY
    limits.basic.affinity = sum(1 << n for n in selected)
    limits.job_memory = budget
    # ENABLE | HARD_CAP. The rate is in hundredths of total CPU percent.
    rate = (wt.DWORD * 2)(0x1 | 0x4, 3000)
    for kind, value in [(9, limits), (15, rate)]:
        if not kernel.SetInformationJobObject(job, kind, ct.byref(value), ct.sizeof(value)):
            raise ct.WinError(ct.get_last_error())
    if not kernel.AssignProcessToJobObject(job, wt.HANDLE(-1)):
        raise ct.WinError(ct.get_last_error())
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if set(proc.cpu_affinity()) - set(selected):
        raise RuntimeError("Failed to constrain CPU affinity")
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[key] = str(len(selected))
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', TOKENIZERS_PARALLELISM='false',
                      MPLBACKEND='Agg', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    print(f'Job limits: CPU <=30%, logical CPUs {selected}, memory <= {budget // 2**20} MiB, CUDA disabled', flush=True)

    def usage():
        if kernel.QueryInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits), None):
            print(f'Peak job commit {limits.peak_job / 2**20:.0f} MiB', flush=True)
    return usage


if __name__ == '__main__':
    cpu_path = Path(__file__).resolve().parents[1] / 'models/cpu'
    if (cpu_path / 'torch').is_dir():
        sys.path.insert(0, str(cpu_path))
        # A system CUDA torchvision/torchaudio cannot link to CPU torch. This is text only.
        sys.modules['torchvision'] = None
        sys.modules['torchaudio'] = None
    minimum = int(os.environ.get('EXPERIMENT_MIN_MB', '768'))
    usage = enforce(minimum)
    start = time.monotonic()
    try:
        sys.argv = sys.argv[1:]
        sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
        runpy.run_path(sys.argv[0], run_name='__main__')
    finally:
        usage()
        print(f'Elapsed {time.monotonic()-start:.1f} seconds')
