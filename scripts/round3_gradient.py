# Copyright (c) 2026-2027 zh
"""内容：二轮开发诊断与独立物理分叉。用法：.venv/bin/python scripts/round3_gradient.py dev 或 formal"""
import argparse
import json
from pathlib import Path
import numpy as np
from agents.supermimic.response3 import Controller
from src.round3 import protocol as design3, physics as native3
from src.round2 import protocol, physics
from src.round3.evaluation import R3
from src.round3.gradient import OUT, N_EXTRA, Previous, run, size


def dev():
    ticks = [70, 95, 115, 135, 165, 195]
    cmd, ids, spec, event = protocol.design(2, 84316, max(ticks)+6)
    schedule = np.broadcast_to(cmd, (*spec.shape[:2], 3)).copy(), ids, spec, event
    b = len(ids)
    models = {'r2_'+m: Previous(31, b, 'cpu', m) for m in ('full', 'fixed', 'bias')}
    pool = physics.Pool(size(b, len(models)), threads=8)
    run(schedule, models, pool, ticks, OUT/'dev31.npz', 'cpu')


def formal(seed, previous, lock):
    ticks = [70, 105, 130, 155, 200, 255]
    schedule = design3.design(lock['gradient']['n'], lock['gradient']['seed'])
    b = len(schedule[1])
    device = 'cuda:0'
    folder = R3/'world'/str(seed)
    cfg = lock['cfg']['wm']
    models = {'r3_'+m: Controller(folder/'pace.pt', b, device, m, **cfg) for m in ('full', 'fixed', 'bias', 'response')}
    models['r3_blind_d'] = Controller(folder/'blind_d.pt', b, device, 'full', **cfg)
    models['r2_full'] = Previous(previous, b, device, 'full')
    pool = native3.Pool(size(b, len(models)+N_EXTRA), threads=8)
    run(schedule, models, pool, ticks, OUT/f'physical_{seed}.npz', device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Physical gradient diagnostics')
    parser.add_argument('stage', choices=['dev', 'formal'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'dev':
        dev()
    else:
        lock = json.loads((R3/'lock.json').read_text())
        assert lock['seeds'] == design3.SEEDS and lock['cases'] == design3.CASES
        assert lock['gradient'] == dict(seed=design3.GRAD, n=24)
        for path, stamp in lock['weights'].items():
            st = Path(path).stat()
            assert stamp == [st.st_size, st.st_mtime_ns]
        print('design', lock['gradient'], lock['cfg']['wm'], flush=True)
        for seed, previous in zip(lock['seeds'], [31, 41, 51], strict=True):
            print('seeds', seed, previous, flush=True)
            formal(seed, previous, lock)
