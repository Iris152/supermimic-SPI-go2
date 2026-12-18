# Copyright (c) 2026-2027 zh
"""同母物理分叉入口。用法：.venv/bin/python scripts/round4_gradient.py dev 或 formal"""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

from src.round4 import protocol
from src.round4.gradient import DEV_CASES, GRAD_LOCK, METHODS, OUT, aligned, run


def dev(folder):
    from src.round3.evaluation import setup
    cfg = json.loads(Path('logs/round3/lock.json').read_text())['cfg']
    schedule = protocol.schedule(4, 49017, cases=DEV_CASES)
    arms = {name: setup(name, 301, len(schedule[1]), 'cpu', cfg)[:2]
            for name in ('full', 'fixed', 'feedback')}
    models = {'r3_'+k: arms[k] for k in ('full', 'fixed')}
    run(schedule, DEV_CASES, models, arms['feedback'], [80,110,123,134,153,203,275], folder/'301', 'cpu', 4)


def phase(folder):
    """独立开发诊断，检验固定少量时刻是否受到步态相位混杂。"""
    from src.round3.evaluation import setup
    cfg = json.loads(Path('logs/round3/lock.json').read_text())['cfg']
    schedule = protocol.schedule(12, 49017, cases=DEV_CASES)
    for i, subset, times in aligned(schedule, DEV_CASES):
        arms = {name: setup(name, 301, len(subset[1]), 'cpu', cfg)[:2]
                for name in ('full', 'fixed', 'feedback')}
        models = {'r3_'+k: arms[k] for k in ('full', 'fixed')}
        run(subset, DEV_CASES, models, arms['feedback'], times, folder/'301'/str(i), 'cpu', 4)


def fixed_iterations():
    from src.round2.physics import make_model
    m = make_model()
    m.opt.tolerance = 0.
    return m


def formal(folder):
    from src.round4.evaluation import setup
    lock = json.loads(Path('logs/round4/lock.json').read_text())
    spec = lock['gradient']
    assert spec == GRAD_LOCK and lock['seeds']==protocol.SEEDS and lock['cases']==protocol.CASES
    for path, stamp in lock['weights'].items():
        st = Path(path).stat()
        assert stamp==[st.st_size, st.st_mtime_ns], path
    schedule = protocol.schedule(spec['n'], spec['seed'])
    for seed in protocol.SEEDS:
        print('training seed', seed, flush=True)
        for i, subset, times in aligned(schedule, protocol.CASES):
            arms = {name: setup(name, seed, len(subset[1]), 'cuda', lock['cfg'])[:2]
                    for name in [*METHODS, 'feedback']}
            reference = arms.pop('feedback')
            run(subset, protocol.CASES, arms, reference, times, folder/str(seed)/str(i), 'cuda', 8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Physical gradient diagnostics')
    parser.add_argument('stage', choices=['dev', 'phase', 'solver', 'formal'])
    args = parser.parse_args()
    started = time.monotonic()
    if args.stage == 'dev':
        dev(OUT/'dev')
    elif args.stage == 'phase':
        phase(OUT/'phase')
    elif args.stage == 'solver':
        # 只在开发诊断中禁止求解器提前停止。两协议自初态分别演化。
        with patch('src.round4.physics.make_model', fixed_iterations):
            phase(OUT/'solver')
    else:
        formal(OUT/'formal')
    print('elapsed', time.monotonic()-started, flush=True)
