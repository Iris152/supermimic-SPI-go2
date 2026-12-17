# Copyright (c) 2026-2027 zh
"""开发、冻结、配对物理盲测和长时闭环，不能复用已有目录。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_run.py simple
随后依次指定 extend、develop、freeze、blind、long。
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from src.round2.protocol import design as old_design
from src.round3.protocol import BLIND, LONG, GRAD, SEEDS, START, T, expand, design, CASES, SEEN
from src.round3.evaluation import R2, R3, ARMS, LEGACY, FACTORS, evaluate

SIMPLE = ['baseline','feedback','raw00','raw01','raw10']
MATCHED = [code+end for code in FACTORS for end in ('','_blind_d')] + ['11_full']
CLOSED = list(LEGACY)+list(ARMS)+MATCHED
WINDOWS = [10, 20, 35]
GAINS = [.25, .5, 1., 2., 4.]
CONFIG = dict(radius=.084, weight=1., window=20)


def development(n, seed):
    # 开发只用二轮十二个分布内工况。
    c, ids, p, ev = old_design(n, seed, START+T)
    command = np.broadcast_to(c, (START+T, len(ids), 3)).copy()
    return command, ids, expand(p), ev[:, None]


def id_score(report):
    return float(np.mean(report['xy'][1:len(SEEN)]))


def simple(extend):
    target = R3/('extend' if extend else 'simple')
    target.mkdir()
    scenario = development(16, 145307)
    scores = json.loads((R3/'simple/choice.json').read_text())['id_scores'] if extend else {}
    for i, pi in enumerate([6., 8., 12., 20.] if extend else GAINS):
        stats = evaluate(target, 'feedback', i, 16, scenario, dict(wm=CONFIG, pi=pi), save=False)
        scores[str(pi)] = id_score(stats)
    choice = float(min(scores, key=scores.__getitem__))
    (target/'choice.json').write_text(json.dumps(dict(gain=choice, id_scores=scores), indent=2))


def develop():
    folder = R3/'dev'
    folder.mkdir()
    scenario = development(12, 145308)
    pi = json.loads((R3/'extend/choice.json').read_text())['gain']
    records = []
    for w in WINDOWS:
        cfg = dict(wm=dict(CONFIG, window=w), pi=pi)
        path = folder/str(w)
        path.mkdir()
        full = [evaluate(path, 'full', seed, 12, scenario, cfg, save=False) for seed in SEEDS]
        records.append(dict(window=w, linear=np.mean([id_score(x) for x in full]),
                            falls=sum(sum(x['fall'][:12]) for x in full)))
    chosen = min(records, key=lambda x: (x['falls'], x['linear']))['window']
    cfg = dict(wm=dict(CONFIG, window=chosen), pi=pi)
    # 独立于选窗数据确认梯度、历史及预算消融可以正常闭环。
    scenario = development(12, 145309)
    for name in ('baseline','r2_full','r2_equal','feedback','fixed','bias','response','old_grad','full','blind_d','frame'):
        evaluate(folder, name, SEEDS[0], 12, scenario, cfg, save=False)
    (folder/'choice.json').write_text(json.dumps(dict(candidates=records, selected=cfg), indent=2))


def freeze():
    cfg = json.loads((R3/'dev/choice.json').read_text())['selected']
    files = [R3/'world'/str(s)/(arm+'.pt') for s in SEEDS for arm in ('pace','blind_d','frame')]
    files += [R3/'actors'/str(s)/(f+'.pt') for s in SEEDS for f in FACTORS]
    files += [R2/'actor.pt', R2/'blind/lock.json']+[R2/'models'/str(s)/'plain/student.pt' for s in (31,41,51)]
    meta = {str(f): [f.stat().st_size, f.stat().st_mtime_ns] for f in files}
    lock = dict(methods=SIMPLE+CLOSED, seeds=SEEDS, cfg=cfg, weights=meta, cases=CASES,
                closed=dict(seed=BLIND, n=64, horizon=T), long=dict(seed=LONG, n=8, horizon=1500),
                gradient=dict(seed=GRAD, n=24), primary=['full','fixed','bias','r2_full','blind_d'],
                recovery=dict(window=4, threshold=.035, horizon=45), bootstrap=4000)
    with (R3/'lock.json').open('x') as stream:
        json.dump(lock, stream, indent=2)
    print('locked', cfg, flush=True)


def test(long):
    lock = json.loads((R3/'lock.json').read_text())
    for f, stamp in lock['weights'].items():
        stat = Path(f).stat()
        assert stamp == [stat.st_size, stat.st_mtime_ns]
    stage = 'long' if long else 'closed'
    target = R3/stage
    target.mkdir()
    n = lock[stage]['n']
    schedule = design(n, lock[stage]['seed'], START+lock[stage]['horizon'], varying=long)
    methods = ['baseline','feedback','r2_full','fixed','full'] if long else lock['methods']
    for name in methods:
        seeds = SEEDS[:1] if name in SIMPLE else SEEDS
        for seed in seeds:
            evaluate(target, name, seed, n, schedule, lock['cfg'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['simple','extend','develop','freeze','blind','long'])
    stage = parser.parse_args().stage
    if stage in ('simple','extend'):
        simple(stage=='extend')
    elif stage == 'develop':
        develop()
    elif stage == 'freeze':
        freeze()
    else:
        test(stage == 'long')
