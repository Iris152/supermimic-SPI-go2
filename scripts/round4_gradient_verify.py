# Copyright (c) 2026-2027 zh
"""独立无分叉回放，核对指令、拨动方向、导数与收益。
用法：.venv/bin/python scripts/round4_gradient_verify.py formal
"""
import argparse
import csv

import numpy as np

from scripts.round4_gradient import fixed_iterations
from src.round2.evaluation import physical_cost
from src.round4.gradient import OUT, K, STEP, MAG, GRAD_LOCK, DEV_CASES, aligned
from src.round4.physics import Pool
from src.round4.protocol import START, SEEDS, CASES, schedule


def replay(trajectory, ids, params, packets, fresh):
    """仅根据母轨迹逐拍初始动作与实际修正重放一次，不执行任何 fork。"""
    pool = Pool(len(ids), threads=4)
    x, _, _ = pool.advance(params[0], seeds=ids)
    for t, row in enumerate(trajectory):
        np.testing.assert_array_equal(x, row[:, :62])
        if t >= START:
            np.testing.assert_array_equal(pool.telemetry(len(ids)), packets[t-START])
            np.testing.assert_array_equal(pool.fresh(len(ids)), fresh[t-START])
        x, y, _ = pool.advance(params[t], row[:, 62:74]+row[:, 74:86])
        np.testing.assert_array_equal(y, row[:, 86:])
    pool.close()


def direction(v):
    return MAG*v/np.max(abs(v), axis=-1, keepdims=True)


def audit_step(directory, t, i, tr, command, stats):
    with np.load(directory/f'step_{t}.npz') as f:
        d = dict(f)
    assert all(np.isfinite(v).all() for v in d.values())
    b, m = d['grad'].shape[:2]
    y = d['truth']
    np.testing.assert_array_equal(y[:, 0], y[:, 1])
    assert y.shape==(b, K+3*m+2, 6, 22)
    np.testing.assert_array_equal(tr[t, :, 74:86], d['u'][:, K])
    np.testing.assert_array_equal(tr[t-1, :, 74:86], d['last'])
    np.testing.assert_array_equal(d['command'], command)
    np.testing.assert_array_equal(y[:, K, 0, :17], tr[t, :, 86:103])
    np.testing.assert_array_equal(d['motor'][:, :, -1, 12:], y[:, [0, *range(K-24, K)], 0, 5:17])
    np.testing.assert_array_equal(d['u'][:, :2], 0.)
    pattern = np.concatenate([sign*h*np.eye(12) for h in STEP for sign in (1,-1)])
    np.testing.assert_allclose(d['u'][:, 2:K], np.broadcast_to(pattern, (b,K-2,12)), atol=1.e-8)
    raw = -d['grad'].astype(float)
    jac = d['actor_jac'].astype(float)
    p = jac @ np.linalg.pinv(jac)
    np.testing.assert_allclose(d['u'][:, K+m:K+2*m], direction(raw), atol=1.e-7)
    np.testing.assert_allclose(d['u'][:, K+2*m:K+3*m], direction(raw@p), atol=2.e-5)
    cmd, last = command.astype(float), d['last'].astype(float)
    def loss(a, x):
        cost = physical_cost(x, cmd, a, last)
        xy = np.sqrt(np.mean((x[..., :2]-cmd[:, None, :2])**2, axis=(1, 2)))
        return cost, xy
    c0, v0 = loss(np.zeros_like(last), y[:, 0, :, :17].astype(float))
    for j in range(m):
        p0, q0 = loss(np.zeros_like(last), d['pred'][:, j, 0].astype(float))
        for k, name in enumerate(('chosen','equal','tangent')):
            col = K+k*m+j
            a = d['u'][:, col].astype(float)
            c, v = loss(a, y[:, col, :, :17].astype(float))
            p1, q1 = loss(a, d['pred'][:, j, K+k].astype(float))
            for suffix, actual in [('',c0-c), ('_xy',v0-v), ('_hat',p0-p1), ('_xy_hat',q0-q1)]:
                np.testing.assert_allclose(stats[name+suffix][i, :, j], actual, atol=1.e-11)
    for k, name in enumerate(('pi','pi_equal')):
        a = d['u'][:, k-2].astype(float)
        c, v = loss(a, y[:, k-2, :, :17].astype(float))
        np.testing.assert_allclose(stats[name][i], c0-c, atol=1.e-11)
        np.testing.assert_allclose(stats[name+'_xy'][i], v0-v, atol=1.e-11)


def verify(folder, seeds, references):
    with (folder/'summary.csv').open() as stream:
        summary = {(r['seed'], r['model']): r for r in csv.DictReader(stream) if r['group']=='all'}
    prefix = []
    for seed in seeds:
        collection, phases = [], []
        for subdir, specification, times in references:
            directory = folder/str(seed)/subdir
            with np.load(directory/'mother.npz') as data, np.load(directory/'sample.npz') as result:
                for key, value in zip(('cmd','ids','params','events'), specification, strict=True):
                    np.testing.assert_array_equal(data[key], value)
                np.testing.assert_array_equal(data['ticks'], times)
                np.testing.assert_array_equal(data['steps'], STEP)
                if len(seeds)>1:
                    np.testing.assert_array_equal(data['names'], GRAD_LOCK['methods'])
                stats = dict(result)
                tr = data['trajectory']
                cmd, ids, p, _ = specification
                replay(tr, ids, p, data['packets'], data['fresh'])
                for i, t in enumerate(times):
                    audit_step(directory, t, i, tr, cmd[t], stats)
                if seed==seeds[0]:
                    prefix.append(tr[:START].copy())
                else:
                    np.testing.assert_array_equal(prefix[int(subdir)], tr[:START])
                names = data['names']
                collection.append(stats)
                phases.extend(list(np.array(times)%30))
            print('verified', seed, subdir, len(ids), len(times), flush=True)
        if len(references)>1:
            np.testing.assert_array_equal(np.bincount(phases, minlength=30), 2)
        for j, name in enumerate(names):
            row = summary[str(seed), name]
            for key in ('chosen', 'chosen_xy', 'j3', 'cosine', 'accepted', 'equal', 'tangent'):
                value = np.mean([each[key][..., j].mean() for each in collection])
                np.testing.assert_allclose(float(row[key]), value, atol=1.e-11)
        print('verified all phases', seed, flush=True)


def main(stage):
    if stage=='dev':
        verify(OUT/stage, [301], [('', schedule(4, 49017, cases=DEV_CASES), [80,110,123,134,153,203,275])])
        return
    if stage=='formal':
        seeds, cases = SEEDS, CASES
        spec = schedule(GRAD_LOCK['n'], GRAD_LOCK['seed'])
    else:
        seeds, cases = [301], DEV_CASES
        spec = schedule(12, 49017, cases=DEV_CASES)
    reference = [(str(i), data, times) for i, data, times in aligned(spec, cases)]
    verify(OUT/stage, seeds, reference)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Verify gradient experiments')
    parser.add_argument('stage', choices=['dev', 'phase', 'solver', 'formal'])
    stage = parser.parse_args().stage
    if stage=='solver':
        from unittest.mock import patch
        with patch('src.round4.physics.make_model', fixed_iterations):
            main(stage)
    else:
        main(stage)
