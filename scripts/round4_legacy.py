# Copyright (c) 2026-2027 zh
"""
内容：
    首轮历史检查点与配对传感 Actor 的离线分叉，另测动作时延。
用法：
    PYTHONPATH=. .venv/bin/python scripts/round4_legacy.py run
    PYTHONPATH=. .venv/bin/python scripts/round4_legacy.py stats
    PYTHONPATH=. .venv/bin/python scripts/round4_legacy.py context --device cpu
    PYTHONPATH=. .venv/bin/python scripts/round4_legacy.py context-stats
    PYTHONPATH=. .venv/bin/python scripts/round4_legacy.py decompose
    PYTHONPATH=. .venv/bin/python scripts/round4_legacy.py states --device cuda
"""

import argparse
import csv
import time

import numpy as np
from scipy.stats import rankdata
import torch

from src.round4.legacy import (OUT, ARMS, LEGACY, CONTEXT, CASES, EPS, EVENT, N_COMMON, RADIUS,
                               compile_pool, replay_initialization, simulate)

SEED = 481209
N = 64
TICKS = [EVENT+t for t in (1, 6, 14, 25, 42, 63, 88, 111)]
BOOT = 3000


def run(n, seed, ticks, filename, labels, device):
    compile_pool()
    start = time.monotonic()
    data = simulate(n, seed, ticks, 5, device, labels)
    arms = data['arms']
    elapsed = time.monotonic()-start
    assert all(np.isfinite(data[k]).all() for k in ('pred', 'grad', 'truth', 'u', 'lag'))
    np.testing.assert_allclose(abs(data['u'][:, :, N_COMMON:N_COMMON+len(arms)]).max(-1), RADIUS, atol=1e-7)
    np.savez(OUT/filename, **data)
    print('samples', len(ticks)*n*len(CASES), 'branches per sample', N_COMMON+2*len(arms),
          'seconds', elapsed, 'device', device, flush=True)


def costs(y, goal, u):
    weight = np.array([12.5, 12.5, 1.5625, .625, .625]+[.05/(12*v*v) for v in [23.7, 23.7, 45.43]*4])
    err = y-np.pad(goal, ((0, 0), (0, 14)))[:, None, None, None]
    loss = (err**2 * weight).sum(-1) @ (.95**np.arange(6))
    return loss+.44*np.mean(u*u, axis=-1), (np.mean(err[..., :2]**2, axis=(-1, -2)))**.5


def norm(x):
    return np.linalg.norm(x.reshape(*x.shape[:2], -1), axis=-1)


def rel(x, y):
    return norm(x-y)/norm(y)


def cos(x, y):
    return (x*y).reshape(*x.shape[:2], -1).sum(-1)/(norm(x)*norm(y))


def corr(x, y):
    return cos(x-x.mean(-1, keepdims=True), y-y.mean(-1, keepdims=True))


def scores(data):
    y, w, u, grad, goal, lag = (data[k].astype(np.float64) for k in ('truth', 'pred', 'u', 'grad', 'command', 'lag'))
    m = len(grad[0])
    b = len(y)
    # 物理分叉为双零、两个步长的 ±12 轴、各臂的全幅及半幅负梯度。
    # 每个模型预测为单零、较宽步长 ±12 轴及自己的全幅、半幅。
    physical, linear = costs(y[:, None, ..., :17], goal, u[:, None])
    own = np.stack([u[:, N_COMMON:N_COMMON+m], u[:, N_COMMON+m:]], 2)
    candidates = np.concatenate((np.broadcast_to(u[:, None, :1], (b, m, 1, 12)),
                                 np.broadcast_to(u[:, None, N_COMMON-24:N_COMMON], (b, m, 24, 12)),
                                 own), 2)
    forecast, _ = costs(w, goal, candidates)
    physical, linear = physical[:, 0], linear[:, 0]
    def center(x, start, epsilon):
        return (x[:, start:start+12]-x[:, start+12:start+24])[:, None]/(2*epsilon)
    jsmall, jlarge = [center(y[..., :17], 2+24*i, h) for i, h in enumerate(EPS)]
    gsmall, glarge = [center(physical, 2+24*i, h) for i, h in enumerate(EPS)]
    jac = (w[:, :, 1:13]-w[:, :, 13:25])/(2*EPS[-1])
    raw = y[:, None, 0, :, :17]
    delta = w[:, :, 0]-raw
    # 保持动作导数，替换零修正轨迹以分离代价梯度的误差来源。仅作离线计算。
    debiased, _ = costs(w-delta[:, :, None], goal, candidates)
    oracle_g = (debiased[:, :, 1:13]-debiased[:, :, 13:25])/(2*EPS[-1])
    gdiff = (forecast[:, :, 1:13]-forecast[:, :, 13:25])/(2*EPS[-1])
    change_j = rel(jlarge[..., :3], jsmall[..., :3])
    change_g = rel(glarge, gsmall)
    contact = y[..., 18:] > 1.
    switch = (contact[:, 2:N_COMMON] != contact[:, :1]).any(axis=(1, 2, 3))[:, None]
    stable = ~switch & (change_j <= .25) & (change_g <= .25)
    effect = physical[:, None, :1]-physical[:, None, N_COMMON-24:N_COMMON]
    predict = forecast[:, :, :1]-forecast[:, :, 1:25]
    best = forecast[:, :, [0, -2, -1]].argmin(-1)
    gains = {}
    for key, val in [('joint', physical), ('linear', linear)]:
        diff = val[:, :1]-val[:, N_COMMON:]
        real = np.stack((np.zeros_like(diff[:, :m]), diff[:, :m], diff[:, m:]), axis=-1)
        gains['equal_'+key] = real[:, :, 1]
        gains['picked_'+key] = np.take_along_axis(real, best[..., None], 2)[..., 0]
    v = jlarge[..., :3]
    s = jac[..., :3]
    jlag = (lag[:, :, :12]-lag[:, :, 12:])/(2*EPS[-1])
    values = dict(
        xy1=np.mean(delta[:, :, 0, :2]**2, -1)**.5, xy6=np.mean(delta[..., :2]**2, (-2, -1))**.5,
        yaw6=np.mean(delta[..., 2]**2, -1)**.5, torque6=np.mean(delta[..., 5:]**2, (-2, -1))**.5,
        j1=rel(s[..., 0, :], v[..., 0, :]), j3=rel(s, v), j3_small=rel(s, jsmall[..., :3]),
        j1_ratio=norm(s[..., 0, :])/norm(v[..., 0, :]), j3_last=rel(s[..., -1, :], v[..., -1, :]),
        grad_ratio=norm(grad)/norm(glarge), grad_err=rel(grad, glarge),
        cosine=cos(grad, glarge), cosine_small=cos(grad, gsmall),
        cosine_fd=cos(gdiff, glarge), cosine_oracle=cos(oracle_g, glarge),
        cosine_response=cos(s, v), sign=(np.sign(grad)==np.sign(glarge)).mean(-1),
        pearson=corr(predict, effect),
        spearman=corr(rankdata(predict, axis=-1), rankdata(effect, axis=-1)),
        equal_hat=forecast[:, :, 0]-forecast[:, :, -2],
        hurt_joint=gains['equal_joint']<0, hurt_linear=gains['equal_linear']<0, release=best>0,
        picked_hurt=(best>0) & (gains['picked_joint']<0),
        **gains)
    for j in range(4):
        values['j1_lag'+str(j)] = rel(s[..., 0, :], jlag[:, j:j+1])
    values['j1_mix'] = rel(s[..., 0, :], jlag.mean(1, keepdims=True))
    for j in range(6):
        values['xy_step'+str(j+1)] = np.mean(delta[:, :, j, :2]**2, -1)**.5
        values['response_step'+str(j+1)] = rel(s[..., j, :], v[..., j, :])
    flags = dict(unsteady_j=change_j>.25, unsteady_g=change_g>.25, switch=switch, stable=stable,
                 fall=(y[..., 17]>0).any((1,2))[:, None])
    assert all(np.isfinite(v).all() for v in values.values())
    return values | {k:v[:, 0] for k, v in flags.items()}


def groups(d):
    times, b = d['stable'].shape
    case = np.arange(b)//(b//len(CASES))
    normal = np.broadcast_to(case<7, (times, b))
    result = dict(all=np.ones_like(normal), main=normal, stress=~normal,
                  main_stable=normal & d['stable'], main_unstable=normal & ~d['stable'],
                  main_early=normal & (np.arange(times)[:, None]<3),
                  main_late=normal & (np.arange(times)[:, None]>=3))
    return result | {key:np.broadcast_to(case==i, normal.shape) for i, key in enumerate(CASES)}


def stats(conditions):
    prefix = 'condition_' if conditions else ''
    with np.load(OUT/(prefix+'run.npz')) as raw:
        arms = tuple(raw['arms'].tolist())
        assert arms == (CONTEXT+ARMS[-2:] if conditions else ARMS)
        keys = ('truth', 'pred', 'u', 'grad', 'command', 'lag')
        inputs = {k:raw[k] for k in keys}
        rows = [scores({k:v[i] for k, v in inputs.items()}) for i in range(len(TICKS))]
        d = {k:np.stack([row[k] for row in rows]) for k in rows[0]}
        np.savez(OUT/(prefix+'metrics.npz'), **d, ticks=TICKS, arms=arms, cases=CASES)
        if conditions:
            context = raw['context']*[1.5,100.,100.,100.]
            rows = []
            for i, case in enumerate(CASES):
                for j, key in enumerate(CONTEXT):
                    for t, tick in enumerate(TICKS):
                        spec = context[t, i*N:(i+1)*N]
                        error = spec[:, j]-spec[:, -1]
                        mass, x, y, z = spec[:, j].mean(0)
                        rmse = np.sqrt(np.mean(error**2, 0))
                        rows.append(dict(case=case, arm=key, age=tick-EVENT, kg=mass,
                                         xcm=x, ycm=y, zcm=z, ekg=rmse[0], ex=rmse[1], ey=rmse[2], ez=rmse[3]))
            with (OUT/'condition_estimates.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, rows[0])
                writer.writeheader()
                writer.writerows(rows)
    summary = []
    masks = groups(d)
    for group, valid in masks.items():
        for j, key in enumerate(arms):
            values = {k:v[valid].mean() if v.ndim == 2 else v[valid, j].mean() for k, v in d.items()}
            summary.append(dict(group=group, arm=key, n=int(valid.sum()), **values))
    with (OUT/(prefix+'summary.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, summary[0])
        writer.writeheader()
        writer.writerows(summary)
    # 噪声和指令跨工况复用，因此以独立指令为一整簇，同时抽取各工况和全部母拍。
    rng = np.random.default_rng(SEED+1)
    sample = rng.integers(0, N, size=(BOOT, N))
    intervals = []
    pairs = [('sign', 'bridge'), ('truth', 'sign'), ('truth', 'nominal'), ('nominal', 'est'),
             ('est', 'est_lag'), ('est_known', 'est'), ('truth_now', 'truth'), ('est_now', 'est'),
             ('est_now', 'r3_full'), ('truth_now', 'est_now')]
    if conditions:
        pairs = [('est_u', 'est'), ('est_now', 'est'), ('mass_now', 'est_now'), ('force30_now', 'est_now'),
                 ('force30_now', 'mass_now'), ('force30_now', 'r3_full'), ('ls_now', 'est_now'),
                 ('fusion_now', 'force30_now'), ('guard_now', 'fusion_now'), ('known_now', 'force30_now')]
    for group in ('main', 'stress', 'main_early', 'main_late'):
        mask = masks[group]
        for a, b in pairs:
            for key in ('xy1', 'xy6', 'j1', 'j3', 'cosine', 'equal_joint', 'equal_linear', 'hurt_joint', 'picked_joint'):
                x = d[key].astype(float)
                gap = (x[..., arms.index(a)]-x[..., arms.index(b)])[mask].reshape(-1, N).mean(0)
                lo, hi = np.quantile(gap[sample].mean(1), [.025, .975])
                intervals.append(dict(group=group, a=a, b=b, metric=key, delta=gap.mean(), lo=lo, hi=hi))
    with (OUT/(prefix+'intervals.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, intervals[0])
        writer.writeheader()
        writer.writerows(intervals)
    print('scored', len(summary), 'aggregates', len(intervals), 'intervals')
    for row in summary:
        if row['group'] == 'main':
            print(row['arm'], [round(float(row[k]), 5) for k in ('xy1', 'xy6', 'j1', 'j3', 'cosine', 'equal_joint')])


def crossover(w, truth, command, u, base, target):
    """离线交换零动作轨迹与同一组有限动作响应，不触发任何重新选动作或物理执行。"""
    # 共同的正负单轴探针有相同的范数，动作正则项在中心差分中精确抵消。
    def gradient(v):
        value, _ = costs(v[:, None], command, u[:, None])
        return (value[:, :, :12]-value[:, :, 12:])/(2*EPS[-1])
    physical = gradient(truth)
    def compare(nominal, response):
        delta = w[:, response, 1:25].astype(float)-w[:, response, :1]
        return cos(gradient(w[:, nominal, :1]+delta), physical)[:, 0]
    old = compare(base, base)
    a = compare(target, base)
    b = compare(base, target)
    new = compare(target, target)
    return dict(old=old, nominal=a, response=b, both=new, shift_nominal=a-old, shift_response=b-old,
                interaction=new-a-b+old, total=new-old)


def decompose():
    with np.load(OUT/'condition_run.npz') as new:
        w = new['pred']
        command = new['command'].reshape(-1, 3).astype(float)
        arms = new['arms'].tolist()
        spec = new['spectrum']
        truth = new['truth']
        u = new['u']
        g = new['grad']
        ids = new['ids']
        endpoint = new['endpoint']
    # 附加比较的批大小不同，核对共享分支和共同干预的数值敏感性。
    with np.load(OUT/'run.npz') as old:
        old_names = old['arms'].tolist()
        np.testing.assert_array_equal(ids, old['ids'])
        np.testing.assert_array_equal(endpoint, old['endpoint'])
        y = old['truth']
        np.testing.assert_array_equal(y[:, :, :N_COMMON], truth[:, :, :N_COMMON])
        np.testing.assert_array_equal(y[:, :N, :N_COMMON], y[:, 6*N:7*N, :N_COMMON])
        grad = old['grad']
        old_u = old['u']
        for key in ('est', 'est_now', 'r3_full'):
            i, j = old_names.index(key), arms.index(key)
            diff = np.abs(grad[:, :, i]-g[:, :, j])
            a, b = N_COMMON+i, N_COMMON+j
            action = np.abs(old_u[:, :, a]-u[:, :, b])
            speed = np.abs(y[:, :, a, :, :3]-truth[:, :, b, :, :3]).max((-1, -2))
            print('rounding', key, 'max gradient', diff.max(), 'max action', action.max(),
                  'max speed >1e-4', np.mean(speed>1.e-4), 'median', np.median(speed))
    del y
    axes = slice(N_COMMON-24, N_COMMON)
    t = truth[:, :, axes, :, :17].reshape(-1, 24, 6, 17).astype(float)
    moves = u[:, :, axes].reshape(-1, 24, 12).astype(float)
    w = w.reshape(-1, len(arms), 27, 6, 17)
    rng = np.random.default_rng(SEED+1)
    sample = rng.integers(0, N, (BOOT, N))
    shape = spec.shape[:2]
    with np.load(OUT/'condition_metrics.npz') as metrics:
        masks = groups(metrics)
    rows = []
    for fixed, changed in [('est_now', 'mass_now'), ('est_now', 'force15_now'), ('est_now', 'force30_now'),
                           ('est_now', 'ls_now'), ('force30_now', 'fusion_now'), ('est_now', 'known_now')]:
        coeff = crossover(w, t, command, moves, arms.index(fixed), arms.index(changed))
        for label, mask in masks.items():
            if label in ('main_stable', 'main_unstable'):
                continue
            for key, values in coeff.items():
                x = values.reshape(shape)[mask].reshape(-1, N).mean(0)
                low, high = np.quantile(x[sample].mean(1), [.025, .975])
                rows.append(dict(group=label, fixed=fixed, changed=changed, term=key, mean=x.mean(), lo=low, hi=high))
    with (OUT/'crossover.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name in ('main', 'stress'):
        eigen = spec[masks[name]]
        print('spectrum', name, 'min eigenvalue', np.quantile(eigen[:, 0], [.05, .5, .95]),
              'condition', np.quantile(eigen[:, 2]/eigen[:, 0], [.05, .5, .95]))
    print('decomposed', len(rows), 'statistics')


def diagnose(device):
    compile_pool()
    data = replay_initialization(TICKS, N, SEED, device)
    with np.load(OUT/'run.npz') as r:
        np.testing.assert_array_equal(data['last'], r['last'])
        y = r['truth'][:, :, :N_COMMON, :, :17]
        command = r['command']
        u = r['u'][:, :, :N_COMMON]
        # 新增的等价初态只改变批矩阵尺寸，不改变六拍任务或使用的历史。
        ref = r['grad']
        for k, a in [('sensor','est_now'), ('truth','truth_now')]:
            diff = np.abs(data['grad'][:, :, data['groups'].index(k)]-ref[:, :, ARMS.index(a)])
            print('replay', k, 'gradient max error', diff.max())
            assert diff.max() < .001
    np.savez(OUT/'states.npz', **data)
    order = data['groups']
    b = len(CASES)*N
    j, _ = costs(y.reshape(-1, 1, N_COMMON, 6, 17).astype(float), command.reshape(-1,3), u.reshape(-1,1,N_COMMON,12))
    real = (j[:, :, -24:-12]-j[:, :, -12:])/(2*EPS[-1])
    cosine = cos(data['grad'].reshape(-1, len(order), 12).astype(float), real)
    error = data['pred'].astype(float)-y[:, :, None, 0]
    values = dict(cosine=cosine.reshape(-1, b, len(order)),
                  xy1=np.mean(error[..., 0, :2]**2, -1)**.5,
                  xy6=np.mean(error[..., :2]**2, (-2, -1))**.5,
                  yaw6=np.mean(error[..., 2]**2, -1)**.5)
    sample = np.random.default_rng(SEED+1).integers(0, N, (BOOT, N))
    rows = []
    for group, index in [('main', slice(0,7*N)), ('stress', slice(7*N,b))]:
        for k, name in enumerate(order):
            v = {metric: x[:, index, k].mean() for metric, x in values.items()}
            gap = values['cosine'][:, index, k]-values['cosine'][:, index, 0]
            lo, hi = np.quantile(gap.reshape(-1,N).mean(0)[sample].mean(1), [.025, .975])
            rows.append(dict(group=group, setup=name, **v, delta=gap.mean(), lo=lo, hi=hi))
    with (OUT/'states.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('operation', choices=['smoke', 'run', 'stats', 'context', 'context-stats','decompose','states'])
    args.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    opts = args.parse_args()
    if opts.operation == 'smoke':
        run(3, 481205, [81, 117], 'smoke.npz', LEGACY, opts.device)
    elif opts.operation == 'run':
        run(N, SEED, TICKS, 'run.npz', LEGACY, opts.device)
    elif opts.operation == 'context':
        run(N, SEED, TICKS, 'condition_run.npz', CONTEXT, opts.device)
    elif opts.operation == 'decompose':
        decompose()
    elif opts.operation == 'states':
        diagnose(opts.device)
    else:
        stats(opts.operation == 'context-stats')
