# Copyright (c) 2026-2027 zh
"""内容：独立复算干预代价、导数与同母排序。用法：.venv/bin/python scripts/round3_gradient_metrics.py dev 或 formal"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from src.round3.protocol import CASES, SEEN, OOD, SEEDS

OUT = Path('logs/round3/gradient')
K0 = 50


def costs(y, cmd, u, last):
    price = np.array([12.5, 12.5, 1.5625, .625, .625]+[.05/(12*v*v) for v in [23.7,23.7,45.43]*4])
    error = y - np.pad(cmd, ((0, 0), (0, 14)))[:, None, None, None]
    val = (error**2 * price).sum(-1) @ (.95**np.arange(6))
    val += .32 * np.mean(u**2, axis=-1)[:, None] + .12 * np.mean((u-last[:, None])**2, axis=-1)[:, None]
    return val, np.sqrt(np.mean(error[..., :2]**2, axis=(-1, -2)))


def finite(x, index, step):
    start = 2+24*index
    return np.moveaxis((x[:, start:start+12]-x[:, start+12:start+24])/(2*step), 1, -1)


def norm(x):
    return np.linalg.norm(x.reshape(*x.shape[:2], -1), axis=-1)


def relative(x, y):
    return norm(x-y)/norm(y)


def cosine(x, y):
    return (x*y).sum(-1)/(norm(x)*norm(y))


def correlate(x, y):
    return cosine(x-x.mean(-1, keepdims=True), y-y.mean(-1, keepdims=True))


def metrics(d):
    cmd = d['cmd'][d['ticks']].reshape(-1, 3)
    def flat(key):
        a = d[key]
        return a.reshape(len(cmd), *a.shape[2:]).astype(np.float64)
    truth = flat('true')
    pred = flat('pred')
    u, last = flat('u'), flat('last')
    g, j = flat('grad'), flat('derivative')
    m = np.arange(pred.shape[1])
    real, v = costs(truth[:, None, ..., :17], cmd, u, last)
    forecast, linear_hat = costs(pred, cmd, u, last)
    real = real[:, 0]
    v = v[:, 0]
    jt, j2 = [finite(truth[..., :17], i, h)[:, None] for i, h in enumerate(d['steps'])]
    gt, g2 = [finite(real, i, h)[:, None] for i, h in enumerate(d['steps'])]
    duplicate = (truth[:, 0] == truth[:, 1]).all((1, 2))
    contact = truth[..., 18:] > 1.
    switch = (contact[:, 2:K0] != contact[:, :1]).any(axis=(2, 3))
    change_j = relative(j2[..., :3, :], jt[..., :3, :])[:, 0]
    change_g = relative(g2, gt)[:, 0]
    stable = duplicate & ~switch.any(1) & (change_g <= .25) & (change_j <= .25)
    flags = dict(duplicate=duplicate, switch=switch.any(1), switch_ratio=switch.mean(1), stable=stable,
                 noisy_j=change_j>.25, noisy_g=change_g>.25, fall=(truth[..., 17]>0).any((1, 2)))
    observed = real[:, None, :1] - real[:, None, 2:K0]
    expected = forecast[:, :, :1] - forecast[:, :, 2:K0]
    values = dict(jxy=relative(j[..., :2, :], jt[..., :2, :]), j3=relative(j[..., :3, :], jt[..., :3, :]),
                  torque=relative(j[..., 5:, :], jt[..., 5:, :]), grad=relative(g, gt), cosine=cosine(g, gt),
                  sign=(np.sign(g)==np.sign(gt)).mean(-1), pearson=correlate(expected, observed),
                  spearman=correlate(rankdata(expected, axis=-1), rankdata(observed, axis=-1)),
                  direction=(np.sign(expected)==np.sign(observed)).mean(-1),
                  chosen=real[:, :1] - real[:, K0:], linear=v[:, :1]-v[:, K0:],
                  predicted=forecast[:, :, 0]-forecast[:, m, m+K0],
                  accepted=np.any(u[:, K0:]!=0, axis=2))
    values.update(j3_wide=relative(j[..., :3, :], j2[..., :3, :]),
                  cosine_wide=cosine(g, g2), j3_first=relative(j[:, :, 0, :3], jt[:, :, 0, :3]),
                  j3_final=relative(j[:, :, -1, :3], jt[:, :, -1, :3]),
                  tilt=relative(j[..., 3:5, :], jt[..., 3:5, :]),
                  j3_rmse=np.mean((j[..., :3, :]-jt[..., :3, :])**2, (2, 3, 4))**.5,
                  predicted_linear=linear_hat[:, :, 0]-linear_hat[:, m, m+K0],
                  gain_mae=np.abs(expected-observed).mean(-1),
                  velocity_rmse=np.mean((pred[:, :, 0, :, :2]-truth[:, None, 0, :, :2])**2, (2, 3))**.5)
    # 各方法从完全相同的 48 个方向中离线选优，独立比较排序与在线实际放行。
    preferred = expected.argmax(2)
    row = np.arange(len(cmd))[:, None]
    actual = observed[:, 0][row, preferred]
    values.update(top_gain=actual, regret=observed.max(-1)-actual,
                  top5=actual>=np.sort(observed, axis=-1)[:, :, -5])
    flags.update(change_j=change_j, change_g=change_g, cosine_steps=cosine(gt, g2)[:, 0])
    return values, flags


def summary(path):
    d = np.load(path)
    values, flags = metrics(d)
    print('rows', len(flags['stable']), 'models', d['names'])
    print({k: float(v.mean()) for k, v in flags.items()})
    for k, v in values.items():
        print(k, v.mean(0).round(6), v[flags['stable']].mean(0).round(6))

def equal_metrics(data, meta):
    """单独比较幅度相同的负梯度，不把门控拒绝视作零修正写入这里。"""
    np.testing.assert_array_equal(meta['names'][:2], ['r3_full', 'r3_fixed'])
    cmd = meta['cmd'][meta['ticks']].reshape(-1, 3)
    u = data['equal_u'].reshape(-1, 2, 12).astype(np.float64)
    np.testing.assert_allclose(abs(u).max(-1), .05, atol=1.e-7)
    impulse = np.concatenate([np.zeros_like(u[:, :1]), u], 1)
    last = data['last'].reshape(-1, 12).astype(np.float64)
    shape = data['equal_u'].shape[:3]
    observed = np.concatenate((data['true'][:, :, :1], data['equal_true']), 2)[..., :17]
    real, v = costs(observed.reshape(-1, 1, 3, 6, 17), cmd, impulse, last)
    joint = (real[:, :, :1]-real[:, :, 1:]).reshape(shape)
    linear = (v[:, :, :1]-v[:, :, 1:]).reshape(shape)
    pred = data['pred'][:, :, :2, 0]
    pred = np.concatenate((pred, data['equal_pred']), axis=2).reshape(-1, 1, 4, 6, 17)
    proposals = np.concatenate((np.zeros_like(u), u), axis=1)
    cost, xy = costs(pred, cmd, proposals, last)
    return dict(equal_joint=joint, equal_linear=linear, equal_joint_hurt=joint<0,
                equal_linear_hurt=linear<0, equal_joint_pred=(cost[:, :, :2]-cost[:, :, 2:]).reshape(shape),
                equal_linear_pred=(xy[:, :, :2]-xy[:, :, 2:]).reshape(shape))


def sequence_metrics(data):
    """将多拍轨迹误差与基于同母零动作的干预差分误差分开。"""
    y = data['seq_true'][:, :, None, :, :, :17].astype(np.float64)
    pred = data['seq_pred'].astype(np.float64)
    dy = y-data['true'][:, :, None, :1, :, :17]
    d_hat = pred-data['pred'][:, :, :pred.shape[2], :1]
    out = {}
    for group, sl in [('xy', slice(0, 2)), ('yaw', slice(2, 3)), ('gravity', slice(3, 5)), ('load', slice(5, 17))]:
        for name, error in [('pred', pred-y), ('delta', d_hat-dy), ('null', np.broadcast_to(dy, pred.shape))]:
            e = np.square(error[..., sl])
            out[group+'_'+name] = e.mean((3, 4, 5))**.5
            for k in (0, 2, 5):
                out[f'{group}_{name}_{k+1}'] = e[..., k, :].mean((3, 4))**.5
    return out


def extract(seed):
    with np.load(OUT/f'physical_{seed}.npz') as f:
        meta = {k: f[k] for k in ['names', 'recurrent', 'ticks', 'ids', 'events', 'steps', 'cmd']}
        raw = {k: f[k] for k in ['pred', 'derivative', 'grad', 'true', 'u', 'last', 'seq_true', 'seq_pred', 'equal_true', 'equal_pred', 'equal_u']}
        np.testing.assert_array_equal(meta['names'][:-1], meta['recurrent'])
        np.testing.assert_array_equal(f['reason'] == 0, abs(raw['u'][:, :, K0:]).max(-1) > 0)
    # 单次仅展开一个采样拍，用双精度计算差分和收益。
    rows = []
    for i, t in enumerate(meta['ticks']):
        src = {k: a[i:i+1] for k, a in raw.items()}
        values, flags = metrics(dict(src, ticks=[t], steps=meta['steps'], cmd=meta['cmd']))
        rows.append(dict(values, **flags))
    stats = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    stats['seq_fall'] = (raw['seq_true'][..., 17]>0).any((2, 3))
    seq = sequence_metrics(raw)
    equal = equal_metrics(raw, meta)
    np.savez(OUT/f'sample_{seed}.npz', **stats, **seq, **equal, **meta)
    print('recomputed', seed, flush=True)
    return meta, stats, seq, equal


def groups(meta, stats):
    shape = stats['stable'].shape
    t = meta['ticks'][None, :, None]
    event = meta['events'][None, None]
    valid = event >= 0
    static = ~valid.any(-1)
    count = (valid & (event<=t[..., None])).sum(-1)
    age = t-np.where(valid & (event<=t[..., None]), event, -1).max(-1)
    transition = (valid & (event>t[..., None]) & (event<=t[..., None]+5)).any(-1)
    index = np.arange(shape[-1])//(shape[-1]//len(CASES))
    unseen = index>=len(CASES)-len(OOD)
    result = dict(all=np.ones(shape, bool), stable=stats['stable'], unstable=~stats['stable'],
                  static=static, pre=(count==0) & ~static & ~transition, crossing=transition,
                  post=count>0, early=(count>0) & (age<20), late=(count>0) & (age>=20),
                  second=count>=2, seen=index<len(SEEN), ood=unseen, ood_post=unseen & (count>0))
    result.update({name:index==i for i, name in enumerate(CASES)})
    return {k: np.broadcast_to(v, shape) for k, v in result.items()}


def save(filename, rows):
    with open(OUT/filename, 'w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def selected(x, y):
    return np.corrcoef(x, y)[0, 1], np.corrcoef(rankdata(x), rankdata(y))[0, 1], (np.sign(x)==np.sign(y)).mean()


def summaries(meta, stats, seq, equal, masks):
    values, flags, rolls, same = [], [], [], []
    splits = {'pooled':slice(None)}
    splits.update({seed:slice(i, i+1) for i, seed in enumerate(SEEDS)})
    for name, group in masks.items():
        for label, part in splits.items():
            mask = np.zeros_like(group)
            mask[part] = group[part]
            info = dict(group=name, seed=label, n=mask.sum(), mothers=mask.any((0, 1)).sum())
            flags.append(dict(info, **{k:v[mask].mean() for k, v in stats.items() if v.ndim==3}))
            for i, model in enumerate(meta['names']):
                row = {k:v[..., i][mask].mean() for k, v in stats.items() if v.ndim==4}
                active = mask & stats['accepted'][..., i]
                for gain in ('chosen', 'linear'):
                    y = stats[gain][..., i][active]
                    x = stats['predicted' if gain=='chosen' else 'predicted_linear'][..., i][active]
                    r, rho, hit = selected(x, y)
                    row.update({gain+'_harm':(y<0).mean(), gain+'_nonzero':y.mean(),
                                gain+'_r':r, gain+'_rho':rho, gain+'_hit':hit})
                values.append(dict(info, model=model, n_active=active.sum(), **row))
            for i, model in enumerate(meta['names'][:2]):
                same.append(dict(info, model=model, **{k:v[..., i][mask].mean() for k, v in equal.items()}))
            for i, model in enumerate(meta['recurrent']):
                rolls.append(dict(info, model=model, **{k:v[..., i][mask].mean() for k, v in seq.items()}))
    save('flags.csv', flags)
    save('equal.csv', same)
    save('summary.csv', values)
    save('sequence.csv', rolls)


def intervals(meta, stats, equal, masks):
    """在各动力学工况内对源轨迹整簇重抽。保留重复拍、训练种子和模型的配对性。"""
    b = len(meta['ids'])
    n = b//len(CASES)
    weights = np.random.default_rng(4163).multinomial(n, np.full(n, 1/n), size=(4000, len(CASES)))
    weights = weights.reshape(-1, b).astype(np.float64)
    pairs = [(0, j) for j in range(1, len(meta['names']))] + [(3, 1)]
    rows = []
    for group in ('all', 'stable', 'static', 'pre', 'post', 'early', 'late', 'seen', 'ood_post'):
        mask = masks[group]
        denom = weights@mask.sum((0, 1))
        metrics_ci = ['j3', 'jxy', 'j3_wide', 'cosine', 'cosine_wide', 'sign', 'pearson', 'spearman',
                      'direction', 'chosen', 'linear', 'regret', 'accepted', 'top_gain']
        for metric in metrics_ci + ['linear_harm', 'chosen_harm'] + list(equal):
            if metric.endswith('_harm'):
                active = mask[..., None] & stats['accepted']
                value = stats[metric[:-5]]<0
                totals = (value & active).sum((0, 1))
                count = active.sum((0, 1))
                mean = totals.sum(0)/count.sum(0)
                samples = (weights@totals)/(weights@count)
            else:
                values = equal[metric] if metric in equal else stats[metric]
                totals = (values*mask[..., None]).sum((0, 1))
                mean = totals.sum(0)/mask.sum()
                samples = (weights@totals)/denom[:, None]
            for i, j in ([(0, 1)] if metric in equal else pairs):
                low, high = np.quantile(samples[:, i]-samples[:, j], [.025, .975])
                rows.append(dict(group=group, metric=metric, a=meta['names'][i], b=meta['names'][j],
                                 n=mask.sum(), diff=mean[i]-mean[j], low=low, high=high))
    save('paired.csv', rows)


def formal():
    results = [extract(seed) for seed in SEEDS]
    meta = results[0][0]
    for other, _, _, _ in results[1:]:
        for k in meta:
            np.testing.assert_array_equal(other[k], meta[k])
    stats, seq, equal = [{k: np.stack([r[i][k] for r in results]) for k in results[0][i]} for i in (1, 2, 3)]
    masks = groups(meta, stats)
    summaries(meta, stats, seq, equal, masks)
    intervals(meta, stats, equal, masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize gradient comparisons')
    parser.add_argument('stage', choices=['dev', 'formal'])
    args = parser.parse_args()
    if args.stage == 'dev':
        summary(OUT/'dev31.npz')
    else:
        formal()
