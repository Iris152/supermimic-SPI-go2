# Copyright (c) 2026-2027 zh
"""双精度独立计分、有限幅度响应和同母配对区间。
用法：.venv/bin/python scripts/round4_gradient_metrics.py dev 或 formal
"""
import argparse
import csv

import numpy as np
from scipy.stats import rankdata

from scripts.round3_gradient_metrics import costs, finite, relative, cosine, correlate
from src.round4.gradient import OUT, K, STEP, MAG, OFFSETS, GRAD_LOCK
from src.round4.protocol import GROUP, SEEDS


PRICE = np.array([12.5, 12.5, 1.5625, .625, .625]+[.05/(12*v*v) for v in [23.7, 23.7, 45.43]*4])
SCALE = np.array([5., 10., 20.]*4)*MAG
BOOT = GRAD_LOCK['boot']


def rms(x):
    return np.sqrt((x*x).reshape(*x.shape[:2], -1).mean(-1))


def gradient(base, jac, target, last):
    residual = (base-np.pad(target, ((0, 0), (0, 14)))[:, None, None])*PRICE
    residual *= (.95**np.arange(6))[None, None, :, None]
    return 2*(residual[..., None]*jac).sum((2, 3))-.02*last[:, None]


def saturation(motor, pred):
    """逐轴记录零动作在饱和边界附近时，首个子步与策略周期末的双侧传递。"""
    # 请求、实际各 12 维。每个方向只取自身关节。正负朝向按零分支当时请求定义。
    demand, tau = np.split(motor, 2, axis=-1)
    zero = demand[:, 0, 0]
    toward = np.sign(zero)
    outward = np.arange(1, 13)[None, :]+12*(toward<0)
    inward = 13+np.arange(12)[None, :]-12*(toward<0)
    row, axis = np.arange(len(motor))[:, None], np.arange(12)[None, :]
    def transfer(t):
        base = t[:, 0]
        return (t[row, outward, axis]-base)*toward/SCALE, (base-t[row, inward, axis])*toward/SCALE
    np.testing.assert_allclose(demand[row, outward, 0, axis]-zero, toward*SCALE, atol=5.e-5)
    high, low = transfer(tau[:, :, 0])
    end_high, end_low = transfer(tau[:, :, -1])
    sat = np.abs(demand[:, :, 0])-np.abs(tau[:, :, 0]) > 1.e-3
    cross = sat[row, outward, axis] != sat[row, inward, axis]
    y = pred[:, :, [0, *range(K-24, K)], 0, 5:].transpose(0, 2, 3, 1)
    h = (y[row, outward, axis]-y[:, 0])*toward[..., None]/SCALE[:, None]
    l = (y[:, 0]-y[row, inward, axis])*toward[..., None]/SCALE[:, None]
    return dict(edge=cross, clipped=sat[:, 0], first_out=high, first_in=low, end_out=end_high,
                end_in=end_low, forecast_out=h, forecast_in=l)


def metrics(raw, *, axes_only=False):
    u, last, target = raw['u'], raw['last'], raw['command']
    truth, pred = raw['truth'], raw['pred']
    g, j = raw['grad'], raw['derivative']
    m = pred.shape[1]
    y = truth[..., :17]
    real, planar = costs(y[:, None], target, u, last)
    real, planar = real[:, 0], planar[:, 0]
    jt, j2, jw = [finite(y, k, h)[:, None] for k, h in enumerate(STEP)]
    gt, g2, gw = [finite(real, k, h)[:, None] for k, h in enumerate(STEP)]
    # 共用实际基础动作和前一拍修正，在同一代价下比较背传播梯度与中心差分。
    g0 = gradient(pred[:, :, 0], j, target, last)
    np.testing.assert_allclose(g0, g, rtol=2.e-4, atol=5.e-5)
    dup = (truth[:, 0] == truth[:, 1]).all((1, 2))
    support = truth[..., 18:] > GRAD_LOCK['force_N']
    switch = (support[:, 2:K] != support[:, :1]).any(axis=(2, 3))
    cj = relative(j2[..., :3, :], jt[..., :3, :])[:, 0]
    cg = relative(g2, gt)[:, 0]
    stable = dup & ~switch[:, :48].any(1) & (cj<=GRAD_LOCK['stable']) & (cg<=GRAD_LOCK['stable'])
    sat = saturation(raw['motor'], pred)
    control = dict(duplicate=dup, stable=stable, change_j=cj, change_g=cg, inconsistent_j=cj>GRAD_LOCK["stable"],
                   inconsistent_g=cg>GRAD_LOCK["stable"], switched=switch[:, :48].any(1), wide_switch=switch[:, 48:].any(1),
                   cosine_steps=cosine(gt, g2)[:, 0], fall=(truth[..., 17]>0).any((1, 2)),
                   crossed=sat['edge'].any(1), saturated=sat['clipped'].any(1))
    actor = raw['actor_jac']
    chain = lambda x: np.einsum('bmi,bij->bmj', x, actor)
    values = dict(jxy=relative(j[..., :2, :], jt[..., :2, :]), j3=relative(j[..., :3, :], jt[..., :3, :]),
                  j_first=relative(j[:, :, 0, :3], jt[:, :, 0, :3]), j_final=relative(j[:, :, -1, :3], jt[:, :, -1, :3]),
                  j_torque=relative(j[..., 5:, :], jt[..., 5:, :]), j02=relative(j[..., :3, :], j2[..., :3, :]),
                  j05=relative(j[..., :3, :], jw[..., :3, :]), grad=relative(g, gt), cosine=cosine(g, gt),
                  sign=(np.sign(g)==np.sign(gt)).mean(-1), cos02=cosine(g, g2), cos05=cosine(g, gw),
                  command_cos=cosine(chain(g), chain(gt)), norm_ratio=rms(g)/rms(gt),
                  exact_base=cosine(gradient(y[:, None, 0], j, target, last), gt),
                  exact_response=cosine(gradient(pred[:, :, 0], jt, target, last), gt),
                  exact_both=np.broadcast_to(cosine(gradient(y[:, None, 0], jt, target, last), gt), g.shape[:2]))
    b = y[:, None, 0]
    b_hat = pred[:, :, 0]
    d = y[:, None, K-24:K]-b[:, :, None]
    d_hat = pred[:, :, K-24:K]-b_hat[:, :, None]
    for name, dims in [('xy', slice(0, 2)), ('yaw', slice(2, 3)), ('tilt', slice(3, 5)), ('tau', slice(5, 17))]:
        values['base_'+name] = rms((b_hat-b)[..., dims])
        values['response_'+name] = rms((d_hat-d)[..., dims])
        values['null_'+name] = np.broadcast_to(rms(d[..., dims]), g.shape[:2])
    for k in (0, 2, 5):
        values[f'base_t{k+1}'] = rms((b_hat-b)[:, :, k, :2])
        values[f'response_t{k+1}'] = rms((d_hat-d)[:, :, :, k, :2])
    # 同幅度正负动作的偶分量检验非线性。误差与真实信号都报告。
    even = (d[:, :, :12]+d[:, :, 12:])/2
    even_hat = (d_hat[:, :, :12]+d_hat[:, :, 12:])/2
    values['even_xy'] = rms((even_hat-even)[..., :2])
    values['null_even_xy'] = np.broadcast_to(rms(even[..., :2]), g.shape[:2])
    forecast, xy_hat = costs(pred[:, :, :K], target, u[:, :K], last)
    observed = real[:, None, :1]-real[:, None, 2:K]
    expected = forecast[:, :, :1]-forecast[:, :, 2:K]
    for key, cols in [('', slice(0, 48)), ('wide_', slice(48, 72))]:
        # 48 个小幅候选与 24 个大幅候选分别排序。报告同母排序，不用跨场景相关替代。
        obs, est = observed[:, :, cols], expected[:, :, cols]
        preferred = est.argmax(-1)
        actual = obs[:, 0][np.arange(len(obs))[:, None], preferred]
        values[key+'pearson'] = correlate(est, obs)
        values[key+'spearman'] = correlate(rankdata(est, axis=-1), rankdata(obs, axis=-1))
        values[key+'direction'] = (np.sign(est)==np.sign(obs)).mean(-1)
        values[key+'gain_mae'] = abs(est-obs).mean(-1)
        values[key+'top_gain'] = actual
        values[key+'regret'] = obs.max(-1)-actual
        values[key+'top5'] = actual >= np.sort(obs, axis=-1)[:, :, -5]
    # 仅重放不同训练预算的离线模型时，没有对应的实选分支。
    if axes_only:
        return values, control, sat
    # 模型自己的实选、等幅原始下降和切空间下降，在相同零分支上独立计分。
    for col, label in enumerate(('chosen', 'equal', 'tangent')):
        sl = slice(K+col*m, K+(col+1)*m)
        a = u[:, sl]
        penalty = .32*np.mean(a*a, axis=-1)+.12*np.mean((a-last[:, None])**2, axis=-1)
        diff = pred[:, :, K+col]-np.pad(target, ((0, 0), (0, 14)))[:, None, None]
        val = (diff**2*PRICE).sum(-1) @ (.95**np.arange(6))
        val += penalty
        values[label] = real[:, :1]-real[:, sl]
        values[label+'_xy'] = planar[:, :1]-planar[:, sl]
        values[label+'_hat'] = forecast[:, :, 0]-val
        values[label+'_xy_hat'] = xy_hat[:, :, 0]-rms(diff[..., :2])
        values[label+'_rms'] = rms(a)
        values[label+'_linf'] = abs(a).max(-1)
        values[label+'_motion'] = values[label]+penalty-.12*np.mean(last**2, axis=-1, keepdims=True)
    values['accepted'] = (values['chosen_linf']>0)
    for name, idx in [('pi', -2), ('pi_equal', -1)]:
        control[name] = real[:, 0]-real[:, idx]
        control[name+'_xy'] = planar[:, 0]-planar[:, idx]
        control[name+'_rms'] = np.mean(u[:, idx]**2, axis=-1)**.5
    control['pi_active'] = (control['pi_rms']>0.)
    control['base_cost'] = real[:, 0]
    control['base_error'] = planar[:, 0]
    # 下面只统计已经冻结的方法集合，不据此改变动作。
    if 'uncertainty' in raw:
        idx = GRAD_LOCK['methods'].index
        full, prior, bias, resp, loose = [idx(name) for name in ('full','prior','bias','response','no_gate')]
        # 名义项和动作项按同一先验交叉交换后，两条基线和两组雅可比应各自相同。
        np.testing.assert_allclose(j[:, [bias,resp,loose]], j[:, [prior,full,full]], atol=1.e-5)
        np.testing.assert_allclose(b_hat[:, [bias,resp,loose]], b_hat[:, [full,prior,full]], atol=1.e-5)
        delta = lambda i, k: np.linalg.norm(g[:, i]-g[:, k], axis=-1)
        interaction = np.linalg.norm(g[:, full]-g[:, bias]-g[:, resp]+g[:, prior], axis=-1)
        scale = np.linalg.norm(g[:, prior], axis=-1)
        changed = abs(u[:, K+full]-u[:, K+loose]).max(-1)>1.e-6
        active, offered = values['accepted'][:, full], values['accepted'][:, loose]
        control.update(error=raw['uncertainty'], risk=raw['risk'], held=raw['reason'][:, full]==3,
                       response_vote=delta(resp,prior)/scale, bias_vote=delta(bias,prior)/scale,
                       cross_term=interaction/scale, total_change=delta(full,prior)/scale,
                       vetoed=offered & ~active, reranked=changed & active & offered,
                       preserved=~changed & active & offered, extra=~offered & active)
    np.testing.assert_array_equal(raw['reason']==0, values['accepted'])
    for key, value in {**values, **control, **sat}.items():
        assert np.isfinite(value).all(), key
    return values, control, sat


def fuse(chunks, join):
    return [{key: join([c[i][key] for c in chunks]) for key in chunks[0][i]} for i in range(3)]


def extract(directory):
    with np.load(directory/'mother.npz') as f:
        meta = {k: f[k] for k in ('names', 'ticks', 'ids', 'events', 'steps', 'cases', 'cmd', 'params')}
    np.testing.assert_array_equal(meta['steps'], STEP)
    results = []
    for t in meta['ticks']:
        with np.load(directory/f'step_{t}.npz') as data:
            raw = dict(data)
        groups = []
        for lo in range(0, len(meta['ids']), 96):
            groups.append(metrics({k: x[lo:lo+96].astype(float) for k, x in raw.items()}))
        results.append(fuse(groups, np.concatenate))
    values, control, sat = fuse(results, np.stack)
    np.savez(directory/'sample.npz', **values, **control, **sat)
    meta['ticks'] = np.broadcast_to(meta['ticks'][:, None], control['stable'].shape)
    return meta, (values, control, sat)


def assemble(runs):
    """重新交织相位分批，恢复协议规定的工况和随机流次序。"""
    def interleave(parts, axis=1):
        x = np.stack(parts, axis=axis+1)
        return x.reshape(*x.shape[:axis], x.shape[axis]*x.shape[axis+1], *x.shape[axis+2:])
    meta = {k: runs[0][0][k] for k in ('names', 'cases', 'steps')}
    for entry, _ in runs:
        for k in meta:
            np.testing.assert_array_equal(entry[k], meta[k])
    for k in ('ids', 'events', 'ticks', 'cmd', 'params'):
        meta[k] = interleave([entry[k] for entry, _ in runs], int(k in ('ticks','cmd','params')))
    return meta, fuse([data for _, data in runs], interleave)


def masks(meta, flags):
    ticks = meta['ticks'][None]
    event = meta['events'][None, None]
    valid = event>=0
    passed = valid & (event<=ticks[..., None])
    latest = np.where(passed, event, -1).max(-1)
    count = passed.sum(-1)
    crosses = (valid & (event>ticks[..., None]) & (event<=ticks[..., None]+5)).any(-1)
    idx = np.arange(len(meta['ids']))//(len(meta['ids'])//len(meta['cases']))
    case = meta['cases'][idx]
    subset = np.array([GROUP[name] for name in case])
    main = np.isin(subset, ['id', 'combo', 'ood'])
    age = ticks-latest
    window = main & (count>0)
    groups = dict(all=idx>=0, main=main, clean=subset=='clean', id=subset=='id', combo=subset=='combo',
                  ood=subset=='ood', stress=subset=='stress', stable=main & flags['stable'],
                  unstable=main & ~flags['stable'], edge=main & flags['crossed'], stress_edge=(subset=='stress') & flags['crossed'],
                  pre=main & valid.any(-1) & (count==0) & ~crosses, crossing=main & crosses, post=window,
                  onset=window & (age==0), early=window & (age<20), early_feedback=window & (age>0) & (age<20),
                  late=window & (age>=20), repeated=window & (count>1),
                  ood_post=window & (subset=='ood'), stress_post=(subset=='stress') & (count>0),
                  force_active=main & (np.abs(meta['params'][meta['ticks'], np.arange(len(idx)), 19:]).sum(-1)>0),
                  pi_active=main & flags['pi_active'])
    if 'held' in flags:
        groups.update(held=main & flags['held'], fresh=main & ~flags['held'])
    groups.update({'case_'+c: case==c for c in meta['cases']})
    groups.update({f'phase_{i:02d}': main & (ticks%30==i) for i in range(30)})
    return {k: np.broadcast_to(v, flags['stable'].shape) for k, v in groups.items() if np.any(v)}


def save(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summaries(folder, meta, values, flags, sat, groups, seeds):
    performance, mechanical, stats, calibration = [], [], [], []
    splits = [('pooled', slice(None))]+[(str(seed), slice(i, i+1)) for i, seed in enumerate(seeds)]
    for group, selection in groups.items():
        for label, part in splits:
            mask = np.zeros_like(selection)
            mask[part] = selection[part]
            if not mask.any():
                continue
            info = dict(group=group, seed=label, n=mask.sum(), mothers=mask.any((0, 1)).sum())
            stats.append(dict(info, **{k: v[mask].mean() for k, v in flags.items()}))
            for i, name in enumerate(meta['names']):
                row = dict(info, model=name)
                row.update({k: v[..., i][mask].mean() for k, v in values.items()})
                active = mask & values['accepted'][..., i]
                row['released'] = active.sum()
                for k in ('chosen', 'chosen_xy'):
                    x = values[k+'_hat'][..., i][active]
                    y = values[k][..., i][active]
                    for suffix in ('_harm', '_active', '_hit', '_r', '_rho'):
                        row[k+suffix] = ''
                    if len(y):
                        row[k+'_harm'] = (y<0).mean()
                        row[k+'_active'] = y.mean()
                        row[k+'_hit'] = (np.sign(x)==np.sign(y)).mean()
                    if len(y)>1 and x.std()>0 and y.std()>0:
                        row[k+'_r'] = np.corrcoef(x, y)[0, 1]
                        row[k+'_rho'] = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
                performance.append(row)
                if label == 'pooled' and group in ('main', 'ood_post', 'stress_post') and active.any():
                    x = values['chosen_hat'][..., i][active]
                    y = values['chosen'][..., i][active]
                    z = values['chosen_xy'][..., i][active]
                    for rank, block in enumerate(np.array_split(np.argsort(x), min(5,len(x))), 1):
                        calibration.append(dict(group=group, model=name, quintile=rank, n=len(block),
                                                expected=x[block].mean(), actual=y[block].mean(),
                                                harmful=(y[block]<0).mean(), harmful_xy=(z[block]<0).mean()))
            edge = sat['edge'] & mask[..., None]
            if edge.any():
                selected = {k: v[edge] for k, v in sat.items()}
                obs = selected['end_in']-selected['end_out']
                for i, name in enumerate(meta['names']):
                    hi = selected['forecast_out'][:, i]
                    lo = selected['forecast_in'][:, i]
                    mechanical.append(dict(info, model=name, edges=edge.sum(), first_in=selected['first_in'].mean(),
                                           first_out=selected['first_out'].mean(), end_in=selected['end_in'].mean(),
                                           end_out=selected['end_out'].mean(), predicted_out=hi.mean(),
                                           predicted_in=lo.mean(), gap_rmse=np.mean((lo-hi-obs)**2)**.5,
                                           null_rmse=np.mean(obs**2)**.5))
    for collection, name in [(performance,'summary'), (stats,'flags'), (mechanical,'saturation'), (calibration,'calibration')]:
        if collection:
            save(folder/f'{name}.csv', collection)


def gate_effect(folder, meta, values, flags, groups):
    """新风险筛选和仅启用共用底线的同母结果，保留改变首选排序的样本。"""
    rows = []
    i = list(meta['names']).index('full')
    j = list(meta['names']).index('no_gate')
    for key, mask in groups.items():
        if key.startswith(('case_', 'phase_')):
            continue
        for kind in ('vetoed','reranked','preserved','extra'):
            selected = mask & flags[kind]
            if selected.any():
                row = dict(group=key, kind=kind, n=selected.sum(), total=mask.sum(),
                           mean_error=flags['error'][selected].mean(), mean_risk=flags['risk'][selected].mean())
                for k in ('chosen','chosen_xy'):
                    a = values[k][..., i][selected]
                    b = values[k][..., j][selected]
                    row[k+'_gated'] = a.mean()
                    row[k+'_open'] = b.mean()
                    row[k+'_harm_open'] = (b<0).mean()
                    row[k+'_increment'] = (a-b).sum()/mask.sum()
                rows.append(row)
    save(folder/'gating.csv', rows)


def intervals(folder, meta, values, flags, groups):
    """在同一工况内按随机流重抽，所有训练种子、方法和同轨迹测量时刻始终配对。"""
    b, c = len(meta['ids']), len(meta['cases'])
    n = b//c
    rng = np.random.default_rng(GRAD_LOCK['boot_seed'])
    w = rng.multinomial(n, np.full(n, 1/n), size=(BOOT, c)).reshape(BOOT, b).astype(float)
    names = list(meta['names'])
    pairs = [(0, j) for j in range(1, len(names))]
    if 'prior' in names:
        pairs.extend((names.index(a), names.index(b)) for a,b in
                     [('prior','fixed'),('bias','prior'),('response','prior'),('r3_full','r3_fixed')])
    metrics_ci = ['base_xy', 'response_xy', 'base_yaw', 'response_yaw', 'even_xy', 'jxy', 'j3', 'j02', 'j05',
                  'grad', 'cosine', 'cos02', 'cos05', 'command_cos', 'sign', 'pearson', 'spearman', 'direction',
                  'wide_spearman', 'wide_direction', 'top_gain', 'wide_top_gain', 'accepted', 'chosen',
                  'chosen_xy', 'chosen_harm', 'chosen_xy_harm', 'equal', 'equal_xy', 'tangent', 'tangent_xy']
    summary = []
    for key, mask in groups.items():
        if key.startswith(('case_', 'phase_')) or key in ('edge','stress_edge','pi_active'):
            continue
        rows = mask.any((0, 1))
        weights = w[:, rows]
        for metric in metrics_ci:
            if metric.endswith('_harm'):
                selected = (mask[..., None] & values['accepted'])[:, :, rows]
                data = values[metric[:-5]][:, :, rows] < 0
            else:
                selected = mask[:, :, rows, None]
                data = values[metric][:, :, rows]
            counts, totals = selected.sum((0, 1)), (data*selected).sum((0, 1))
            sampled = weights@counts
            # 没有非零候选时条件伤害率无定义，不记作零伤害。
            defined = np.broadcast_to((sampled>0).all(0), len(names))
            # 每一对独立判断分母是否有定义，不影响其他方法的区间。
            total_n = counts.sum(0)
            center = np.divide(totals.sum(0), total_n, where=total_n>0, out=np.full(len(names), np.nan))
            draws = np.divide(weights@totals, sampled, where=sampled>0, out=np.full((BOOT,len(names)),np.nan))
            def add(a, b, effect, diff):
                lo, hi = np.quantile(diff,[.025,.975])
                summary.append(dict(group=key, metric=metric, a=a, b=b, n=mask.sum(), mothers=rows.sum(),
                                    diff=effect, low=lo, high=hi))
            for i, j in pairs:
                if defined[i] and defined[j]:
                    add(names[i], names[j], center[i]-center[j], draws[:, i]-draws[:, j])
            if metric in ('equal', 'equal_xy', 'chosen', 'chosen_xy'):
                # 简单反馈的等幅比较只在有可归一化反馈方向的共同支持集上进行。
                both = mask & flags['pi_active'] if metric.startswith('equal') else mask
                ref = 'pi'+('_equal' if metric.startswith('equal') else '')+('_xy' if metric.endswith('xy') else '')
                delta = (values[metric][..., 0]-flags[ref])*both
                size = weights@both[:, :, rows].sum((0, 1))
                if (size>0).all():
                    add(names[0], ref, delta.sum()/both.sum(), (weights@delta[:, :, rows].sum((0, 1)))/size)
                    summary[-1].update(n=both.sum(), mothers=both.any((0, 1)).sum())
                if metric.startswith('equal') and defined[0]:
                    diff = (values[metric.replace('equal','tangent')][..., 0]-values[metric][..., 0])*mask
                    add('projected_'+names[0], names[0], diff.sum()/mask.sum(),
                        (weights@diff[:, :, rows].sum((0, 1)))/sampled[:, 0])
    save(folder/'paired.csv', summary)


def analyze(stage):
    folder = OUT/stage
    seeds = SEEDS if stage=='formal' else [301]
    if stage != 'dev':
        sampled = [assemble([extract(folder/str(seed)/str(i)) for i in range(len(OFFSETS))]) for seed in seeds]
    else:
        sampled = [extract(folder/'301')]
    meta = sampled[0][0]
    for other, _ in sampled[1:]:
        for k in meta:
            np.testing.assert_array_equal(other[k], meta[k])
    stats = fuse([v for _, v in sampled], np.stack)
    groups = masks(meta, stats[1])
    summaries(folder, meta, *stats, groups, seeds)
    if stage=='formal':
        gate_effect(folder, meta, *stats[:2], groups)
    intervals(folder, meta, *stats[:2], groups)
    print('evaluated', seeds, meta['names'], stats[1]['stable'].shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize physical gradient diagnostics')
    parser.add_argument('stage', choices=['dev', 'phase', 'solver', 'formal'])
    analyze(parser.parse_args().stage)
