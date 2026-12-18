# Copyright (c) 2026-2027 zh
"""第四轮独立机制实验。冻结既有 Actor，分开观测器响应、策略增广和低层补偿。
用法：
    bash scripts/build_round4.sh
    PYTHONPATH=. .venv/bin/python -B scripts/round4_observer.py --collect
    PYTHONPATH=. .venv/bin/python -B scripts/round4_observer.py --summary
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import rankdata

from src.round2.control import Go2DeploymentObservation, executed, frame, push
from src.round2.protocol import load_actor
from src.round3.actor import ActorPolicy
from src.round4.physics import F, LOG, ROOT, Pool
from src.round4.protocol import BASE

OUT = LOG/'physics'
RAW = OUT/'raw'
SEED = 448701
SOURCES = [301, 302, 303]
WARM = [81, 87, 92, 94]
N = 8
T = 150
PROBE = (5, 24, 73, 121)
LEGS = ('FL', 'FR', 'RL', 'RR')
FACTORS = ('00', '01', '10', '11')
GAIN = np.tile([5., 10., 20.], 4).astype(F)
KP = np.tile([20., 20., 40.], 4).astype(F)
Q = np.array([.1, .9, -1.8, -.1, .9, -1.8]*2, F)


def events():
    # 一次生成全部配对日程。前两臂是无突变母轨迹，最后一臂检验复制。
    names, groups, origin, specs, durations = [], [], [], [], []

    def add(name, group, cols, values, length=T, parent=0):
        spec = BASE.copy()
        spec[cols] = values
        names.append(name)
        groups.append(group)
        origin.append(parent)
        specs.append(spec)
        durations.append(length)

    add('clean', 'control', 0, 0)
    add('held5', 'control', 0, 5, parent=1)
    add('add5', 'cargo', 0, 5)
    add('shift', 'cargo', slice(0, 3), [5., 0, .09], parent=1)
    add('slick', 'ground', slice(15, 19), .38)
    add('grip', 'ground', slice(15, 19), 1.4)
    add('split', 'ground', slice(15, 19), [.38, 1.4, .38, 1.4])
    for axis, label in enumerate(('x', 'y')):
        for sign, direction in ((1, 'pos'), (-1, 'neg')):
            add(f'push_{label}_{direction}', 'push', 19+axis, 20.*sign, 10)
    add('sustained', 'sustained', 20, 7., 70)
    add('down', 'sustained', 21, -18., 70)
    add('impact', 'impact', 20, 46., 3)
    for axis, label in enumerate(('roll', 'pitch', 'yaw')):
        add(label, 'moment', 22+axis, 1.7, 10)
    for j, leg in enumerate(LEGS):
        for cap in (75, 50, 35, 25):
            add(f'{leg}{cap}', f'leg{cap}', slice(3+3*j, 6+3*j), cap/100.)
        for cap in (50, 22):
            add(f'{leg}_calf{cap}', f'calf{cap}', 5+3*j, cap/100.)
    add('copy', 'control', 0, 0)
    schedule = np.broadcast_to(BASE, (T, len(specs), 25)).copy()
    for j, spec in enumerate(specs):
        schedule[:durations[j], j] = spec
    return names, groups, np.array(origin), schedule, np.array(durations)


CASES, GROUP, PARENT, PARAMS, DURATION = events()
WIDTH = len(CASES)
PAIRS = [(name, seed) for name in FACTORS for seed in SOURCES] + [('r2', 0)]


def scenario(index):
    # 每个原始命令配对一次镜像并把触发相位移半周期，两组用不同传感器随机流。
    rng = np.random.default_rng(SEED+index//2)
    commands = rng.uniform([.25, -.20, -.30], [.8, .20, .30], (N, 3)).astype(F)
    ids = rng.choice(2**30, (2, 2, N), replace=False).astype(np.int32)
    if index%2:
        commands[:, 1:] *= -1.
    return WARM[index//2]+(index%2)*15, commands, ids[index%2]


def probe(pool, policy, history, half, command, schedule, t):
    # 只在评估侧扰动当前决策。后续五拍恢复原始 Actor 并使用各自已完成的反馈。
    n = len(command)
    active = np.arange(n)
    pool.fork(np.tile(active, 2), np.arange(n, 3*n))
    action = torch.cat((policy.base, half))
    x = policy.current.repeat(2, 1)
    h = history.repeat(2, 1, 1)
    c = command.repeat(2, 1)
    ys = []
    for j in range(6):
        o, y, _ = pool.advance(np.tile(schedule[j], (2, 1)), action.numpy())
        ys.append(y[:, :3].reshape(2, WIDTH, 2, N, 3))
        next_x = torch.from_numpy(o)
        h = push(h, frame(next_x, c, executed(x, action), t+j+1), t+j+1, 5)
        action, x = torch.cat((policy.actor(h[:n]), policy.actor(h[n:]))), next_x
    pool.fork(active+2*n, active)
    return np.stack(ys, -2)


def sample_indicators(pool, x, a, compensated, shadow, tau, fresh):
    # 首子步的离线核验。理想值只服务执行链与方向诊断。
    act = pool.actuation(len(x))
    target, request, motor, offset = np.split(act[:, 0], 4, axis=-1)
    est = np.clip(-x[:, 30:42]/GAIN, -.1, .1)
    np.testing.assert_allclose(offset, est*compensated, atol=1.e-6)
    np.testing.assert_allclose(target, Q+GAIN/KP*(a+offset), atol=2.e-6)
    predicted = KP*(Q-x[:, 6:18])+GAIN*a-KP*.05*x[:, 18:30]
    corrected = predicted + GAIN*est*compensated
    old = predicted + GAIN*est
    raw = tau[:, 0, :12]
    valid = fresh[:, 0]
    # 未裁剪给定下，每个处于饱和方向的增广项与补偿项的代数投影。
    saturated = abs(request-motor) > 1.e-4
    orientation = np.sign(request)*saturated
    direct = GAIN*(a-shadow)
    return np.stack((np.square(corrected-request).mean(1), np.square(old-request).mean(1),
                     np.square(raw-request).mean(1)*valid, valid,
                     np.square(corrected-raw).mean(1)*valid, np.square(old-corrected).mean(1),
                     saturated.sum(1), (orientation*direct).sum(1), (orientation*GAIN*offset).sum(1),
                     np.square(direct).mean(1)), axis=1).astype(F)


@torch.inference_mode()
def collect_block(actor, name, index):
    warm, goals, ids = scenario(index)
    bits = '11' if name=='r2' else name
    policy = ActorPolicy(actor, bits[0]=='1', bits[1]=='1')
    b, n = 2*N, WIDTH*2*N
    forks = bits=='11'
    pool = Pool(n*(3 if forks else 1), threads=6, comp=.1*policy.compensate)
    parents = np.repeat(PARAMS[0, :2], b, axis=0)
    x, _, _ = pool.advance(parents, seeds=np.tile(ids.ravel(), 2))
    cmd = torch.from_numpy(np.tile(goals, (4, 1)))
    for t in range(warm):
        a, _ = policy.act(Go2DeploymentObservation(torch.from_numpy(x), cmd))
        x, _, _ = pool.advance(parents, a.numpy())
    source = (PARENT[:, None]*b+np.arange(b)[None]).ravel()
    pool.fork(source[2*b:], np.arange(2*b, n))
    policy.history = policy.history[source]
    policy.previous = policy.previous[source]
    policy.current = policy.current[source]
    policy.command = policy.command[source]
    policy.delta = policy.delta[source]
    policy.h = policy.h[source]
    x = x[source]
    command = cmd[source]
    sched = PARAMS.repeat(b, axis=1)
    records, probes, over, usable = [], [], [], []
    for j, spec in enumerate(sched):
        a = policy.propose(Go2DeploymentObservation(torch.from_numpy(x), command))
        # 半幅直接扰动对照只改变当前 Actor 前向，原始历史不被写坏。
        half = a
        if forks:
            h = policy.history.clone()
            h[:, :, 47:59] *= .5
            half = actor(h)
            if j in PROBE:
                probes.append(probe(pool, policy, policy.history, half, command, sched[j:j+6], warm+j))
        send = policy.commit(torch.zeros_like(a))
        obs, y, _ = pool.advance(spec, send.numpy())
        tau = pool.telemetry(n)
        fresh = pool.fresh(n)
        ind = sample_indicators(pool, x, a.numpy(), policy.compensate, half.numpy(), tau, fresh)
        asked, measured = tau[:, :, :12], tau[:, :, 12:24]
        excess = (abs(asked)-abs(measured)>1.15) & (asked*measured>0)
        over.append(excess.sum(1))
        usable.append((excess*fresh[:, :, None]).sum(1))
        # 末子步估计法向力、过驱动代理与采样计数。所有真值均位于独立批记录。
        gap = np.sqrt(np.square(asked-measured).mean((1, 2)))
        rec = np.c_[y[:, :3], y[:, 17:21], obs[:, 30:42], obs[:, 54:58], obs[:, :3],
                    tau[:, -1, 24:28], gap, fresh.sum(1), ind].astype(F)
        records.append(rec.reshape(WIDTH, 2, N, -1))
        x = obs
    pool.close()
    trace = np.stack(records, -2)
    assert np.isfinite(trace).all()
    np.testing.assert_array_equal(trace[0], trace[-1])
    # 重包对 20 拍过驱动证据阈值计数的影响，开局清空窗口，不使用暖机信息。
    def hits(values):
        summed = np.cumsum(values, 0, dtype=np.int32)
        summed[20:] -= summed[:-20]
        return summed>=3

    old, new = hits(over), hits(usable)
    counts = np.stack((old.sum((0, 2)), (old & ~new).sum((0, 2))), -1).reshape(WIDTH, 2, N, 2)
    out = dict(goal=goals, ids=ids, trace=trace, counts=counts)
    if forks:
        out['probe'] = np.stack(probes, 0)
        for k, t in enumerate(PROBE):
            np.testing.assert_array_equal(out['probe'][k, 0], trace[:, :, :, t:t+6, :3])
    return out


def collect():
    RAW.mkdir(parents=True, exist_ok=False)
    spec = dict(seed=SEED, strides=WARM, seconds=T/50, probes=PROBE, commands=N,
                actors=PAIRS, cases=CASES, groups=GROUP, reference=PARENT.tolist(),
                duration=DURATION.tolist(), events=PARAMS[0].tolist())
    (OUT/'schedule.json').write_text(json.dumps(spec, indent=2)+'\n')
    for name, seed in PAIRS:
        start = time.monotonic()
        path = ROOT/'logs/round2/v1/actor.pt' if name=='r2' else ROOT/f'logs/round3/actors/{seed}/{name}.pt'
        actor = load_actor('cpu', path)
        for index in range(len(WARM)*2):
            record = collect_block(actor, name, index)
            np.savez(RAW/f'{name}_{seed}_{index}.npz', **record)
        print('sampled', name, seed, 'seconds', round(time.monotonic()-start, 2), flush=True)


def rms(x, axis=None):
    return np.sqrt(np.square(x, dtype=np.float64).mean(axis))


def rows(path, items):
    with (OUT/path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, list(items[0]))
        writer.writeheader()
        writer.writerows(items)


@torch.inference_mode()
def replay():
    # 重放第三轮混合模式，严格区分关掉观测支路与实际关掉低层补偿。
    from agents.supermimic.response3 import World
    models = {}
    for seed in SOURCES:
        for key in ('pace', 'blind_d'):
            world = World(key)
            ck = torch.load(ROOT/f'logs/round3/world/{seed}/{key}.pt', map_location='cpu', weights_only=True)
            world.load_state_dict(ck['weights'])
            models[seed, key] = world.eval()
    records = []
    for path in sorted((ROOT/'logs/round3/data').glob('*.pt')):
        item = torch.load(path, map_location='cpu', weights_only=True)
        h, z, u, obs = (item[k] for k in ('h', 'z', 'u', 'y'))
        mode, = item['source'][:, -1].unique()
        f = h[:, -1]
        gain = torch.from_numpy(GAIN)
        offset = (-h[:, :, 30:42]/gain).clamp(-.1, .1)*mode
        # 由 t−1 的基础动作及 t 帧的上次修正精确重建上次首目标。
        actual = h[:, 1:, 67:79]
        aligned = h[:, :-1, 91:103]+h[:, 1:, 79:91]+offset[:, :-1]
        err = (actual-aligned).abs().max().item()
        np.testing.assert_allclose(actual, aligned, atol=1.e-6)
        pad = h[:, 0, 91:103]+h[:, 0, 79:91]+offset[:, 0]
        oldest = rms((pad-h[:, 0, 67:79]).numpy())
        expected = (torch.from_numpy(KP)*(torch.from_numpy(Q)-f[:, 6:18])
                    +gain*(f[:, 91:]+offset[:, -1])-torch.from_numpy(KP)*.05*f[:, 18:30])
        for (seed, key), world in models.items():
            enc, d, demand, cmd = world.encode(h)
            old = world.dynamics((enc, d, demand, cmd), z)
            new = world.dynamics((enc, d, expected, cmd), z)
            pred0 = world.rollout(old, u)
            pred1 = world.rollout(new, u)
            def residual(pred):
                delta = pred[:, 1:, :, :2]-pred[:, :1, :, :2]
                return delta-(obs[:, 1:, :, :2]-obs[:, :1, :, :2])
            change = (pred0[:, 1:, :, :2]-pred1[:, 1:, :, :2]).abs().amax((1, 2, 3))
            records.append(dict(file=path.name, subset=path.name.split('_')[0], mode=int(mode),
                                model=key, seed=seed, count=len(h), alignment=err, pad=oldest,
                                request_mse=(expected-demand).square().mean().item(),
                                changed=int((change>1.e-7).sum()),
                                shift_mse=(pred1[:, 1:, :, :2]-pred0[:, 1:, :, :2]).square().mean().item(),
                                old_mse=residual(pred0).square().mean().item(),
                                new_mse=residual(pred1).square().mean().item()))
    assert len(records)==19*len(models)
    rows('replay.csv', records)


def read(name, seed):
    # 同一相位内保留 8 个独立指令。顺序是镜像、噪声重复、母命令、时间。
    goals, ids, samples, counts, probes = [], [], [], [], []
    for index in range(len(WARM)*2):
        with np.load(RAW/f'{name}_{seed}_{index}.npz') as f:
            _, cmd, noise = scenario(index)
            np.testing.assert_array_equal(f['goal'], cmd)
            np.testing.assert_array_equal(f['ids'], noise)
            goals.append(cmd)
            ids.append(noise)
            samples.append(f['trace'])
            counts.append(f['counts'])
            if name in ('11', 'r2'):
                probes.append(f['probe'])
    assert len(np.unique(ids))==np.size(ids)

    def merge(values, dim):
        return np.stack([np.concatenate(values[j::2], axis=dim) for j in range(2)], axis=dim-1)

    commands = np.stack([np.concatenate(goals[j::2]) for j in range(2)])
    return (commands, merge(samples, 2), merge(counts, 2),
            merge(probes, 4) if probes else np.empty(0))


def intervals():
    rng = np.random.default_rng(SEED+100)
    rows = rng.integers(N, size=(5000, len(WARM), N)) + np.arange(len(WARM))[None, :, None]*N
    index = rows.reshape(len(rows), -1)
    def ci(x):
        assert x.shape==(N*len(WARM),)
        a, b = np.quantile(x[index].mean(-1), [.025, .975])
        return dict(delta=x.mean(), low=a, high=b)
    return ci


def evaluate(cmd, x, counts):
    # 从每条完整受扰轨迹先算 RMSE，再按同母重复求平均。
    c = cmd[:, None, :, None]
    error = x[..., :3]-c
    first_sat = x[..., 38].sum((1, 2, 3, 4))
    active = np.maximum(first_sat, 1.)
    xy = rms(error[..., :2], (-1, -2))
    yaw = rms(error[..., 2], -1)
    metrics = dict(xy=xy.mean((1, 2)), yaw=yaw.mean((1, 2)),
                   early=rms(error[..., :25, :2], (-1, -2)).mean((1, 2)),
                   late=rms(error[..., -50:, :2], (-1, -2)).mean((1, 2)))
    flat = x.reshape(WIDTH, -1, x.shape[-1])
    avg = flat.mean(1, dtype=np.float64)
    info = dict(duty=avg[:, 5], fall=x[..., 6].max(-1).mean((1, 2, 3)),
                torque=np.sqrt(avg[:, 3]), peak=flat[:, :, 4].max(1),
                duplicate=1-avg[:, 31]/4, sat_n=first_sat,
                direct_outward=flat[:, :, 39].sum(1)/active,
                comp_outward=flat[:, :, 40].sum(1)/active, direct_rms=np.sqrt(avg[:, 41]),
                aligned=np.sqrt(avg[:, 32]), third=np.sqrt(avg[:, 33]),
                telemetry=np.sqrt(avg[:, 34]/avg[:, 35]), predict_vs_packet=np.sqrt(avg[:, 36]/avg[:, 35]),
                switch=np.sqrt(avg[:, 37]), threshold=counts[..., 0].sum((1, 2, 3)),
                lost=counts[..., 1].sum((1, 2, 3)))
    return metrics, info


def auc(a, b):
    n = a.size
    ranks = rankdata(np.r_[a.ravel(), b.ravel()])
    return (ranks[n:].sum()-n*(n+1)/2)/(n*n)


def auxiliary(case, trace, cmd):
    v = trace[..., 26:30]
    if case in ('add5', 'down'):
        return v.sum(-1)
    if case=='shift':
        return v[..., 0]+v[..., 2]-v[..., 1]-v[..., 3]
    if case in ('grip', 'slick', 'split'):
        return trace[..., 22]
    if case in ('roll', 'pitch', 'yaw'):
        return abs(trace[..., 23+('roll', 'pitch', 'yaw').index(case)])
    if case[:2] in LEGS:
        return trace[..., 30]
    return np.linalg.norm(trace[..., 19:21]-cmd[:, None, :, None, :2], axis=-1)


def observer(cmd, x):
    detail, curves = [], []
    for k, case in enumerate(CASES):
        if GROUP[k]=='control':
            continue
        a, b = x[PARENT[k]], x[k]
        d0, d1 = a[..., 7:19], b[..., 7:19]
        delta = d1-d0
        signal = rms(delta, (0, 1, 2, 4))
        noise = rms(d0[:, 0]-d0[:, 1], (0, 1, 3))
        fm = [auxiliary(case, v, cmd) for v in (a, b)]
        for t in range(T):
            curves.append(dict(case=case, seconds=.02*(t+1), signal=signal[t], noise=noise[t]))
        for length in (5, 10, 25, 70, 150):
            dr = delta[..., :length, :]
            da = [rms(d[..., :length, :], (-1, -2)) for d in (d0, d1)]
            phase = [f[..., :length].mean(-1) for f in fm]
            # 完全未触限时两次干预差可能恒为零，相关性无定义，表格留空。
            correlation = ''
            if np.ptp(dr[:, 0])>0 and np.ptp(dr[:, 1])>0:
                correlation = np.corrcoef(dr[:, 0].ravel(), dr[:, 1].ravel())[0, 1]
            detail.append(dict(case=case, duration=length/50.,
                               signal=rms(dr), noise=rms(noise[:length]),
                               peak=signal[:length].max(), peak_s=.02*(np.argmax(signal[:length])+1),
                               repeat=correlation, d_auc=auc(*da), auxiliary_auc=auc(*phase),
                               auxiliary0=phase[0].mean(), auxiliary1=phase[1].mean()))
    rows('diagnosis.csv', detail)
    rows('curves.csv', curves)


def contrast(name, values, member, ci):
    base = values[member]
    comparator = values[PARENT[member]]
    row = ci(base.mean(0))
    induced = ci((base-comparator).mean(0))
    return dict(comparison=name, **row, net=induced['delta'], net_low=induced['low'], net_high=induced['high'])


def summarize():
    ci = intervals()
    individual, grouped, causal, mirror = [], [], [], []
    trials, effects, settings = {}, {}, {}
    for name, seed in PAIRS:
        cmd, sample, counts, probe_data = read(name, seed)
        metrics, stats = evaluate(cmd, sample, counts)
        for k, case in enumerate(CASES):
            desc = {key: v[k] for key, v in stats.items()}
            if desc['sat_n']==0:
                desc['direct_outward'] = desc['comp_outward'] = ''
            if name not in ('11', 'r2'):
                desc['direct_outward'] = desc['direct_rms'] = ''
            individual.append(dict(actor=name, seed=seed, case=case, group=GROUP[k],
                                   **{key: v[k].mean() for key, v in metrics.items()}, **desc))
        trials[name, seed] = metrics
        settings[name, seed] = stats
        if name=='r2':
            observer(cmd, sample)
        if probe_data.size:
            error = probe_data-cmd[:, None, :, None]
            # 正值表示只把当拍 Actor 的五帧扰动特征减半会恶化六拍速度跟踪。
            per_probe = rms(error[..., :2], (-1, -2)).mean((3, 4))
            effects[name, seed] = per_probe[:, 1]-per_probe[:, 0]
        del sample
    rows('cases.csv', individual)

    groups = {group: np.flatnonzero(np.array(GROUP)==group) for group in dict.fromkeys(GROUP)}
    groups['everyday'] = np.flatnonzero(~np.isin(GROUP, ['control', 'leg25', 'leg35', 'calf22']))
    groups['horizontal'] = np.array([i for i, c in enumerate(CASES) if GROUP[i] in ('push', 'impact') or c=='sustained'])
    for j, c in enumerate(CASES):
        groups[c+'_case'] = np.array([j])
    for metric in ('xy', 'yaw', 'early', 'late'):
        estimates = {name: np.stack([trials[name, s][metric] for s in SOURCES]).mean(0) for name in FACTORS}
        estimates['r2'] = trials['r2', 0][metric]
        for group, idx in groups.items():
            for a, b in [('11', '01'), ('10', '00'), ('01', '00'), ('11', '10')]:
                diff = estimates[a]-estimates[b]
                pair_diff = np.array([(trials[a, s][metric]-trials[b, s][metric])[idx].mean() for s in SOURCES])
                grouped.append(dict(group=group, metric=metric, lhs=estimates[a][idx].mean(),
                                    rhs=estimates[b][idx].mean(), sd=pair_diff.std(ddof=1),
                                    **contrast(f'{a}-{b}', diff, idx, ci)))
            a, b = estimates['11']-estimates['10'], estimates['01']-estimates['00']
            by_seed = []
            for s in SOURCES:
                v = [trials[name, s][metric][idx].mean() for name in FACTORS]
                by_seed.append((v[3]-v[2])-(v[1]-v[0]))
            grouped.append(dict(group=group, metric=metric, lhs=a[idx].mean(),
                                rhs=b[idx].mean(), sd=np.std(by_seed, ddof=1),
                                **contrast('interaction', a-b, idx, ci)))
        for leg in ('F', 'R'):
            for cap in ('75', '50', '35', '25', '_calf50', '_calf22'):
                l, r = (CASES.index(f'{leg}{side}{cap}') for side in ('L', 'R'))
                for key, v in estimates.items():
                    mirror.append(dict(actor=key, metric=metric, condition=leg+cap,
                                       left=v[l].mean(), right=v[r].mean(), **ci(v[l]-v[r])))
    rows('factors.csv', grouped)
    rows('mirror.csv', mirror)
    for name, seeds in [('r2', [0]), ('11', SOURCES)]:
        diff = np.stack([effects[name, s] for s in seeds]).mean(0)
        for group, idx in groups.items():
            sat = np.stack([settings[name, s]['sat_n'][idx] for s in seeds])
            def projection(key):
                term = np.stack([settings[name, s][key][idx] for s in seeds])
                return np.sum(term*sat)/sat.sum() if sat.sum()>0 else ''
            for k in range(len(PROBE)+1):
                value = diff[k] if k<len(PROBE) else diff.mean(0)
                when = PROBE[k]*.02 if k<len(PROBE) else 'all'
                causal.append(dict(actor=name, group=group, time=when,
                                   **ci(value[idx].mean(0)), clips=sat.sum(),
                                   actor_nm=projection('direct_outward'), lower_nm=projection('comp_outward')))
    rows('local.csv', causal)
    replay()
    print('verified', len(individual), len(grouped), len(causal), 'rows', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT, help='独立实验目录')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--collect', action='store_true')
    mode.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    OUT = args.output
    RAW = OUT/'raw'
    if args.collect:
        collect()
    if args.summary:
        summarize()
