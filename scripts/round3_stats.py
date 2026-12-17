# Copyright (c) 2026-2027 zh
"""从逐拍盲测结果复算指标，按场景内母轨迹配对抽样，独立列出训练种子。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_stats.py closed
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np

from src.round3.protocol import START, CASES, SEEDS

ROOT = Path('logs/round3')
METRICS = ('xy','yaw','torque','peak','duty','fall','tilt','release','norm','max_norm','jerk')
EVENT = ('pre','early','post','peak','iae','success','time','restricted')
GROUP = {'clean':[0], 'id':list(range(1,12)), 'temporal':list(range(12,16)),
         'ood':list(range(16,22)), 'all_disturbed':list(range(1,22)), 'all':list(range(22))}
METHODS = ['baseline','feedback','r2_fixed','r2_equal','r2_bias','r2_full','frame','blind_fixed','blind_bias','blind_d',
           'fixed','bias','response','old_grad','motor','load','full']


def csvout(path, rows):
    with path.open('w') as stream:
        w = csv.DictWriter(stream, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def rms(x, axis):
    return np.sqrt(np.mean(x*x, axis=axis))


def recovery(r, limit, window):
    # 避免第一次穿越阈值就判恢复。前 0.2 秒未超限为无失跟，否则从该瞬态峰起，找连续四拍均达标的起点。
    peak = np.argmax(r[:, :10], 1)
    lost = r[:, :10].max(1)>limit
    ok = np.lib.stride_tricks.sliding_window_view(r, window, axis=1).max(-1)<=limit
    ok &= np.arange(ok.shape[1])[None]>=peak[:, None]
    success = ~lost | ok.any(1)
    t = np.where(lost, .02*(np.argmax(ok, 1)+1), 0.)
    return success, np.where(success, t, np.nan), np.where(success, t, .02*r.shape[1])


def events(r, at, n, cfg, z, command):
    output, curves = {}, {}
    for i in range(len(CASES)):
        ix = np.arange(i*n, i*n+n)
        for j in range(3):
            times = at[ix, j]-START
            if times[0]<0:
                continue
            key = f'{CASES[i]}_{j+1}'
            stop = cfg['horizon']
            ticks = times[:, None]+np.arange(-20, stop)
            assert ticks.min()>=0 and ticks.max()<len(r)
            if j<2:
                next_at = at[ix, j+1]-START
                assert np.all((next_at<0) | (times+stop<=next_at))
            rr = r[ticks, ix[:, None]]
            trace = rr[:, 20:]
            success, actual, restricted = recovery(trace, cfg['threshold'], cfg['window'])
            output[key] = np.stack([rms(rr[:, :20], 1), rms(trace[:, :10], 1), rms(trace, 1),
                                    trace[:, :25].max(1), .02*trace.sum(1), success, actual, restricted], -1)
            curves[key] = np.stack([rms(rr, 0), rr.mean(0), *[
                np.mean(zz[ticks, ix[:, None]], 0) for zz in z],
                command[ticks, ix[:, None], 0].mean(0)], 0)
    return output, curves


def aggregate(a, keys=METRICS):
    mean = np.nanmean(a, axis=tuple(range(a.ndim-1)))
    out = dict(zip(keys, mean))
    if keys == METRICS:
        for k in ('peak', 'max_norm'):
            out[k] = a[..., keys.index(k)].max()
    return out


def extract(file, reference, n, cfg, check_mother):
    with np.load(file) as data:
        for k in ['ids','cmd','params','initial','event'] + (['mother'] if check_mother else []):
            np.testing.assert_array_equal(reference[k], data[k])
        y = data['out'].astype(float)
        cmd = reference['cmd']
        e = y[:, :, :3]-cmd
        r = rms(e[:, :, :2], -1)
        u = data['du'].astype(float)
        amp = abs(u).max(2)
        assert np.isfinite(y).all() and amp.max()<.10001
        tr = np.stack([rms(r, 0), rms(e[:, :, 2], 0), np.sqrt(y[:, :, 17].mean(0)), y[:, :, 18].max(0),
                       y[:, :, 19].mean(0), y[:, :, 20].max(0), rms(y[:, :, 3:5], (0,2)),
                       (amp>1e-7).mean(0), amp.mean(0), amp.max(0), rms(np.diff(u, axis=0),(0,2))], -1)
        tr = tr.reshape(len(CASES), n, -1)
        z = []
        if 'count' in data:
            zz = data['z']
            z = [zz[:, :, :12].max(2), zz[:, :, 12], np.sqrt(np.mean(zz[:, :, 13:]**2, -1))]
        out, curves = events(r, reference['event'], n, cfg, z, cmd)
        return tr, out, curves


def bootstrap(a, b, weights):
    # 返回 a 相对 b 的降幅，同时报告原始 a-b；每个工况等权，按母组抽样。
    means = [v.mean(0) for v in (a,b)]
    x,y = [(weights*m[None]).sum((1,2))/m.size for m in means]
    va, vb = [m.mean() for m in means]
    lo, hi = np.percentile(x-y, [2.5,97.5])
    low, high = np.percentile(100*(1.-x/y), [2.5,97.5])
    vals = 100*(1.-a.mean((1,2))/b.mean((1,2)))
    return dict(a=va, b=vb, diff=va-vb, lower=lo, upper=hi, change=100*(1.-va/vb),
                lo=low, hi=high, seed_sd=vals.std(ddof=1) if len(vals)>1 else 0.)


def contrasts(tr, ev, n, reps):
    rng = np.random.default_rng(773094)
    weights = rng.multinomial(n, np.full(n, 1./n), size=(reps,len(CASES))).astype(np.float32)
    pairs = [('full', m) for m in METHODS if m != 'full']
    pairs += [('r2_full','r2_equal'), ('r2_equal','r2_fixed'), ('response','fixed'), ('bias','fixed'),
              ('fixed','baseline'), ('11_full','11_blind_d')]
    for prefix in ('raw',''):
        for i,j in [('11','10'),('11','01'),('10','00'),('01','00')]:
            pairs.append((prefix+i if not prefix or i!='11' else 'baseline',prefix+j))
    for arm in ('00','01','10','11'):
        pairs.append((arm+'_blind_d',arm))
    rows, event_rows = [], []
    groups = {**GROUP, **{name:[i] for i,name in enumerate(CASES)}}
    for a,b in pairs:
        if a not in tr or b not in tr:
            continue
        for g, indices in groups.items():
            x,y = [tr[name][..., 0][:, indices, :] for name in (a,b)]
            rows.append(dict(test=a, ref=b, group=g, **bootstrap(x, y, weights[:, indices])))
        if a=='full':
            for k in ev[a]:
                i = CASES.index(k.rsplit('_',1)[0])
                for index in (2,4,7):
                    x,y = [ev[name][k][:,None,:,index] for name in (a,b)]
                    # 恢复时长可能双方均为零，始终用绝对配对差。
                    d = x-y
                    boot = (weights[:, i:i+1]*d.mean(0)[None]).sum((1,2))/n
                    lo,hi = np.percentile(boot,[2.5,97.5])
                    event_rows.append(dict(test=a, ref=b, event=k, metric=EVENT[index],
                                           diff=d.mean(),lower=lo,upper=hi))
    return rows, event_rows, weights


def interaction(tr, weights):
    rows = []
    for label, names in [('wm_x_pace', ('11_blind_d','11','00_blind_d','00')),
                         ('actor_x_comp', ('11','10','01','00')),
                         ('wm_d_x_adapt', ('full','fixed','blind_d','blind_fixed')),
                         ('wm_d_x_response', ('full','bias','blind_d','blind_bias'))]:
        if not all(k in tr for k in names):
            continue
        a,b,c,d = [tr[k][...,0] for k in names]
        for g, idx in GROUP.items():
            diff = ((a-b)-(c-d))[:,idx]
            boot = (weights[:,idx]*diff.mean(0)[None]).sum((1,2))/diff[0].size
            lo,hi = np.percentile(boot,[2.5,97.5])
            rows.append(dict(effect=label, group=g, diff=diff.mean(), lower=lo, upper=hi))
    return rows


def report(stage):
    folder = ROOT/stage
    lock = json.loads((ROOT/'lock.json').read_text())
    n = lock[stage]['n']
    with np.load(folder/'baseline-301.npz') as f:
        ref = {k:f[k] for k in ('ids','cmd','params','event','mother','initial')}
    expected = lock['methods'] if stage=='closed' else ['baseline','feedback','r2_full','fixed','full']
    per_seed, results, transitions = [], [], []
    tr, ev, curves = {}, {}, {}
    for name in expected:
        single = name.startswith('raw') or name in ('baseline','feedback')
        seeds = SEEDS[:1] if single else SEEDS
        all_rows = []
        record, series = {}, {}
        for s in seeds:
            p = folder/f'{name}-{s}.npz'
            samples, events_by_type, profile = extract(p, ref, n, lock['recovery'],
                                                     name[0].isalpha() and not name.startswith('raw'))
            if name[0].isdigit() and '_' in name:
                with np.load(folder/f'{name[:2]}-{s}.npz') as first, np.load(p) as check:
                    np.testing.assert_array_equal(first['mother'], check['mother'])
            stats = json.loads(p.with_suffix('.json').read_text())
            np.testing.assert_allclose(samples[...,0].mean(1), stats['xy'], rtol=1.e-6)
            for group, ix in GROUP.items():
                per_seed.append(dict(method=name, seed=s, group=group, **aggregate(samples[ix])))
            all_rows.append(samples)
            for k, v in events_by_type.items():
                record.setdefault(k, []).append(v)
                series.setdefault(k, []).append(profile[k])
        tr[name] = np.stack(all_rows)
        ev[name] = {k:np.stack(v) for k,v in record.items()}
        for k,v in series.items():
            curves[name+'__'+k] = np.mean(v, 0)
        for group, ix in {**GROUP, **{name:[i] for i,name in enumerate(CASES)}}.items():
            results.append(dict(method=name, group=group, **aggregate(tr[name][:,ix])))
        for k,v in ev[name].items():
            transitions.append(dict(method=name,event=k,**aggregate(v,EVENT)))
        print(stage, name, np.mean(tr[name][...,0]), flush=True)
    stats, change, weights = contrasts(tr, ev, n, lock['bootstrap'])
    csvout(folder/'metrics.csv', results)
    csvout(folder/'seeds.csv', per_seed)
    csvout(folder/'changes.csv', transitions)
    csvout(folder/'paired.csv', stats)
    csvout(folder/'event_paired.csv', change)
    if stage == 'closed':
        csvout(folder/'interaction.csv',interaction(tr, weights))
    np.savez(folder/'mother_metrics.npz', **tr)
    np.savez(folder/'curves.npz', **curves)
    np.savez(folder/'mother_events.npz', **{m+'__'+k:v for m in ev for k,v in ev[m].items()})


if __name__ == '__main__':
    report(sys.argv[1])
