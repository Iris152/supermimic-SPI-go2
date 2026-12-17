# Copyright (c) 2026-2027 zh
"""实训权重、源种子及闭环结果独立核对，重放传感辨识并统计突变后的证据延迟。
用法：PYTHONPATH=. .venv/bin/python scripts/validate_round3.py
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch

from src.round2.protocol import design as old_design
from src.round3.protocol import design, SEEDS, BLIND, GRAD, LONG, START, CASES
from src.round3.evidence import Evidence
from scripts.round3_stats import csvout

R = Path('logs/round3')


def sources():
    groups = {}
    for name in ('train','val'):
        rows = []
        for f in sorted((R/'data').glob(name+'_*.pt')):
            data = torch.load(f, map_location='cpu', weights_only=True)
            source = data['source'].numpy()
            assert np.array_equal(np.unique(source[:,0], return_counts=True)[1], np.full(192,32))
            assert (source[:,8]==0).all() and (source[:,9]==-1).all()
            assert (source[:,3]<=10).all() and (source[:,7]>=.25).all()
            rows.append(np.unique(source[:,0]))
        groups[name] = np.concatenate(rows)
    actors = [np.load(R/'actors'/str(s)/'11_sources.npz') for s in SEEDS]
    for part in ('train','val'):
        groups['actor_'+part] = np.concatenate([f[part][:,0] for f in actors])
    for n,s in [(16,145307),(12,145308),(12,145309),(2,84316)]:
        groups['development_'+str(s)] = old_design(n,s,310)[1]
    groups['explore_routes'] = design(32, 3722063)[1]
    rng = np.random.default_rng(5219672)
    rng.random((32,3))
    groups['explore_calf'] = rng.integers(0, 2**31-1, 32, dtype=np.int32)
    for s in range(451083,451087):
        rng = np.random.default_rng(s)
        rng.random((16,3))
        groups['observer_'+str(s)] = rng.integers(0,2**31-1,32,dtype=np.int32)
    for n,s in [(64,BLIND),(24,GRAD),(8,LONG)]:
        groups['test_'+str(s)] = design(n,s)[1]
    pooled = np.concatenate(list(groups.values()))
    assert np.unique(pooled).size==pooled.size
    for pattern in ('train','val'):
        legacy = torch.load(Path('logs/round2/v1')/(pattern+'.pt'), weights_only=True, map_location='cpu')
        old_ids = np.unique(legacy['source'][:,0].numpy())
        for s in (BLIND,GRAD,LONG):
            assert not np.intersect1d(old_ids,groups['test_'+str(s)]).size
    return {k:len(v) for k,v in groups.items()}


def verify_weights():
    lock = json.loads((R/'lock.json').read_text())
    for f, stamp in lock['weights'].items():
        stat = Path(f).stat()
        assert [stat.st_size, stat.st_mtime_ns] == stamp
    report = json.loads((R/'audit/trained.json').read_text())
    expected = {(s, arm, 'r2') for s in SEEDS for arm in ('pace','blind_d','frame')}
    expected.update((s, 'blind_d', a) for s in SEEDS for a in ('00','01','10','11'))
    expected.update((s, 'pace', a) for s in SEEDS for a in ('11','01'))
    assert report['passed'] and {tuple(pair) for pair in report['combinations']} == expected
    assert report['cfg']==lock['cfg']
    rows = []
    for s in SEEDS:
        for variant in ('pace', 'frame', 'blind_d'):
            folder = R/'world'/str(s)
            with (folder/(variant+'.csv')).open() as fp:
                records = list(csv.DictReader(fp))
            best = min(records,key=lambda r:float(r['selection']))
            w = torch.load(folder/(variant+'.pt'),map_location='cpu',weights_only=True)
            assert int(best['step'])==w['step'] and w['seed']==s and w['variant']==variant
            assert all(torch.isfinite(x).all() for x in w['weights'].values())
            assert int(records[-1]['step'])==json.loads((R/'world/summary.json').read_text())['steps']
            rows.append(dict(seed=s,variant=variant,**best))
    csvout(R/'selected.csv',rows)


def replay():
    # 只从记录的已完成传感通道重算历史隐变量，绝不读评分作为估计输入。
    lock = json.loads((R/'lock.json').read_text())
    window, n = lock['cfg']['wm']['window'], lock['closed']['n']
    traces, reasons = [], []
    for s in SEEDS:
        with np.load(R/f'closed/full-{s}.npz') as data:
            ctrl = Evidence(len(data['ids']),'cpu',window)
            z = data['z']
            tel = data['packet']
            err = []
            for packet, expected in zip(tel,z,strict=True):
                ctrl.observe(torch.from_numpy(packet))
                err.append(np.abs(ctrl.estimate()[0].numpy()-expected).max())
            assert max(err)<5e-6
            reasons.append(dict(seed=s,max_mismatch=float(max(err)), **{
                'reason_'+str(k):int(v) for k,v in enumerate(np.bincount(data['reason'].ravel(),minlength=7))}))
            traces.append(z)
            event = data['event']-START
    z = np.stack(traces)
    rows = []
    # 不用真值定义估计本身，仅在评分端按实际事件对齐和分层。
    for name,j,leg in [('cut',0,0),('double',1,0),('restore',0,0),('restore',1,0),('sequence',1,0),
                       ('sequence',2,0),('right',0,1),('calf',0,2),('mixed',0,1),('rear_restore',0,3),
                       ('rear_restore',1,3)]:
        ix = CASES.index(name)*n+np.arange(n)
        ticks = event[ix,j,None]+np.arange(-5,45)
        loss = z[:,ticks,ix[:,None],3*leg:3*leg+3].max(-1)
        removed = name in ('restore','rear_restore','sequence') and j==(2 if name=='sequence' else 1)
        hit = loss[:,:,5:]>.30
        at_risk = hit[:,:,0] if removed else ~hit[:,:,0]
        desired = ~hit if removed else hit
        ok = np.lib.stride_tricks.sliding_window_view(desired[:,:,1:],3,axis=-1).all(-1)
        eligible = at_risk & ok.any(-1)
        t = (ok.argmax(-1)+1)*.02
        rows.append(dict(event=name+'_'+str(j+1), removal=removed, eligible=int(at_risk.sum()),
                         reached=int(eligible.sum()), rate=float(eligible.sum()/at_risk.sum()),
                         median=float(np.median(t[eligible])) if eligible.any() else None,
                         mean_before=loss[:,:,:5].mean(), mean_100ms=loss[:,:,10].mean(),
                         mean_400ms=loss[:,:,25].mean(), mean_end=loss[:,:,-5:].mean()))
    csvout(R/'activation.csv', rows)
    csvout(R/'gating.csv',reasons)
    return reasons


def independent(stage):
    # 双精度直接按每条母轨迹复算，并用另一随机流检查主要对照。
    n = json.loads((R/'lock.json').read_text())[stage]['n']
    computed = {}
    saved = np.load(R/stage/'mother_metrics.npz')
    for method in ['baseline','feedback','r2_full','fixed','full']:
        per_seed = []
        for s in (SEEDS[:1] if method in ('baseline','feedback') else SEEDS):
            with np.load(R/stage/f'{method}-{s}.npz') as f:
                v = f['out'][:,:,:2].astype(float)-f['cmd'][:,:,:2]
                rates = np.linalg.norm(v.transpose(1,0,2).reshape(len(CASES)*n,-1), axis=1)/np.sqrt(2*len(v))
                per_seed.append(rates.reshape(len(CASES),n))
        arr = np.stack(per_seed)
        np.testing.assert_allclose(arr,saved[method][...,0],rtol=1.e-12)
        computed[method] = arr.mean(0)
    rng = np.random.default_rng(791361)
    reports = {}
    for tag, ix in [('id',np.arange(1,12)),('ood',np.arange(16,22)),('disturbed',np.arange(1,22))]:
        index = rng.integers(0,n,(5000,len(ix),n))
        means = {k:np.take_along_axis(x[ix][None],index,axis=-1).mean((1,2)) for k,x in computed.items()}
        reports[tag] = {k:dict(rmse=x[ix].mean(),improve=100*(1.-computed['full'][ix].mean()/x[ix].mean()),
                              bounds=np.percentile(100*(1.-means['full']/means[k]),[2.5,97.5]).tolist())
                        for k,x in computed.items()}
    return reports


def main():
    torch.set_num_threads(1)
    verify_weights()
    summary = dict(counts=sources(), evidence=replay(), closed=independent('closed'), long=independent('long'))
    (R/'validated.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__ == '__main__':
    main()
