# Copyright (c) 2026-2027 zh
"""以事件为基准的离线诊断、非零惩罚与极值反例索引。用法：.venv/bin/python scripts/round4_gradient_windows.py"""
import numpy as np

from scripts.round4_gradient_metrics import masks, save, assemble, fuse, BOOT
from src.round4.gradient import OUT, METHODS, GRAD_LOCK, OFFSETS
from src.round4.protocol import SEEDS, CASES

METRICS = ['base_xy','response_xy','null_xy','even_xy','null_even_xy','j3','cosine','sign','norm_ratio',
           'exact_base','exact_response','exact_both','spearman','wide_spearman','wide_top_gain','chosen',
           'chosen_xy','chosen_motion','accepted','chosen_rms','chosen_linf','equal','equal_xy','equal_rms',
           'tangent','tangent_xy','tangent_rms']
FLAGS = ['stable','switched','crossed','pi_active','pi','pi_xy','pi_rms','pi_equal','pi_equal_xy',
         'pi_equal_rms','error','response_vote','bias_vote','total_change','change_j','change_g']


def load(path):
    with np.load(path/'mother.npz') as f:
        meta = {k:f[k] for k in ('names','ticks','steps','cases','ids','events','cmd','params')}
    with np.load(path/'sample.npz') as f:
        values = {name:f[name] for name in METRICS}
        flags = {name:f[name] for name in FLAGS}
    detail = []
    for t in meta['ticks']:
        with np.load(path/f'step_{t}.npz') as f:
            reason = f['reason']
            level = f['history'][:,-1,30:42]
            z = f['z']
            info = dict(reason=reason,pace=np.mean(level**2,-1)**.5,loss=z[:,:12].max(-1),
                        load=z[:,12],last_error=np.mean(f['innovation']**2,-1)**.5,gap=f['gap'])
            detail.append(info)
    extra = {k:np.stack([r[k] for r in detail]) for k in detail[0]}
    meta['ticks'] = np.broadcast_to(meta['ticks'][:,None],flags['stable'].shape)
    return meta, (values,flags,extra)


def windows(meta, flags):
    groups = masks(meta, flags)
    t, change = meta['ticks'][None], meta['events'][None,None]
    latest = np.where(change<=t[...,None],change,-1).max(-1)
    after = latest>=0
    age = t-latest
    use = {k:groups[k] for k in ('main','pre','post','crossing','stable','unstable','ood_post','stress_post','force_active')}
    for k in CASES:
        current = groups['case_'+k] & after
        if current.any():
            use['after_'+k] = current
    for key in ('post','ood_post','stress_post'):
        for a,b in [(0,0),(1,4),(5,9),(10,19),(20,39),(40,79),(80,400)]:
            valid = groups[key] & (age>=a) & (age<=b)
            if valid.any():
                use[f'{key}_{a}_{b}'] = valid
    return use, latest


def describe(folder, meta, values, flags, extra, items):
    rows, comparisons, observations = [], [], []
    rng = np.random.default_rng(GRAD_LOCK['boot_seed'])
    n = GRAD_LOCK['n']
    w = rng.multinomial(n, np.full(n,1/n),size=(BOOT,len(CASES))).reshape(BOOT,-1).astype(float)
    for key,mask in items.items():
        subset = mask.any((0,1))
        info = dict(group=key,n=mask.sum(),mothers=subset.sum())
        fields = {name:a[mask].mean() for name,a in flags.items()}
        fields.update({name:extra[name][mask].mean() for name in ('pace','loss','load','last_error')})
        observations.append(dict(info,**fields))
        for i,model in enumerate(METHODS):
            line = {name:a[...,i][mask].mean() for name,a in values.items()}
            active = values['accepted'][...,i] & mask
            for name in ('chosen','chosen_xy','equal','equal_xy','tangent','tangent_xy'):
                x = values[name][...,i][active if name.startswith('chosen') else mask]
                line[name+'_harm'] = (x<0).mean() if len(x) else ''
            reason = extra['reason'][...,i][mask]
            line.update({f'reason{j}':np.mean(reason==j) for j in range(7)})
            rows.append(dict(info,model=model,**line))
        count = mask.sum((0,1))[subset]
        den = w[:,subset]@count
        if (den==0).any():
            continue
        for metric in ['response_xy','base_xy','cosine','equal','equal_xy','chosen','chosen_xy','accepted']:
            x = values[metric]
            if metric in ('chosen','chosen_xy'):
                x = np.concatenate((x,flags[metric.replace('chosen','pi')][...,None]),-1)
            total = (x[:,:,subset]*mask[:,:,subset,None]).sum((0,1))
            mean = total.sum(0)/count.sum()
            draws = w[:,subset]@total/den[:,None]
            names = [*METHODS,'pi'][:len(mean)]
            for j in range(1,len(mean)):
                lo,hi = np.quantile(draws[:,0]-draws[:,j],[.025,.975])
                comparisons.append(dict(info,metric=metric,a=names[0],b=names[j],diff=mean[0]-mean[j],low=lo,high=hi))
    save(folder/'windows.csv',rows)
    save(folder/'windows_flags.csv',observations)
    save(folder/'windows_paired.csv',comparisons)


def examples(folder, meta, values, flags, extra, items, latest):
    rows = []
    for key in ('main','ood_post','stress_post','force_active'):
        mask = items[key] & values['accepted'][...,0]
        for metric in ('chosen','chosen_xy'):
            x = values[metric][...,0]
            for direction in ('worst','best'):
                target = (x[mask].min() if direction=='worst' else x[mask].max())
                i,j,k = np.argwhere(mask & (x==target))[0]
                tick = int(meta['ticks'][j,k])
                case = CASES[k//GRAD_LOCK['n']]
                row = dict(group=key,metric=metric,kind=direction,value=target,seed=SEEDS[i],case=case,
                           phase=tick%30,offset=k%len(OFFSETS),row=k//len(OFFSETS),index=k,id=meta['ids'][k],
                           t=tick,event=latest[0,j,k],gap=extra['gap'][i,j,k])
                row.update({name:a[i,j,k,0] for name,a in values.items()})
                row.update({name:a[i,j,k] for name,a in flags.items()})
                rows.append(row)
    save(folder/'examples.csv',rows)


def main():
    folder = OUT/'formal'
    runs = [assemble([load(folder/str(s)/str(i)) for i in range(len(OFFSETS))]) for s in SEEDS]
    meta = runs[0][0]
    np.testing.assert_array_equal(meta['names'],METHODS)
    values, flags, extra = fuse([data for _,data in runs],np.stack)
    items,latest = windows(meta,flags)
    describe(folder,meta,values,flags,extra,items)
    examples(folder,meta,values,flags,extra,items,latest)
    print('summarized windows',len(items),flush=True)


if __name__=='__main__':
    main()
