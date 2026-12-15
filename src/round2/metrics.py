# Copyright (c) 2026-2027 zh
"""盲测原始轨迹的只读统计和分层配对区间。"""
import json
import csv
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
from .protocol import CASES
from .evaluation import SEEDS as TRAIN_SEEDS
from .evaluation import START,T


def quant(a):
    return np.percentile(a,[5,50,95,99,100]).tolist()


def paired_stats(p,q,mask):
    x,y=p[mask].astype(float),q[mask].astype(float)
    if len(x)<2 or np.std(x)==0 or np.std(y)==0:
        return dict(n=len(x),pearson=None,spearman=None,hit=None)
    return dict(n=len(x),pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic),
                hit=float((np.sign(x)==np.sign(y)).mean()),mae=float(np.abs(x-y).mean()),
                predicted=float(x.mean()),actual=float(y.mean()),rmse=float(np.mean((x-y)**2)**.5))


def duration(error,threshold,window,limit):
    # 区间均值低于阈值且保持一个完整观察窗。未达到则删失，单报比例。
    ok=np.lib.stride_tricks.sliding_window_view(error,window,axis=1).mean(-1)<=threshold[:,None]
    ok&=np.arange(ok.shape[1])[None,:]+window<=limit
    hit=ok.any(-1)
    return dict(reached=float(hit.mean()),median=float(np.median(ok[hit].argmax(-1)+window)*.02) if hit.any() else None)


def event_profiles(log,e,z=None):
    b=e.shape[1]//len(CASES)
    change={}
    for k in range(7,13):
        key=CASES[k] if k<12 else 'double_second'
        rows=np.arange(min(k,11)*b,(min(k,11)+1)*b)
        event=log['event'][rows]+(50 if k==12 else 0)
        period=50 if k==11 else 100
        steps=event[:,None]+np.arange(-30,period)
        err=e[steps,rows[:,None]]
        r=np.sqrt((err**2).mean(-1))
        before=np.sqrt(np.mean(r[:,:30]**2,axis=1))
        after=np.sqrt(np.mean(r[:,30:]**2,axis=1))
        info=dict(before=float(before.mean()),after=float(after.mean()),
                  peak=float(r[:,30:55].max(-1).mean()),
                  velocity_curve=np.sqrt((r**2).mean(0)).tolist(),
                  recovery=duration(r[:,30:],1.2*before+.005,10,period))
        if z is not None:
            zz=z[steps,rows[:,None]]
            distance=np.linalg.norm(zz-zz[:,-20:].mean(1,keepdims=True),axis=-1)
            # 描述性稳态带；参考仅用于离线打分，不传入在线模块。
            threshold=np.maximum(.005,np.quantile(distance[:,-20:],.75,axis=1))
            info.update(settling=duration(distance[:,30:],threshold,10,period),
                        z_curve=zz.mean(0).tolist(),z_std=zz.std(0).tolist(),
                        change=float(np.linalg.norm(zz[:,-20:].mean(1)-zz[:,:20].mean(1),axis=-1).mean()))
        change[key]=info
    return change


def analyze(file,ref,ref_mother):
    with np.load(file) as log:
        assert np.array_equal(log['cmd'],ref['cmd']) and np.array_equal(log['ids'],ref['ids'])
        assert np.array_equal(log['params'],ref['params']) and np.array_equal(log['event'],ref['event'])
        assert np.array_equal(log['mother'],ref_mother)
        y=log['out']
        e=y[:,:,:3]-log['cmd'][None]
        n=e.shape[1]//12
        du=log['du']
        size=np.abs(du).max(-1)
        used=size>1e-7
        base=ref['out']
        g=np.sqrt(np.mean(e[:,:,:2]**2,axis=2))
        motion=dict(linear=np.sqrt(np.mean(g**2,axis=0)),yaw=np.sqrt((e[:,:,2]**2).mean(0)),
                    torque=np.sqrt(y[:,:,17].mean(0)),peak=y[:,:,18].max(0),
                    duty=y[:,:,19].mean(0),fall=y[:,:,20].max(0),accept=used.mean(0),
                    magnitude=size.mean(0),max_delta=size.max(0),height=y[:,:,21].min(0),
                    error_change=np.sqrt((((base[:,:,:2]-log['cmd'][None,:,:2])**2)).mean((0,2)))-np.sqrt(np.mean(g**2,axis=0)))
        row={k:v.reshape(12,n) for k,v in motion.items()}
        summary={k:v.mean(-1).tolist() for k,v in row.items()}
        summary.update(peak_max=float(y[:,:,18].max()),correction_max=float(size.max()),
                       nonzero_mean=float(size[used].mean()) if used.any() else 0.)
        if file.stem not in ['original','round1']:
            sens=log['sensed']
            diff=np.mean((sens[:,:,:2]-y[:,:,:2])**2,axis=-1)
            summary['estimator']=dict(rmse=np.sqrt(diff.reshape(T,12,n).mean((0,2))).tolist(),
                                     p95=np.sqrt(np.quantile(diff.reshape(T,12,n),.95,axis=(0,2))).tolist(),
                                     rel=sens[:,:,2].reshape(T,12,n).mean((0,2)).tolist(),
                                     slip=sens[:,:,3].reshape(T,12,n).mean((0,2)).tolist(),
                                     sigma=(sens[:,:,:2]-y[:,:,:2]).reshape(T,12,n,2).std((0,2)).tolist())
        z=None
        if 'z' in log:
            z=log['z']
            p=log['pred1']
            why=log['reason']
            summary['identification']=dict(
                z_mean=z.mean((0,1)).tolist(), z_rms=np.sqrt(np.mean(z**2,axis=(0,1))).tolist(),
                cov=log['cov'].mean((0,1)).tolist(),condition=quant(log['condition']),error=quant(log['residual']),
                excited=log['excited'].mean((0,1)).tolist(),probe=float(log['probe'].mean()),
                probe_case=log['probe'].reshape(T,12,n).mean((0,2)).tolist(),
                reason=np.bincount(why.flatten(),minlength=9).tolist(),margin=quant(log['score']),
                gain=quant(log['best_gain']),radius=quant(log['radius']),
                rmse1=np.sqrt(((p-y[:,:,:17])**2).mean((0,1))).tolist(),
                rmse_xy=float(np.mean((p[:,:,:2]-y[:,:,:2])**2)**.5),
                active_cov=float(log['cov'][:,:,3:].mean()),active_fraction=float(log['excited'].mean()))
            if int(log['shadow_h'])==6:
                summary['pair']=dict(cost=paired_stats(log['gain'],log['actual_gain'],used),
                    linear=paired_stats(log['linear_gain'],log['actual_linear'],used),
                    rmse6=np.sqrt(((log['pred6']-log['shadow_y'])**2).mean((0,1))).tolist(),
                    noise_max=float(np.abs(log['actual_linear'][~used]).max()),
                    negative=float((log['actual_linear'][used]<0).mean()) if used.any() else None)
        summary['events']=event_profiles(log,e[:,:,:2],z)
    return summary,row


def bootstrap(a,b):
    """同一噪声母轨迹跨种子复用。先等权汇总种子，再在工况内按母轨迹配对抽样。"""
    rng=np.random.default_rng(674)
    means=[]
    for _ in range(50):
        idx=rng.integers(a.shape[-1],size=(100,*a.shape))
        means.append(np.stack([np.take_along_axis(v[None],idx,axis=-1).mean(-1) for v in (a,b)]))
    bootstrap=np.concatenate(means,axis=1)
    delta=100*(1-bootstrap[1]/bootstrap[0])
    mac=100*(1-bootstrap[1,:,1:].mean(1)/bootstrap[0,:,1:].mean(1))
    return dict(relative=100*float(1-b[1:].mean()/a[1:].mean()),
                relatives=(100*(1-b.mean(-1)/a.mean(-1))).tolist(),
                ci=np.quantile(mac,[.025,.975]).tolist(),
                cis=np.quantile(delta,[.025,.975],axis=0).T.tolist(),
                absolute=np.quantile((bootstrap[1,:,1:]-bootstrap[0,:,1:]).mean(1),[.025,.975]).tolist())


def summarize(root):
    dst=root/'blind'
    info,rows={},{}
    with np.load(dst/'baseline.npz') as r:
        ref={k:r[k] for k in ('cmd','ids','event','params','out')}
        mother=r['mother']
    for f in sorted(dst.glob('*.npz')):
        if f.stem.startswith(('half_','twice_')):
            with np.load(dst/(f.stem.split('_')[0]+'_base.npz')) as a:
                other={k:a[k] for k in ref}
                info[f.stem],rows[f.stem]=analyze(f,other,a['mother'])
        else:
            info[f.stem],rows[f.stem]=analyze(f,ref,mother)
    for method in ('full','fixed','identify','other'):
        values=[rows[f'{method}_{s}'] for s in TRAIN_SEEDS]
        rows[method]={k:np.mean([r[k] for r in values],axis=0) for k in values[0]}
    with (root/'metrics.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['method','case',*rows['baseline']])
        for name,record in rows.items():
            for k,case in enumerate(CASES):
                writer.writerow([name,case,*[a[k].mean() for a in record.values()]])
    comparison={k:bootstrap(rows['baseline']['linear'],rows[k]['linear']) for k in ('full','fixed','identify','other','full_31','full_41','full_51')}
    comparison['id_increment']=bootstrap(rows['fixed']['linear'],rows['full']['linear'])
    result=dict(comparison=comparison,records=info)
    (root/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('paired improvement',comparison['full'])
    return result,rows
