# Copyright (c) 2026-2027 zh
"""冻结二轮 Actor 的同母物理突变、带宽、补偿、名义模型及噪声检查。
用法：PYTHONPATH=. .venv/bin/python -B scripts/round3_observer.py
      PYTHONPATH=. .venv/bin/python -B scripts/round3_observer.py --summarize
"""
import argparse
import csv
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from src.round2.control import frame, push
from src.round2.protocol import load_actor
from src.round3.physics import F, ROOT, LOG, Pool

OUT = LOG / 'observer'
CHECKPOINT = ROOT / 'logs/round2/v1/actor.pt'
SEED = 451083
WARM = [83, 92, 104, 118]
STEPS = 150
PER_STRATUM = 16
# 名称、带宽、限幅、噪声、名义腿部惯性系数。
SETTINGS = [
    ('base',1.,.1,1.,1.), ('no_comp',1.,0.,1.,1.),
    ('cap025',1.,.025,1.,1.), ('cap20',1.,.2,1.,1.),
    ('slow',.5,.1,1.,1.), ('bw2',2.,.1,1.,1.), ('bw4',4.,.1,1.,1.),
    ('ideal_sensor',1.,.1,0.,1.), ('quiet',1.,.1,.5,1.), ('noisy',1.,.1,1.5,1.),
    ('light_nominal',1.,.1,1.,.9), ('heavy_nominal',1.,.1,1.,1.1),
]
CASES = [('add5',0,2), ('shift',1,3), ('cut',0,4), ('ice',0,5)]
# 两个未改动的对照，四种突变，以及相同输入的数值重复。
SPEC = np.array([
    [0,0,0,1,1,0,-1], [5,0,0,1,1,0,-1], [5,0,0,1,1,0,-1],
    [5,0,.09,1,1,0,-1], [0,0,0,.25,1,0,-1], [0,0,0,1,.25,0,-1],
    [0,0,0,1,1,0,-1],
], F)
MOTHER = np.array([0,1,0,1,0,0,0])


def change_nominal(pool, scale):
    """先复制了真实模型。仅改变之后由传感器引用的固定腿部惯量和质量。"""
    m = pool.model
    for leg in ('FL','FR','RL','RR'):
        for joint in ('hip','thigh','calf'):
            body = m.body(f'{leg}_{joint}')
            body.mass[:] *= scale
            body.inertia[:] *= scale
    mujoco.mj_setConst(m,mujoco.MjData(m))


def scenario(n, index):
    rng = np.random.default_rng(SEED+index)
    cmd = rng.uniform([.25,-.20,-.30],[.8,.20,.30],(n,3)).astype(F)
    seeds = rng.integers(0,2**31-1,(2,n),dtype=np.int32)
    return cmd,seeds


@torch.inference_mode()
def run_block(actor,setting,index,n,steps):
    _,bandwidth,cap,noise,scale = setting
    cmd,seeds = scenario(n,index)
    b = 2*n
    width = b*len(SPEC)
    pool = Pool(width,threads=8,comp=cap,bandwidth=bandwidth)
    if scale != 1.:
        change_nominal(pool,scale)
    spec = SPEC.repeat(b,0)
    o,_,_ = pool.advance(spec[:2*b],seeds=np.tile(seeds.ravel(),2),noise=noise)
    command = torch.from_numpy(np.tile(cmd,(2*len(SPEC),1)))
    previous,history = torch.zeros(2*b,12),None
    dt_scale = torch.tensor([5.,10.,20.]*4)
    warm = WARM[index]
    rows = (MOTHER[:,None]*b+np.arange(b)[None]).ravel()
    traces = []
    for t in range(warm+steps):
        if t == warm:
            pool.fork(rows[2*b:],np.arange(2*b,width))
            history,previous,o = history[rows],previous[rows],o[rows]
        x = torch.from_numpy(o)
        history = push(history,frame(x,command[:len(o)],previous,t),t,5)
        # 各干预和两次噪声重复分开前向，保持相同命令始终位于相同的矩阵行。
        a = torch.cat([actor(h) for h in history.split(n)],0)
        du = (-x[:,30:42]/dt_scale).clamp(-cap,cap)
        previous = a+du
        # 物理评分和名义分解量只在动作执行后写入，不进入下一帧或历史。
        o,y,truth = pool.advance(spec[:len(o)],a.numpy(),teacher=t>=warm)
        if t>=warm:
            tel = pool.telemetry(width)
            diag = pool.diagnostics(width)
            row = np.concatenate((o,y,truth[:,61:73],diag[:,:36],tel[:,-1,:24],du.numpy()),-1)
            traces.append(row.reshape(len(SPEC),2,n,-1))
    pool.close()
    # [arm,repeat,command,time,channel]，末维为传感62、评分24、真实足力12、
    # 估计足力12、重建接触力矩12、名义偏置12、估计指令12、电机侧反馈12、补偿12。
    data = np.stack(traces,3)
    assert np.isfinite(data).all()
    np.testing.assert_array_equal(data[0],data[-1])
    if noise==0.:
        np.testing.assert_array_equal(data[:,0],data[:,1])
    return cmd,seeds,data


def collect():
    OUT.mkdir(parents=True,exist_ok=True)
    actor = load_actor('cpu',CHECKPOINT)
    spec = dict(seed=SEED, warm=WARM, steps=STEPS, per_stratum=PER_STRATUM,
                actor=str(CHECKPOINT.relative_to(ROOT)), settings=SETTINGS, cases=CASES,
                post_specs=SPEC.tolist(), mother=MOTHER.tolist(), period=.02)
    (OUT/'settings.json').write_text(json.dumps(spec,indent=2)+'\n')
    for setting in SETTINGS:
        tic = time.monotonic()
        for index in range(len(WARM)):
            cmd,seeds,data = run_block(actor,setting,index,PER_STRATUM,STEPS)
            np.savez(OUT/f'{setting[0]}_{index}.npz',cmd=cmd,seeds=seeds,trace=data)
        print('completed',setting[0],round(time.monotonic()-tic,2),'s',flush=True)


def rms(x,axis=None):
    return np.sqrt(np.mean(np.square(x,dtype=np.float64),axis=axis))


def save_csv(filename, rows):
    with (OUT/filename).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(setting):
    files = [np.load(OUT/f'{setting}_{i}.npz') for i in range(len(WARM))]
    cmd = np.concatenate([f['cmd'] for f in files])
    trace = np.concatenate([f['trace'] for f in files],axis=2)
    return cmd,trace


def metrics(cmd,x):
    e = x[...,62:65]-cmd[None,:,None]
    return np.stack([rms(e[...,:2],(-1,-2)),rms(e[...,2],-1),
                     np.sqrt(x[...,79].mean(-1)),x[...,82].max(-1)],axis=-1).mean(0)


def score_feature(case,x):
    """四种已指定的传感标量。这里只评价离线辨别度，控制器无权读取类别。"""
    fz = x[...,100:110:3]
    if case == 'add5':
        return fz.sum(-1)
    if case == 'shift':
        return fz[...,[0,2]].sum(-1)-fz[...,[1,3]].sum(-1)
    if case == 'cut':
        return rms(x[...,134:137]-x[...,146:149],-1)
    return x[...,57]


def diagnostic(name,cmd,baseline,perturbed,cap,series,ranking):
    from scipy.stats import rankdata

    def auc(y0,y1):
        n = y0.size
        ranks = rankdata(np.r_[y0.ravel(),y1.ravel()])
        return (ranks[n:].sum()-n*(n+1)/2)/(n*n)

    a,b = baseline,perturbed
    d0,d1 = a[...,30:42],b[...,30:42]
    diff = d1-d0
    # 各命令两次 独立噪声，母状态共享时配对求差。时间维按突变后的反馈对齐。
    change = rms(diff,(0,1,3))
    floor = rms(d0[0]-d0[1],(0,2))
    stable = change[-50:].mean()
    threshold = np.quantile(rms(d0[0]-d0[1],-1),.95)
    detected = change>threshold
    sustained = np.flatnonzero(detected[2:] & detected[1:-1] & detected[:-2])
    dt = .02
    response = dt*(sustained[0]+1) if sustained.size else np.nan
    corr = np.corrcoef(diff[0].ravel(),diff[1].ravel())[0,1]
    # 仅对末两秒回归慢变成分。R 为名义偏置减重建指令，C 为估计接触广义力。
    q = b[...,50:,:]-a[...,50:,:]
    r = (q[...,122:134]-q[...,134:146]).mean(-2)
    c = q[...,110:122].mean(-2)
    contact_fraction = 1-rms(r-c)/rms(r)
    force = b[...,100:110:3]
    true_force = b[...,88:98:3]
    feature0 = score_feature(name,a)
    feature1 = score_feature(name,b)
    if series is not None:
        err_a = rms(a[...,62:64]-cmd[None,:,None,:2],-1).mean((0,1))
        err_b = rms(b[...,62:64]-cmd[None,:,None,:2],-1).mean((0,1))
        for i in range(STEPS):
            series.append(dict(case=name,seconds=dt*(i+1),delta_nm=change[i],noise_nm=floor[i],
                               rmse0=err_a[i],rmse1=err_b[i],
                               feature0=feature0[...,i].mean(),feature1=feature1[...,i].mean()))
        for label,begin,end in (('100ms',0,5),('500ms',0,25),('1s',0,50),('late',50,150)):
            p = rms(d0[...,begin:end,:],(-2,-1))
            u = rms(d1[...,begin:end,:],(-2,-1))
            f = feature0[...,begin:end].mean(-1)
            g = feature1[...,begin:end].mean(-1)
            ranking.append(dict(case=name,window=label,d_auc=auc(p,u),feature_auc=auc(f,g),
                                d0=p.mean(),d1=u.mean(),feature0=f.mean(),feature1=g.mean()))
    comp = np.abs(b[...,158:170])
    return dict(d0=rms(d0),d1=rms(d1),delta_20ms=change[0],delta_100ms=change[4],
                delta_500ms=change[24],delta_1s=change[49],delta_last=stable,
                late_cv=change[-50:].std()/stable, peak=change.max(),threshold=threshold,
                first_sustained_s=response,noise_nm=rms(d0[0]-d0[1]),repeat_corr=corr,
                pre_contact_nm=rms(r),contact_nm=rms(c),residual_nm=rms(r-c),
                contact_cancel_fraction=contact_fraction,
                fz_rmse=rms(force-true_force),
                total_fz_delta=(force-a[...,100:110:3]).sum(-1).mean(),
                total_fz_true_delta=(true_force-a[...,88:98:3]).sum(-1).mean(),
                comp_rms=rms(comp),comp_peak=comp.max(),
                cap_fraction=(comp>=cap-1e-7).mean() if cap>0 else 0.,
                vel_est_rmse=rms(b[...,54:56]-b[...,62:64]),
                slip=b[...,57].mean(),motor_gap=rms(b[...,134:146]-b[...,146:158]))


def summarize():
    series,ranking,rows,paired = [],[],[],[]
    gains = {}
    nominal = {}
    rng = np.random.default_rng(SEED+100)
    sample = rng.integers(PER_STRATUM,size=(3000,len(WARM),PER_STRATUM))
    sample += np.arange(len(WARM))[None,:,None]*PER_STRATUM
    sample = sample.reshape(3000,-1)
    for setting,bandwidth,cap,noise,scale in SETTINGS:
        cmd,data = read(setting)
        for case,old,new in CASES:
            ref,test = data[old],data[new]
            m0,m1 = metrics(cmd,ref),metrics(cmd,test)
            gains[setting,case] = m1[:,0]-m0[:,0]
            nominal[setting,case] = m1[:,0]
            details = diagnostic(case,cmd,ref,test,cap,series if setting=='base' else None,ranking)
            rows.append(dict(setting=setting,case=case,bandwidth=bandwidth,cap=cap,noise=noise,
                             nominal_scale=scale,control=m0[:,0].mean(),disturbed=m1[:,0].mean(),
                             cost_change=gains[setting,case].mean(),yaw=m1[:,1].mean(),
                             torque=m1[:,2].mean(),fall=m1[:,3].mean(),**details))
        del data,ref,test
    for variant,*_ in SETTINGS[1:]:
        for case in [row[0] for row in CASES]+['macro']:
            cases = [row[0] for row in CASES] if case=='macro' else [case]
            info = dict(variant=variant,case=case)
            for col,table in [('rmse',nominal),('attributable',gains)]:
                delta = np.mean([table['base',k]-table[variant,k] for k in cases],axis=0)
                lo,hi = np.quantile(delta[sample].mean(1),[.025,.975])
                info.update({col:delta.mean(),col+'_lo':lo,col+'_hi':hi})
            paired.append(info)
    save_csv('summary.csv',rows)
    save_csv('response.csv',series)
    save_csv('ranking.csv',ranking)
    save_csv('paired.csv',paired)
    figures(rows,series,paired)


def figures(rows,series,paired):
    import os
    os.environ['MPLCONFIGDIR'] = str(OUT/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    titles=['增加 5 kg 负载','5 kg 负载左移 9 cm','左前腿上限降至 25%','摩擦系数降至 0.25']
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained',sharex=True)
    for (case,*_),title,ax in zip(CASES,titles,axes.flat):
        selected=[r for r in series if r['case']==case]
        x=[r['seconds'] for r in selected]
        for field,label,color in [('delta_nm','同母干预差','#145284'),('noise_nm','重复噪声差','#b66027')]:
            ax.plot(x,[r[field] for r in selected],lw=1.7,label=label,color=color)
        ax.set_title(title,fontproperties=font)
        ax.set_ylabel('RMS (N·m)')
        ax.grid(alpha=.2)
        ax.spines[['right','top']].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0,3)
    for ax in axes[1]:
        ax.set_xlabel('突变后时间 (s)',fontproperties=font)
    axes[0,0].legend(prop=font,frameon=False)
    fig.savefig(OUT/'observer_response.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    selected=[r for r in paired if r['variant']=='no_comp']
    for j,(f,label,color) in enumerate([('rmse','受扰 RMSE 差','#145284'),
                                         ('attributable','扣除同母对照后的差','#b66027')]):
        vals=np.array([r[f] for r in selected])*1000
        lo=vals-np.array([r[f+'_lo'] for r in selected])*1000
        hi=np.array([r[f+'_hi'] for r in selected])*1000-vals
        ax.errorbar(vals,np.arange(5)+.18*(j-.5),xerr=[lo,hi],fmt='o',capsize=3,label=label,color=color)
    ax.set_yticks(np.arange(5),titles+['四类平均'],fontproperties=font)
    ax.axvline(0,color='grey',ls='--',lw=1)
    ax.invert_yaxis()
    ax.set_xlabel('开启补偿减关闭补偿 (mm/s)，负值有利于开启补偿',fontproperties=font)
    ax.spines[['right','top']].set_visible(False)
    ax.legend(frameon=False,prop=font)
    fig.savefig(OUT/'compensation.png',dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if not args.summarize:
        collect()
    summarize()


if __name__=='__main__':
    main()
