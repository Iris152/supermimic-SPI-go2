# Copyright (c) 2026-2027 zh
"""从训练 CSV、配对结果和闭环原始数组生成报告图。
用法：MPLCONFIGDIR=logs/round4/mpl PYTHONPATH=. .venv/bin/python scripts/round4_figures.py
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from scripts.round4_tables import NAMES, ROOT, read, write
from src.round4.protocol import CASES, START, SEEDS

OUT = Path('docs/figures/round4')
COLORS = dict(full='#067C68',fixed='#CD641D',scratch='#8657A2',r3_full='#426998',feedback='#4F5963',
              pace='#82544B',prior='#AC5259',frozen='#C8761C',blind_d='#D5894F',**{'01_blind_d':'#A84C66'})
N = dict(full='第四轮完整',fixed='第四轮固定',scratch='随机初始化',r3_full='第三轮完整',feedback='速度反馈',
         pace='传感 PACE',prior='仅物理证据',frozen='冻结原主干',blind_d='无直接扰动',**{'01_blind_d':'第三轮 01'})
mpl.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],'font.size':10,'axes.titleweight':'bold',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#96A0AD','axes.labelcolor':'#253847',
                     'axes.titlecolor':'#213748','xtick.color':'#354854','ytick.color':'#354854','legend.frameon':False,
                     'axes.unicode_minus':False,'axes.axisbelow':True})


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=210,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def learn():
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    for model,name in [('tune','full'),('scratch','scratch'),('frozen','frozen')]:
        runs=[read(f'world/{s}/{model}.csv') for s in SEEDS]
        x=np.array([int(q['step']) for q in runs[0]])/1000.
        for field,ax,title in zip(('xy','dxy'),axes[0],['六拍速度误差','动作响应误差']):
            y=1000*np.array([[float(r[field]) for r in chunk] for chunk in runs])
            ax.plot(x,y.mean(0),lw=2,color=COLORS[name],label=N[name])
            ax.fill_between(x,y.min(0),y.max(0),color=COLORS[name],alpha=.12)
            ax.set(title='选模集  /  '+title,xlabel='更新次数（千次）',ylabel='RMSE（mm/s）')
            ax.grid(axis='y',alpha=.25)
    axes[0,0].legend()
    e={r['model']:float(r['cosine']) for r in read('gradient/formal/efficiency.csv') if r['seed']=='pooled' and r['group']=='main'}
    s={(r['method'],r['seed']):float(r['xy'])*1000 for r in read('closed/seeds.csv') if r['group']=='main'}
    for name,arms in [('full',('tune1','tune4','full')),('scratch',('scratch1','scratch4','scratch'))]:
        x=np.arange(3)
        y=np.array([[s[a,str(seed)] for seed in SEEDS] for a in arms])
        axes[1,0].plot(x,[e[a] for a in arms],'o-',color=COLORS[name],lw=2,label=N[name])
        axes[1,1].plot(x,y.mean(-1),'o-',color=COLORS[name],lw=2,label=N[name])
        axes[1,1].scatter(np.repeat(x,3),y.flatten(),color=COLORS[name],alpha=.35,s=18)
    for ax,title,unit in zip(axes[1],['同母分叉梯度方向','恒定指令闭环平移误差'],['余弦相似度','RMSE（mm/s）']):
        ax.set_xticks(range(3),['5 120','20 480','40 960'])
        ax.set(title='主扰动盲测  /  '+title,xlabel='新增训练母状态数',ylabel=unit)
        ax.grid(axis='y',alpha=.25)
    finish(fig,'learning')


def cases():
    d = {(r['method'],r['group']):float(r['xy'])*1000 for r in read('closed/summary.csv')}
    p = {r['group']:r for r in read('closed/paired.csv') if r['a']=='full' and r['b']=='feedback' and r['metric']=='xy'}
    fig,(left,right) = plt.subplots(1,2,figsize=(11.2,10.4),sharey=True,layout='constrained')
    for ax in (left,right):
        for y in (.5,10.5,14.5):
            ax.axhline(y,color='#BAC5C9',lw=.85)
        ax.grid(axis='x',alpha=.24)
    y=np.arange(31)
    names=['case_'+c for c in CASES[:31]]
    for m,marker in zip(('feedback','r3_full','full'),('s','^','o')):
        x=[d[m,g] for g in names]
        left.scatter(x,y,marker=marker,s=29,label=N[m],color=COLORS[m])
    left.set_yticks(y,[NAMES[c] for c in CASES[:31]])
    left.invert_yaxis()
    left.set_title('恒定指令下的平移 RMSE（mm/s）')
    left.legend(loc='upper right')
    right.set_title('相对速度反馈改善（%，配对 95% 区间）')
    right.axvline(0,color='#344854',lw=1)
    for i,g in enumerate(names):
        v,low,high=[float(p[g][k]) for k in ['improve','lo','hi']]
        c=COLORS['full'] if low>0 else '#98583C'
        right.hlines(i,low,high,color=c,lw=1.6)
        right.scatter([v],[i],s=26,color=c)
    finish(fig,'cases')


def events():
    d = ROOT/'closed'
    fig,axes = plt.subplots(2,2,figsize=(11.5,6.2),layout='constrained')
    times=np.arange(-30,100)*.02
    with np.load(d/'aligned.npz') as q:
        for ax,c in zip(axes.flatten(),['mass','sustain','pulse','old_rl22']):
            for m in ['feedback','r3_full','fixed','01_blind_d','full']:
                data=q[m][CASES.index(c)]*1000
                ax.plot(times,data.mean(0),lw=2.0 if m=='full' else 1.25,label=N[m],color=COLORS[m])
            ax.axvline(0,color='k',lw=.7)
            if c in ('sustain','pulse'):
                ax.axvspan(0,1.8 if c=='sustain' else .04,alpha=.12,color='#5E85BD')
            ax.set(title=NAMES[c],xlabel='相对首个事件（秒）',ylabel='平均双轴误差（mm/s）',xlim=(-.6,2.))
            ax.grid(axis='y',alpha=.2)
    axes[1,1].legend(fontsize=8,loc='upper left')
    finish(fig,'events')


def histories():
    d = ROOT/'closed'
    with np.load(d/'schedule.npz') as q:
        event,cmd=q['event'],q['cmd'][START:]
    samples=[]
    for seed in SEEDS:
        with np.load(d/f'full-{seed}.npz') as f:
            z=f['z']
            samples.append(np.stack([np.sqrt(np.square(f['out'][...,:2]-cmd[...,:2]).mean(-1))*1000,
                                     np.sqrt(np.square(f['innovation']).mean(-1)),z[...,12],z[...,:12].max(-1),
                                     np.abs(f['du']).max(-1)],-1))
    v=np.mean(samples,0)
    fig,axes=plt.subplots(4,3,figsize=(12,8.2),layout='constrained',sharex=True)
    rows=[]
    for i,c in enumerate(['mass','pulse','old_rl22']):
        idx=CASES.index(c)*48+np.arange(48)
        raw=v[event[idx,:1]-START+np.arange(-25,130),idx[:,None]]
        y=raw.mean(0)
        axes[0,i].set_title(NAMES[c])
        for j,k in enumerate((0,1,3 if i==2 else 2,4)):
            ax=axes[j,i]
            x=np.arange(-25,130)*.02
            ax.plot(x,y[:,k],color=['#165C8B','#A95D1F','#166A5F','#6E5090'][j],lw=1.4)
            ax.axvline(0,lw=.8,color='#414D5B')
            ax.grid(axis='y',alpha=.25)
            ax.set_ylabel(['速度误差（mm/s）','标准化残差 RMS','最大限力证据' if i==2 else '合力证据','最大绝对修正'][j])
            ax.set_xlim(-.5,2.55)
        axes[-1,i].set_xlabel('相对事件（秒）')
        for group,start,stop in [('pre',-25,0),('onset',0,5),('early',5,20),('late',50,120)]:
            key=['error_mm','innovation','load','loss','amplitude']
            rows.append(dict(case=c,window=group,**dict(zip(key,y[25+start:25+stop].mean(0)))))
    write('event_signals.csv',rows)
    finish(fig,'history')


def duration():
    fig,axes = plt.subplots(1,2,figsize=(11.2,3.5),layout='constrained')
    d=ROOT/'long'
    cmd=np.load(d/'schedule.npz')['cmd'][START:]
    for m in ('feedback','r3_full','fixed','scratch','01_blind_d','full'):
        values=[]
        for s in SEEDS[:1] if m=='feedback' else SEEDS:
            out=np.load(d/f'{m}-{s}.npz')['out']
            values.append(np.square(out[...,:2]-cmd[...,:2]).mean(-1))
        y=np.stack(values).reshape(len(values),60,25,35,8).mean((0,2,4))
        for j,sl in enumerate([slice(1,31),slice(31,35)]):
            axes[j].plot(.25+np.arange(60)*.50,np.sqrt(y[:,sl]).mean(-1)*1000,
                         color=COLORS[m],lw=2 if m=='full' else 1.1,label=N[m])
    for title,ax in zip(['主扰动 30 类','重故障 4 类'],axes):
        for t in range(2,30,3):
            ax.axvspan(t,t+.6,color='#7589B8',alpha=.1)
        ax.set(title=title,ylabel='半秒窗口平移 RMSE（mm/s）',xlabel='计分时间（秒）',xlim=(0,30))
        ax.grid(axis='y',alpha=.25)
    axes[1].legend(loc='lower right',ncol=2,fontsize=8)
    finish(fig,'duration')


if __name__=='__main__':
    learn()
    cases()
    events()
    histories()
    duration()
    print('Rendered five quantitative figures')
