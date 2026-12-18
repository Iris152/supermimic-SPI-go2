# Copyright (c) 2026-2027 zh
"""按工况生成闭环附表、跨种子敏感性、事件窗口和失败索引。
用法：PYTHONPATH=. .venv/bin/python scripts/round4_tables.py
"""
import csv
import json
from pathlib import Path
import numpy as np

from src.round4.protocol import CASES, GROUPS, SEEDS, START

ROOT = Path('logs/round4')
LABELS = ['无扰动','初始 4 kg','中途 5 kg','侧偏负载','高摩擦','低摩擦','左前腿','右前腿','纵推','侧推','偏航矩',
          '负载加侧推','低摩擦加侧推','偏载加高摩擦','负载加限力','7.5 kg','前侧偏载','摩擦 1.55','两侧异摩擦',
          '左后腿','右后腿','左后小腿','多关节','斜推','持续侧推','横滚矩','短冲量','卸载','渐加载','限力恢复','连续变化',
          '右前腿 25%','左后小腿 22%','三因素重扰','右后腿 28%']
NAMES = dict(zip(CASES,LABELS,strict=True))
TITLES = {'closed':'恒定指令，计分 5.8 秒','long':'变化指令，计分 30 秒'}
CORE = ('pace','feedback','r3_full','01_blind_d','scratch','fixed','prior','full')
GROUP = {'clean':'无扰','id':'分布内','combo':'未见组合','ood':'外推','main':'主扰动','stress':'重故障',
         'external':'外力或力矩','payload':'负载','friction':'摩擦','motor':'限力'}
PAIRS = [('full',b) for b in ('pace','feedback','r3_full','01_blind_d','scratch','fixed','prior','blind_d',
                             'frozen','no_gate','old_grad','tangent','no_z','short','frame','bias')]
PAIRS += [('tune1','scratch1'),('tune4','scratch4'),('response','prior'),('bias','prior'),('prior','fixed')]


def read(path):
    with (ROOT/path).open() as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with (ROOT/path).open('w') as f:
        w = csv.DictWriter(f,rows[0])
        w.writeheader()
        w.writerows(rows)


def tables(col,records):
    head = '| '+' | '.join(col)+' |'
    return '\n'.join([head,'|:--|'+'--:|'*(len(col)-1)]+['| '+' | '.join(map(str,r))+' |' for r in records])+'\n'


def paired(stage,n,methods):
    # 二级敏感性分析。工况内整轨迹配对，再以相同的序号对三组训练结果重采样。
    rng = np.random.default_rng(405001)
    scores = {name:np.load(ROOT/stage/(name+'-metrics.npz'))['xy'] for name in methods}
    rows = []
    groups = {'main':GROUPS['id']+GROUPS['combo']+GROUPS['ood'],'ood':GROUPS['ood'],'stress':GROUPS['stress']}
    for g,group in groups.items():
        idx = [CASES.index(c) for c in group]
        draws = rng.integers(n,size=(4000,len(idx),n),dtype=np.int16)
        weights = rng.multinomial(3,np.full(3,1/3),4000)/3
        stats = {}
        for name in methods:
            data = scores[name][:,idx]
            v = data[:,np.arange(len(idx))[None,:,None],draws].mean((2,3)).T
            stats[name] = data.mean((1,2)),(v*weights).sum(1)
        for a,b in PAIRS:
            if a not in methods or b not in methods:
                continue
            x,p = stats[a]
            y,q = stats[b]
            relative = (1.-p/q)*100.
            low,high = np.percentile(relative,[2.5,97.5])
            delta = (1.-x/y)*100.
            rows.append(dict(group=g,a=a,b=b,mean=100*(1-x.mean()/y.mean()),lo=low,hi=high,
                             **{str(seed):v for seed,v in zip(SEEDS,delta,strict=True)}))
    write(stage+'/training_uncertainty.csv',rows)
    return rows


def failures(stage,n):
    d = ROOT/stage
    ids = np.load(d/'schedule.npz')['ids']
    x = np.load(d/'full-metrics.npz')['xy'].mean(0)
    rows = []
    for name in ('feedback','fixed','r3_full','scratch','01_blind_d'):
        y = np.load(d/(name+'-metrics.npz'))['xy'].mean(0)
        for i,c in enumerate(CASES):
            j = np.argmax(x[i]-y[i])
            rows.append(dict(case=c,against=name,row=i*n+j,id=ids[i*n+j],full=x[i,j],reference=y[i,j],
                             delta=x[i,j]-y[i,j],fraction_worse=(x[i]>y[i]).mean()))
    write(stage+'/worst.csv',rows)


def duration(stage,n):
    # 补充持久恢复判别。首次短窗很早达标时，报告后续再次超阈值的比例。
    root = ROOT/stage
    with np.load(root/'schedule.npz') as q:
        cmd,event=q['cmd'][START:],q['event'][:,0]
    active = (event>0)&(np.arange(len(event))<31*n)
    start=event[active]-START
    rows=[]
    for name in CORE:
        for seed in SEEDS[:1] if name in ('pace','feedback') else SEEDS:
            out=np.load(root/f'{name}-{seed}.npz')['out']
            a = ((cmd[...,:2]-out[...,:2])**2).mean(-1)
            y=a[start[:,None]+np.arange(100),np.flatnonzero(active)[:,None]]
            bad=np.lib.stride_tricks.sliding_window_view(y,5,axis=1).mean(-1)>.04**2
            first=np.where((~bad).any(1),(~bad).argmax(1)+5,100)
            last=(bad*np.arange(1,bad.shape[1]+1)).max(1)+5
            relapsed=(bad & (np.arange(5,101)[None]>first[:,None])).any(1)
            # 至少还留五个有效的五拍窗才记为持续恢复，其余按两秒删失。
            stable=last<=96
            rows.append(dict(method=name,seed=seed,n=len(y),short=.02*first.mean(),relapse=relapsed.mean(),
                             durable=(.02*np.where(stable,last,100)).mean(),success=stable.mean()))
    write(stage+'/durable.csv',rows)


def section(stage):
    meta=json.loads((ROOT/'lock.json').read_text())[stage]
    names=meta['methods']
    n=meta['n']
    failures(stage,n)
    duration(stage,n)
    extra=paired(stage,n,names)
    base={(row['method'],row['group']):row for row in read(stage+'/summary.csv')}
    pairs={(p['a'],p['b'],p['group']):p for p in read(stage+'/paired.csv') if p['metric']=='xy'}
    def value(m,g,k='xy',scale=1000.,digits=3):
        return f"{float(base[m,g][k])*scale:.{digits}f}"
    def ci(p):
        return '%.2f [%.2f, %.2f]'%tuple(float(p[k]) for k in ('improve','lo','hi'))
    out=['## '+TITLES[stage],
         '每工况 '+str(n)+' 个独立母场景，首秒热身。单位均为 mm/s，偏航、姿态和动作另列。']
    out.append('### 逐方法分组')
    out.append(tables(['方法']+list(GROUP.values()),[[m]+[value(m,g,digits=2) for g in GROUP] for m in names]))
    out.append('### 逐工况与相对改善')
    out.append('末列以速度反馈为参照，单位为 %，方括号为按母轨迹配对的 95% 区间。')
    out.append(tables(['工况',*CORE,'相对反馈'],[[NAMES[c]]+[value(m,'case_'+c,digits=2) for m in CORE]+[ci(pairs['full','feedback','case_'+c])] for c in CASES]))
    out.append('### 安全与修正强度')
    out.append('主扰动等权。姿态为投影重力水平分量模的均方根。峰值取全样本最大值。触限为全部电机子步的百分比，修正幅度为最大绝对分量的时间均值，平滑为相邻修正差的均方根。跌倒计数按训练种子展开。')
    keys=[('yaw',1,5),('tilt',1,4),('torque',1,3),('worst_torque',1,2),('duty',100,5),('falls',1,0),
          ('release',100,2),('mag',1,4),('largest_du',1,4),('rough',1,4)]
    out.append(tables(['方法','偏航 rad/s','姿态','力矩 N·m','峰值 N·m','触限 %','跌倒','放行 %','幅度','最大','平滑'],
                      [[m]+[value(m,'main',*k) for k in keys] for m in names]))
    out.append('### 首次突变后的两秒')
    out.append('去除无事件场景。事件前 0.6 秒、事件后 0.3 秒及 2 秒为均方根，峰值先按轨迹取最大再平均。积分为逐拍双轴误差均方根的时间积分，单位 mm。首次达标按连续 5 拍的双轴合并 RMS 不超过 40 mm/s 判定，记录窗末时刻，未达标以 2 秒计。')
    rows=[]
    for group in ('main','ood','external','stress'):
        for m in CORE:
            rows.append([GROUP[group],m]+[value(m,group,k,1000.,2) for k in ['pre','early','post','peak','integral','recover']]+[value(m,group,'success',100.,2)])
    out.append(tables(['组','方法','事前','早期','两秒','峰值','积分','达标 ms','达标 %'],rows))
    out.append('### 固定三组训练结果与重采样种子的对照')
    out.append('改善按 100 × (1 − 前者 / 后者) 计算，正值为前者更好。左区间只重抽场景，右区间另按训练序号成对重抽三次，仅检验对训练波动的敏感性。单模型参照始终固定。另列各训练序号的改善率。')
    rows=[]
    for item in extra:
        g,a,b = item['group'],item['a'],item['b']
        if g=='stress' and b not in ('01_blind_d','r3_full','feedback','fixed'):
            continue
        rows.append([GROUP[g],a,b,ci(pairs[a,b,g]),'[%.2f, %.2f]'%(item['lo'],item['hi'])]+['%.2f'%item[str(s)] for s in SEEDS])
    out.append(tables(['组','前者','后者','均值与场景区间 %','双层区间 %','401','402','403'],rows))
    return '\n\n'.join(out)


if __name__=='__main__':
    report='# 第四轮闭环结果附表\n\n重故障单列，主扰动为 10 类分布内、4 类组合与 16 类外推的算术平均。外力、负载、摩擦、限力为补充切片，定义见统计脚本。完整原表在 logs/round4 下的 closed 和 long 目录。\n\n'
    Path('docs/round4_results.md').write_text(report+'\n\n'.join(section(s) for s in TITLES))
    print('Wrote closed-loop tables and sensitivity estimates')
