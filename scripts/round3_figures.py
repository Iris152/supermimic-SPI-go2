# Copyright (c) 2026-2027 zh
"""基于冻结物理轨迹和配对统计绘制论文图。用法：PYTHONPATH=. .venv/bin/python scripts/round3_figures.py"""
import csv
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from src.round3.protocol import CASES, SEEDS

R = Path('logs/round3')
FIG = Path('docs/figures/round3')
C = ['#007A75','#C55133','#284C81','#A67B1E','#65768B','#70479C']
LABELS = ['无扰动','中心负载','侧向负载','左前腿限力','低摩擦','负载与限力','负载与低摩擦',
          '途中加载','途中偏载','途中限力','途中降摩擦','加载后限力','加载后移除','限力后恢复','渐增偏载',
          '三次变化','前偏超范围','右前腿限力','左后小腿限力','更低摩擦','偏载与右前限力及低摩擦','右后腿恢复']
NAMES = dict(zip(CASES,LABELS))
FONT = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams.update({'font.family':FONT,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#CED8E3','axes.titlecolor':'#142E49','axes.labelcolor':'#1F3A53',
                     'xtick.color':'#425970','ytick.color':'#334A60','text.color':'#142E49','font.size':10,
                     'legend.frameon':False,'axes.unicode_minus':False,'axes.titlepad':11})


def rows(path):
    with (R/path).open() as f:
        return list(csv.DictReader(f))


def finish(fig,name,title):
    fig.suptitle(title,fontsize=15,weight='bold',x=.03,ha='left',y=.997)
    fig.tight_layout(pad=1.6)
    fig.savefig(FIG/(name+'.png'),dpi=170,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def track(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DFE7ED',linewidth=.65)


def outcomes():
    fig,axes = plt.subplots(1,3,figsize=(12.5,8.6),sharey=True)
    pairs = {(r['ref'],r['group']):r for r in rows('closed/paired.csv') if r['test']=='full'}
    for k,(ax,name,title) in enumerate(zip(axes,['baseline','r2_full','fixed'],['相对传感 PACE','相对第二轮完整模型','相对第三轮固定模型'])):
        ax.axvline(0,color='#5C6C79',lw=1)
        ax.axhspan(11.5,15.5,color='#FCF6E7')
        ax.axhspan(15.5,21.5,color='#ECF5F9')
        for i,case in enumerate(CASES):
            x,l,h = [float(pairs[name,case][key]) for key in ('change','lo','hi')]
            color = C[0] if l>0 else C[1] if h<0 else C[4]
            ax.plot([l,h],[i,i],lw=1.8,color=color)
            ax.scatter(x,i,color=color,s=27,zorder=3)
        ax.set_yticks(range(len(CASES)),LABELS)
        ax.set_title(title,loc='left')
        ax.grid(axis='x',color='#E2E8ED',lw=.5)
        ax.set_xlabel('平移误差降幅（%）')
    axes[0].set_ylim(21.8,-.8)
    finish(fig,'effects','逐工况配对效应与 95% 区间    ·    正值表示完整方法误差较低')


def transitions():
    z = np.load(R/'closed/curves.npz')
    fig,axes = plt.subplots(2,3,figsize=(12.5,6.5))
    tt = np.arange(-20,45)*.02
    for i,(event,label) in enumerate([('double_2','负载下左前腿突降至 25%'),('right_1','右前腿突降至 25%'),('calf_1','左后小腿突降至 22%')]):
        ax=axes[0,i]
        for m,n,col in [('baseline','传感 PACE',C[4]),('r2_full','第二轮',C[3]),('fixed','第三轮固定',C[2]),('full','第三轮完整',C[0])]:
            ax.plot(tt+.02,z[m+'__'+event][0]*1000,label=n,color=col,lw=1.8)
        ax.set_title(label,loc='left')
        ax.set_ylabel('平移 RMSE（mm/s）')
        if i==0:
            ax.set_ylim(top=ax.get_ylim()[1]*1.30)
            ax.legend(ncol=2,fontsize=8,loc='upper left')
        sub=axes[1,i]
        sub.plot(tt,z['full__'+event][2],color=C[1],lw=2,label='关节能力损失最大估计')
        sub.plot(tt,z['full__'+event][3],color=C[2],lw=1.8,label='总载荷代理量')
        sub.set_xlabel('距物理突变时刻（s）')
        sub.set_ylabel('归一化证据')
        if i==0:
            sub.legend(fontsize=8)
        for a in [ax,sub]:
            a.axvline(0,ls='--',lw=.9,color='#8294A9')
            track(a)
    finish(fig,'switch','突变后速度与在线证据    ·    上排为动作结束时的误差，下排为决策前的估计')


def gradient():
    fig,axes=plt.subplots(1,3,figsize=(12.9,4.8))
    g={(r['group'],r['model']):r for r in rows('gradient/summary.csv') if r['seed']=='pooled'}
    x = np.arange(4)
    for i,(metric,title) in enumerate([('j3','速度雅可比相对误差 ↓'),('cosine','联合代价梯度余弦 ↑'),('spearman','同母候选排序相关 ↑')]):
        ax=axes[i]
        for j,(key,label) in enumerate([('r2_full','第二轮'),('r3_blind_d','去直接扰动'),('r3_fixed','固定'),('r3_full','完整')]):
            vals=[float(g[k,key][metric]) for k in ('all','stable','early','ood_post')]
            ax.bar(x+(j-1.5)*.2,vals,width=.18,color=[C[4],C[3],C[2],C[0]][j],label=label)
        ax.set_title(title,loc='left')
        ax.set_xticks(x,['全部','稳定','突变初期','外推突变后'],fontsize=9)
        track(ax)
    axes[0].legend(ncol=2,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.09))
    finish(fig,'gradients','同母状态物理分叉    ·    两档中心差分，零动作重复核验')


def ablations():
    fig,axes=plt.subplots(1,2,figsize=(12.2,5.6))
    a={(r['method'],r['group']):float(r['xy'])*1000 for r in rows('closed/metrics.csv')}
    for i,(group,title) in enumerate([('id','训练覆盖内的 11 类扰动'),('ood','范围外的 6 类扰动')]):
        ax=axes[i]
        methods=[('baseline','传感 PACE'),('feedback','速度反馈'),('r2_full','第二轮完整'),('fixed','递推固定'),('bias','仅名义轨迹适应'),
                 ('response','仅动作响应适应'),('blind_d','去世界模型直接扰动'),('frame','只编码当前帧'),('full','完整')]
        y=np.arange(len(methods))
        vals=[a[k,group] for k,_ in methods]
        ax.barh(y,vals,height=.58,color=[C[4],C[4],C[3],C[2],C[2],C[2],C[2],C[2],C[0]])
        ax.set_yticks(y,[v for _,v in methods])
        ax.set_xlim(0,max(vals)*1.19)
        for j,v in enumerate(vals):
            ax.text(v+.45,j,f'{v:.2f}',va='center',fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title,loc='left')
        ax.set_xlabel('宏平均平移 RMSE（mm/s）')
    finish(fig,'ablation','固定基础 Actor 的闭环消融    ·    各工况等权')


def calf():
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    a={(r['method'],r['leg'],float(r['rate'])):float(r['xy'])*1000 for r in rows('calf/summary.csv')}
    rates=np.array([.22,.25,.32,.4,.55])
    for i,(leg,name) in enumerate([('RL','左后腿'),('RR','右后腿')]):
        ax=axes[i]
        for j,(k,label) in enumerate([('11_full','双通道与完整模型'),('01_blind_d','仅低层补偿与去扰动模型'),
                                      ('baseline','传感 PACE'),('raw01','同权重遮蔽 Actor 扰动')]):
            ax.plot(rates*100,[a[k,leg,r] for r in rates],marker='o',linestyle='-' if j<2 else '--',
                    color=[C[1],C[0],C[3],C[2]][j],label=label)
        track(ax)
        ax.set_xticks(rates*100)
        ax.set_title(name+'小腿电机',loc='left')
        ax.set_ylabel('突变后 3 s 平移 RMSE（mm/s）')
        ax.set_xlabel('剩余额定力矩（%）')
        if i==0:
            ax.legend(fontsize=8)
    finish(fig,'calf','独立强度试验    ·    低限幅下两条后腿的响应不对称')


def train():
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.2))
    for k,title,ax in zip(('val_delta','rmse'),('验证集配对差分损失','验证集平移 RMSE（mm/s）'),axes):
        for i,(key,name) in enumerate([('pace','完整'),('blind_d','无直接扰动'),('frame','单帧编码')]):
            all_rows=[rows(f'world/{s}/{key}.csv') for s in SEEDS]
            x=[int(r['step'])/1000 for r in all_rows[0]]
            v=np.array([[float(r[k]) for r in rs] for rs in all_rows])
            v*=1000 if k=='rmse' else 1
            ax.plot(x,v.mean(0),lw=1.55,color=C[i],label=name)
            ax.fill_between(x,v.min(0),v.max(0),color=C[i],alpha=.11)
        track(ax)
        ax.set_title(title,loc='left')
        ax.set_xlabel('优化步数（千）')
        ax.legend(fontsize=9)
    finish(fig,'training','世界模型验证曲线    ·    阴影为三种子范围')


if __name__=='__main__':
    FIG.mkdir(parents=True,exist_ok=True)
    for fn in (outcomes,transitions,gradient,ablations,calf,train):
        fn()
        print('rendered',fn.__name__)
    for name in ('observer_response','compensation'):
        shutil.copyfile(R/'observer'/(name+'.png'), FIG/(name+'.png'))
