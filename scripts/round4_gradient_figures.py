# Copyright (c) 2026-2027 zh
"""根据独立物理分叉结果绘制相位与配对效应图。用法：.venv/bin/python scripts/round4_gradient_figures.py"""
import csv
import os
from pathlib import Path

HOME = Path('logs/round4/gradient')
os.environ['MPLCONFIGDIR'] = str((HOME/'mpl').resolve())
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, ticker
from matplotlib.font_manager import FontProperties
import numpy as np

FIG = Path('docs/figures/round4')
INK, MUTE, LIGHT = '#153045', '#40596B', '#D4DBDF'
TEAL, VIOLET, OCHRE, RED = '#00776B', '#5A5495', '#B27512', '#B7442B'
FONT = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams.update({'font.family':FONT, 'font.size':10,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':LIGHT,
                     'text.color':INK,'axes.labelcolor':INK,'axes.titlecolor':INK,
                     'xtick.color':MUTE,'ytick.color':MUTE,'legend.frameon':False,
                     'xtick.major.size':2.5, 'ytick.major.size':2.5})


def rows(name):
    with (HOME/'formal'/name).open() as f:
        return list(csv.DictReader(f))


def save(fig, filename):
    fig.savefig(FIG/filename,dpi=235,bbox_inches='tight',pad_inches=.15,facecolor='white')
    plt.close(fig)


def phases():
    groups = [f'phase_{i:02d}' for i in range(30)]
    table = {(r['group'],r['model']):r for r in rows('summary.csv') if r['seed']=='pooled'}
    flags = {r['group']:r for r in rows('flags.csv') if r['seed']=='pooled'}
    fig, axes = plt.subplots(3,1, figsize=(10.6,6.9),sharex=True, gridspec_kw={'hspace':.16})
    x = np.arange(30)
    for a in axes:
        a.set_xlim(-.5,29.5)
        a.tick_params(axis='x', length=0)
        a.set_axisbelow(True)
        a.axvline(14.5, lw=.85, ls='--', color=MUTE)
        a.grid(axis='y',lw=.7,color=LIGHT)
        a.spines['left'].set_visible(False)
        a.set_xticks(x)
    def curve(a,model,key,label,color,marker,style='-',scale=1):
        v = [scale*float(table[g,model][key]) for g in groups]
        a.plot(x,v,style,color=color,marker=marker,markersize=3.6,lw=1.6,label=label)
    for name, color, title in [('stable',TEAL,'参考差分稳定'),('switched',RED,'接触序列发生变化')]:
        width = .34
        axes[0].bar(x+width*(.5 if name=='stable' else -.5),[100.*float(flags[g][name]) for g in groups],
                    width=width,color=color,alpha=.92,label=title)
    axes[0].set_ylim(0,108)
    axes[0].set_ylabel('物理分叉占比（%）')
    axes[1].axhline(0,lw=.65,color=MUTE)
    axes[1].set_ylabel('联合代价梯度余弦')
    axes[1].yaxis.set_major_locator(ticker.MaxNLocator(5))
    for key,title,color,marker,style in [('scratch','随机初始化',OCHRE,'^','--'),('r3_full','第三轮完整',VIOLET,'s',':'),
                                         ('full','第四轮完整',TEAL,'o','-')]:
        curve(axes[1],key,'cosine',title,color,marker,style)
    for key,title,color,marker,style in [('no_gate','仅公共门限',RED,'s','--'),('full','加入风险筛选',TEAL,'o','-')]:
        curve(axes[2],key,'chosen_xy',title,color,marker,style,1.e3)
    axes[2].axhline(0,lw=.9,color=MUTE)
    axes[2].set_ylabel('平移收益（mm/s）')
    axes[2].set_xlabel('控制相位（绝对拍号对 30 取余）')
    fig.subplots_adjust(right=.82)
    for a in axes:
        a.legend(loc='center left',bbox_to_anchor=(1.005,.5),fontsize=9.5)
    fig.suptitle('不同步态相位的物理响应与动作选择', x=.065, y=.975, ha='left',fontsize=15,weight='bold')
    save(fig,'gradient_phase.png')


def effects():
    lookup = {(r['group'],r['metric'],r['b']):r for r in rows('paired.csv') if r['a']=='full'}
    columns = [('base_xy','零修正误差减少','mm/s',-1.e3),('response_xy','动作差分误差减少','μm/s',-1.e6),
               ('cosine','梯度余弦增加','',1.),('equal','等幅下降收益增加','联合收益 × 1000',1.e3)]
    labels = [('scratch','随机初始化'),('frozen','冻结动力学'), ('fixed','固定条件'),
              ('prior','仅物理证据'), ('bias','仅校正零轨迹'), ('response','仅校正响应'),
              ('blind_d','去模型扰动'), ('r3_full','第三轮完整')]
    fig, axes = plt.subplots(1,len(columns),figsize=(12.4,4.8),sharey=True)
    fig.subplots_adjust(wspace=.21,left=.125,right=.985,bottom=.18,top=.77)
    for a, (metric,title,unit,scale) in zip(axes,columns,strict=True):
        a.axvline(0,lw=.85,color=MUTE)
        a.xaxis.set_major_locator(ticker.MaxNLocator(4))
        a.grid(axis='x',lw=.5,color=LIGHT)
        a.set_axisbelow(True)
        a.tick_params(axis='y',length=0,pad=6)
        a.spines['left'].set_visible(False)
        for k in range(0,len(labels),2):
            a.axhspan(k-.5,k+.5,color='#F0F4F5',zorder=-2)
        for side, name, shade, marker, caption in [(-.12,'main',TEAL,'o','常规扰动'),(.12,'ood_post',VIOLET,'s','外推事件后')]:
            for j,(arm,_) in enumerate(labels):
                data = lookup[name,metric,arm]
                x,l,h = [float(data[key])*scale for key in ('diff','low','high')]
                a.plot([l,h], [j+side]*2, color=shade,lw=1.45)
                a.scatter(x,j+side,s=20,marker=marker,color=shade,zorder=3,label=caption if j==0 else '')
        a.set_title(title,fontsize=11,pad=10)
        a.set_xlabel(unit)
        a.tick_params(axis='x',labelsize=9)
    axes[0].set_yticks(np.arange(len(labels)),[t for _, t in labels])
    axes[0].set_ylim(len(labels)-.5,-.5)
    fig.suptitle('第四轮完整方法相对各对照的差异与 95% 配对区间',x=.018,y=.975,ha='left',fontsize=15,weight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right',bbox_to_anchor=(.98,.98),ncol=2)
    save(fig,'gradient_effects.png')


if __name__ == '__main__':
    FIG.mkdir(parents=True,exist_ok=True)
    phases()
    effects()
