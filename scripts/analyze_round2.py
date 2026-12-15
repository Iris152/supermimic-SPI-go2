# Copyright (c) 2026-2027 zh
"""盲测后作用分解和动作增益诊断，运行 python scripts/analyze_round2.py logs/round2/v1。"""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.report_round2 import table,FIG,plt,COLORS,LABELS
from src.round2.evaluation import SEEDS
from src.round2.metrics import bootstrap


def main(root):
    s=json.loads((root/'summary.json').read_text())['records']
    dst=root/'blind'
    out=[]
    compare={}
    variants=['full','fixed','bias','gain','identify','other']
    for name in variants:
        merged=[]
        for seed in SEEDS:
            with np.load(dst/f'{name}_{seed}.npz') as d:
                e=d['out'][:,:,:2]-d['cmd'][None,:,:2]
                merged.append(np.sqrt((e**2).mean((0,2))).reshape(12,-1))
        compare[name]=np.array(merged)
    for name in variants:
        metric=compare[name]
        ci=bootstrap(metric.mean(0),compare['full'].mean(0))
        out.append([name,*metric[:,1:].mean((1,2)),metric[:,1:].mean(),ci['relative'],'[%.3f, %.3f]'%tuple(ci['ci'])])
    text="""
## 辨识分量与实际动作后果

bias 只把偏差和短时创新施加于运动预测，gain 只把腿部增益施加于动作导数。二者共享同一传感反馈和不确定性计算。表中正数表示加入全部分量后相对该变体的平移误差降幅。置信区间按母轨迹配对重抽，包含相同的所有工况及三个冻结模型。

"""
    text+=table(['对照','31','41','51','宏平均','完整相对对照 %','95% 区间 %'],out)
    key=[]
    metrics=[]
    for seed in SEEDS:
        with np.load(dst/f'full_{seed}.npz') as d:
            use=np.abs(d['du']).max(-1)>1e-7
            pred,real=d['linear_gain'],d['actual_linear']
            key.append(np.stack([pred[use],real[use],d['alarm'][use],d['condition'][use]],1))
            metrics.append([seed,100*(real[use]<0).mean(),100*(d['gain'][use]<0).mean(),100*(d['actual_gain'][use]<0).mean(),
                        np.sqrt(np.mean((d['out'][:,:,:2]-d['pred1'][:,:,:2])**2)),
                        np.abs(real[~use]).max()])
    text+="""
下表中反向比例为已执行非零动作中实际平移收益小于零的比例，联合代价与平移误差可能有不同的改进方向。末列检验未修改动作时两条重复物理轨迹的一致性。六步影子实验不包含后续五次重新优化，因此不能用单步收益相加预测整段回合收益。

"""
    text+=table(['种子','平移反向 %','预测总代价变差 %','实测总代价变差 %','一步平移 RMSE','零修正最大差'],metrics)
    a=np.concatenate(key)
    cuts=np.quantile(a[:,0],np.linspace(0,1,11))
    group=np.searchsorted(cuts[1:-1],a[:,0])
    points=[]
    for k in range(10):
        x=a[group==k]
        points.append([len(x),*x[:,:2].mean(0),100*(x[:,1]>0).mean(),np.percentile(x[:,1],10),np.percentile(x[:,1],90)])
    p=np.asarray(points)
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    left.fill_between(p[:,1]*1000,p[:,4]*1000,p[:,5]*1000,alpha=.15,color=COLORS[1],label='实测 10–90 分位')
    left.plot(p[:,1]*1000,p[:,2]*1000,'o-',color=COLORS[1],label='实测均值')
    left.plot(p[:,1]*1000,p[:,1]*1000,'--',lw=1,color=COLORS[0],label='完全校准')
    left.axhline(0,c='#475569',lw=.7)
    left.set(xlabel='预测平移收益 (mm/s)',ylabel='实测平移收益 (mm/s)')
    left.set_title('A    预测收益十分位组')
    left.legend(frameon=False)
    diff=100*(1-compare['full'].mean((0,2))/compare['fixed'].mean((0,2)))
    right.barh(range(12),diff,color=[COLORS[1] if d>=0 else COLORS[2] for d in diff])
    right.set_yticks(range(12),LABELS)
    right.invert_yaxis()
    right.axvline(0,color=COLORS[0],lw=1)
    right.set_xlabel('相对固定模型的平移误差降幅 (%)')
    right.set_title('B    在线辨识的增量')
    fig.savefig(FIG/'gains.png',dpi=170,bbox_inches='tight')
    plt.close(fig)
    text+='\n![预测收益与辨识增量](figures/round2/gains.png)\n\n'
    text+=table(['动作数','预测均值','实测均值','实际正收益 %','P10','P90'],points)
    text+='\n图中以预测平移收益排序。表内单位为 m/s，分位带描述单步结果的离散性。所有分组均在冻结评估完成后计算，不反馈到控制器。\n'
    (root/'diagnostics.md').write_text(text)
    print(text)


if __name__=='__main__':
    main(Path(sys.argv[1]))
