# Copyright (c) 2026-2027 zh
"""生成盲测统计、图表和论文表格。运行 python scripts/report_round2.py logs/round2/v1。"""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.round2.metrics import summarize
from src.round2.protocol import CASES,ROOT
from src.round2.evaluation import SEEDS

LABELS=['无扰动','居中 5 kg','偏载 5 kg','左前腿限力','低摩擦','负载＋限力','负载＋低摩擦','途中加载','途中偏载','途中限力','途中降摩擦','连续变化']
TITLE=dict(baseline='传感 PACE',original='原始 SuperMimic',round1='第一轮 PACE',teacher='特权教师',
           full='完整方法',fixed='固定模型',identify='仅辨识',other='监督消融')
COLORS=['#596982','#007f79','#ce5939','#604e94']
plt.rcParams.update({'font.family':['Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.titleweight':'bold',
    'axes.titlelocation':'left','figure.facecolor':'white','axes.labelcolor':'#263449'})
FIG=ROOT/'docs/figures/round2'
DOC=ROOT/'docs'


def table(header,lines):
    def fmt(x):
        if isinstance(x,(int,np.integer)):
            return str(x)
        if isinstance(x,(float,np.floating)):
            return f'{x:.5f}'
        return str(x)
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+
                     ['| '+' | '.join(fmt(x) for x in line)+' |' for line in lines])+'\n'


def curves(root,results,rows,arm):
    def finish(fig,name):
        fig.savefig(FIG/(name+'.png'),dpi=170,bbox_inches='tight')
        plt.close(fig)
    FIG.mkdir(exist_ok=True,parents=True)
    def means(method,metric):
        return rows[method][metric].mean(-1)
    comp=results['comparison']['full']
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5),sharey=True,layout='constrained')
    v=np.arange(12)
    for j,m in enumerate(['baseline','full']):
        a.barh(v-.18+j*.36,means(m,'linear'),.33,color=COLORS[j],label=TITLE[m])
    a.set_yticks(v,LABELS)
    a.invert_yaxis()
    a.set_title('A    5.2 秒闭环平移误差')
    a.set_xlabel('RMSE  (m/s)')
    a.legend(frameon=False)
    lo,hi=np.array(comp['cis']).T
    b.hlines(v,lo,hi,color=COLORS[1],lw=2)
    b.scatter(comp['relatives'],v,c=COLORS[1],s=35)
    b.axvline(0,c=COLORS[0],lw=1)
    b.axvline(15,c=COLORS[2],ls='--',label='主要目标 15%')
    b.set_title('B    同母配对改善与 95% 区间')
    b.set_xlabel('平移 RMSE 降幅 (%)')
    b.legend(frameon=False)
    finish(fig,'paired')
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for i,m in enumerate(['baseline','identify','fixed','other','full']):
        a.barh(i,means(m,'linear')[1:].mean(),color=COLORS[int(m=='full')])
    a.set_yticks(np.arange(5),['传感 PACE','仅辨识','固定模型','监督消融','完整方法'])
    a.set_xlabel('11 类扰动 RMSE  (m/s)')
    a.set_title('A    组件对照')
    for j,s in enumerate(SEEDS):
        path=root/'models'/str(s)/arm/'curve.csv'
        series=np.genfromtxt(path,delimiter=',',names=True)
        b.plot(series['step'],series['linear_rmse'],color=COLORS[j],label=f'种子 {s}')
    b.set_title('B    独立选模轨迹的预测误差')
    b.set_ylabel('六步平移 RMSE  (m/s)')
    b.set_xlabel('优化步数')
    b.legend(frameon=False)
    finish(fig,'ablation')
    fig,axes=plt.subplots(2,3,figsize=(13,6),layout='constrained')
    records=results['records']
    for ax,key,name in zip(axes.flat,CASES[7:]+['double_second'],LABELS[7:11]+['连续变化 · 加载','连续变化 · 限力']):
        def series(k):
            return records[k]['events'][key]['velocity_curve']
        base=np.array(series('baseline'))
        t=(np.arange(len(base))-30)*.02
        full=np.mean([series('full_'+str(s)) for s in SEEDS],0)
        ax.plot(t,base,color=COLORS[0],label='传感 PACE')
        ax.plot(t,full,color=COLORS[1],label='完整方法')
        ax.axvline(0,color=COLORS[2],ls='--',lw=1)
        ax.set_title(name)
        ax.set_xlabel('相对突变时间 (s)')
        ax.set_ylabel('平移误差 (m/s)')
    axes.flat[0].legend(frameon=False)
    finish(fig,'transitions')
    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for k,ax in zip(['add5','shift','cut','ice'],axes.flat):
        data=np.mean([records['full_'+str(s)]['events'][k]['z_curve'] for s in SEEDS],axis=0)
        t=(np.arange(len(data))-30)*.02
        for i,label in enumerate(['左前','右前','左后','右后']):
            ax.plot(t,data[:,3+i],color=COLORS[i],label=label,lw=1.6)
        ax.axvline(0,c='#889199',ls='--')
        ax.set_title(LABELS[CASES.index(k)])
        ax.set_ylabel('分腿响应增益修正')
        ax.set_xlabel('相对突变时间 (s)')
    axes.flat[0].legend(ncol=2,frameon=False,fontsize=8)
    finish(fig,'latent')


def make(root):
    results,rows=summarize(root)
    rec=results['records']
    comp=results['comparison']['full']
    locked=json.loads((root/'blind/lock.json').read_text())['locked']
    arm=locked['arm']
    curves(root,results,rows,arm)
    def val(m,key,k=slice(None)):
        return float(rows[m][key][k].mean())
    def main(m):
        return val(m,'linear',slice(1,None))
    def headline(m):
        names=[f'{m}_{s}' for s in SEEDS] if m in ['full','other','identify','fixed'] else [m]
        return [TITLE[m],main(m),val(m,'linear',0),val(m,'yaw'),val(m,'torque'),
                max(rec[k]['peak_max'] for k in names),100*val(m,'duty'),100*val(m,'fall'),100*val(m,'accept')]
    def prop(key,k=slice(None)):
        return 100*(val('full',key,k)/val('baseline',key,k)-1)
    r=comp['relative']
    ci=comp['ci']
    count=sum(v[0]>0 for v in comp['cis'][1:])
    criteria=[['扰动宏平均降幅 ≥ 15%',r,r>=15],['配对 95% 下界 > 0%',ci[0],ci[0]>0],
              ['区间下界为正的扰动 ≥ 3 类',count,count>=3],['无扰动退化 ≤ 5%',prop('linear',0),prop('linear',0)<=5],
              ['偏航退化 ≤ 5%',prop('yaw'),prop('yaw')<=5],['力矩 RMS 退化 ≤ 5%',prop('torque'),prop('torque')<=5],
              ['跌倒率增量 ≤ 0 个百分点',100*(val('full','fall')-val('baseline','fall')),val('full','fall')<=val('baseline','fall')]]
    verdict='达到' if all(a[-1] for a in criteria) else '未达到'
    txt=f"""## 闭环结果和预先给定的验收条件

11 类扰动的宏平均平移 RMSE 从 {main('baseline'):.5f} 变为 {main('full'):.5f} m/s，降幅 {r:.2f}%，分层配对 95% 区间为 [{ci[0]:.2f}%, {ci[1]:.2f}%]。按全部条件联合判定，本轮**{verdict}**用户给定的成功标准。超过 20% 为进阶目标。

"""
    txt+=table(['目标','观测值','判定'],[[a,b,'通过' if c else '未通过'] for a,b,c in criteria])
    txt+='\n'+table(['方法','扰动 RMSE','无扰 RMSE','偏航 RMSE','力矩 RMS','峰值','触限 %','跌倒 %','非零 %'],
                     [headline(m) for m in ['original','round1','baseline','fixed','identify','other','full','teacher']])
    txt+="""
平移单位为 m/s，偏航为 rad/s，力矩为 N·m。力矩 RMS 先对单条轨迹的 12 关节及所有 5 ms 子步求均方根，之后平均。峰值取全试验最大绝对值。触限以每关节实际上限减 0.001 N·m 为阈值，分母为全部关节子步。跌倒按任一策略边界机身高度低于 0.14 m 或倾斜超过 60° 定义。跌倒不删除样本也不重置。传感器基线、完整方法和传感器消融共享冻结控制器。教师仅是带仿真信息的对照。

![分工况跟踪和置信区间](figures/round2/paired.png)

"""
    txt+=table(['工况','传感 PACE','完整','降幅 %','95% 区间 %','基线跌倒 %','完整跌倒 %','非零 %'],
               [[name,val('baseline','linear',k),val('full','linear',k),comp['relatives'][k],
                 '[%.2f, %.2f]'%tuple(comp['cis'][k]),100*val('baseline','fall',k),100*val('full','fall',k),
                 100*val('full','accept',k)] for k,name in enumerate(LABELS)])
    txt+="""
### 突变前后的响应

![按突变时刻对齐的闭环误差](figures/round2/transitions.png)

以下分别统计变化前 0.60 s 和变化后 2.00 s 的平移 RMSE，连续变化的第一次只跟踪至下一次突变。速度恢复定义为 10 步平均平移误差首次落至突变前 RMSE 的 1.2 倍加 0.005 m/s 内的窗口末端。辨识稳定时间定义为 7 维系数至末 20 步均值的距离，首次连续窗平均低于末段距离的 75 分位（下限 0.005）所需时间。它描述向自身末态靠拢的过程，不能证明物理参数估计正确。两项均有 0.20 s 最小观察窗，未达者只进入达到率，时间列为已达者中位数的种子平均。

"""
    events=[]
    for k,key in enumerate(CASES[7:]+['double_second']):
        for m in ['baseline','full']:
            arms=['baseline'] if m=='baseline' else [f'full_{s}' for s in SEEDS]
            data=[rec[w]['events'][key] for w in arms]
            def avg(k):
                return np.mean([d[k] for d in data])
            def at(k):
                t=[x[k]['median'] for x in data if x[k]['median'] is not None]
                return ('%.2f'%np.mean(t) if t else '未达')+' / %.1f%%'%(100*np.mean([x[k]['reached'] for x in data]))
            events.append([key,TITLE[m],avg('before'),avg('after'),avg('peak'),at('recovery'),
                           at('settling') if m=='full' else '—'])
    txt+=table(['事件','方法','突变前','突变后','前 0.5 s 峰值','恢复 s / 达到率','辨识 s / 达到率'],events)
    txt+="""
![各腿增益随突变变化](figures/round2/latent.png)

### 传感估计与运动预测

表中仅用传感基线的同一批轨迹核对估计误差。P95 为每帧两轴均方根误差的 95 分位，横纵标准差由有符号误差统计。可靠度是接触一致性指标，没有概率覆盖含义。

"""
    est=rec['baseline']['estimator']
    txt+=table(['工况','速度 RMSE','P95','横纵分量标准差','可靠度','滑移'],
               [[name,est['rmse'][k],est['p95'][k],'%.4f / %.4f'%tuple(est['sigma'][k]),est['rel'][k],est['slip'][k]] for k,name in enumerate(LABELS)])
    txt+="""
下表用完整方法每次实际决策的物理分叉，评价未来六步的预测。相关性只统计实际执行非零修正的样本，避免零对零抬高命中率。成本收益为不修正减执行修正的完整代价，速度收益以 m/s 表示。两者均用同一初态、同一传感噪声和后续冻结策略比较。相关性为描述统计，邻近周期不独立。

"""
    pairs=[]
    for s in SEEDS:
        a=rec[f'full_{s}']
        for what in ['cost','linear']:
            w=a['pair'][what]
            pairs.append([s,what,*[w.get(k,'—') for k in ['n','predicted','actual','rmse','pearson','spearman','hit']]])
    txt+=table(['种子','度量','非零次数','预测均值','实际均值','差值 RMSE','Pearson','Spearman','符号命中'],pairs)
    txt+='\n'+table(['种子','一步速度 RMSE','第六步速度 RMSE','非零幅度均值','最大值','条件数中位 / P99','增益激励 %','增益协方差均值'],
        [[s,a['identification']['rmse_xy'],np.mean(np.square(a['pair']['rmse6'][:2]))**.5,a['nonzero_mean'],a['correction_max'],
          '%.2f / %.2f'%(a['identification']['condition'][1],a['identification']['condition'][3]),
          a['identification']['active_fraction']*100,a['identification']['active_cov']]
         for s in SEEDS for a in [rec[f'full_{s}']]])
    txt+="""
幅度为 12 维归一化修正的无穷范数。条件数与协方差按带正则的标准化信息矩阵记录。每步偏差、四腿增益、协方差、实际激励、可信范围、反馈误差、候选代价差和结果保存在原始 NPZ 中。以下计数按最后触发的门控理由互斥归类。

"""
    txt+=table(['种子','放行','收益小','辨识或热身','不确定','超界','接触','姿态或输入','仅辨识','探测'],
               [[s,*rec[f'full_{s}']['identification']['reason']] for s in SEEDS])
    timing=json.loads((root/'timing.json').read_text())
    txt+="""
### 单环境计算开销

单线程，前 100 次预热，随后 520 次，单位 ms，记录中位数、P95 和 P99。GPU 分段同步。decision 包含观测传输、Actor、模型选择与动作回传，end_to_end 另含四个传感子步和原生 MuJoCo 仿真。后者包含额外物理成本，仍缺少真机通信、调度及电机驱动。

"""
    txt+=table(['设备','阶段','P50','P95','P99'],[[d,k,*v] for d in timing for k,v in timing[d]['summary'].items()])
    txt+='\n'
    for d in timing:
        p=timing[d]['summary']['end_to_end'][2]
        txt+=f"{d} 端到端 P99 为 {p:.2f} ms，{'超出' if p>20 else '低于'} 20 ms 周期预算。"
    txt+=' 真机时限须另测。应优先融合候选预测与代价算子，预分配历史缓存，并消除分段同步。\n'
    (root/'results.md').write_text(txt)
    print('criteria',criteria,flush=True)
    return results,rows


if __name__=='__main__':
    make(Path(sys.argv[1]))
