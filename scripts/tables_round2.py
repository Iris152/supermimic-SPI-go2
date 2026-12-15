# Copyright (c) 2026-2027 zh
"""按冻结实验生成关键对照表。运行 python scripts/tables_round2.py logs/round2/v1。"""
import sys
import json
from pathlib import Path
import numpy as np
from scripts.report_round2 import table
from src.round2.evaluation import SEEDS


def generate(root):
    info=json.loads((root/'summary.json').read_text())
    rec=info['records']
    lock=json.loads((root/'blind/lock.json').read_text())['locked']
    arm=lock['arm']
    selected='教师分支与方向损失' if arm=='distill' else '移除显式教师监督'
    def mean(m,key='linear',k=slice(1,None)):
        return np.mean(rec[m][key][k])
    def result(m):
        return [mean(m),mean(m,'yaw',slice(None)),mean(m,'torque',slice(None)),100*mean(m,'accept',slice(None))]
    txt=f"""# 组件消融和灵敏度分析

开发集采用 18293 号随机流，每类 20 条轨迹初查。另用 28976 号随机流按每类 24 条比较鲁棒辨识、短时偏差和附加平移方向。各监督设置选两个候选，用 39097 号随机流每类 24 条、三种子复核，比较关闭和 0.01 探测。在满足无扰、偏航、力矩和跌倒约束的配置中，以十一类扰动等权平均误差选择控制器。选择结果为{selected}，固定参数为 `{lock['kwargs']}`，探测幅度 {lock['probe']}。选择后方可打开盲测。除独立传感噪声测试外，各方法共用相同的物理日程和随机流。

![消融与模型收敛](figures/round2/ablation.png)

## 训练与预测

每次训练均保存最优世界模型、动作选择模型和完整曲线。下表列出最终选择的学生检查点在选模集上的误差，速度为 m/s。两种监督设置的候选集合不同，预测误差与相关性应在各自候选分布中理解。监督贡献以相同外部闭环工况判断。

"""
    grid=[]
    for s in SEEDS:
        for m in ['distill','plain']:
            path=root/'models'/str(s)/m
            read=lambda k:json.loads((path/(k+'.json')).read_text())
            st=read('student')
            grid.append([s,m,read('world')['step'],st['step'],st['linear_rmse'],st['yaw_rmse'],st['gain_pearson'],st['sign_hit'],st['margin']])
    txt+=table(['种子','监督','世界步','学生步','平移','偏航','收益 r','符号命中','校准余量'],grid)
    txt+="""
## 三种子独立闭环

固定模型保留同一历史编码、预测残差门控和优化预算，但不应用在线系数。仅辨识保留估计过程，不做梯度优化。监督消融使用另一种监督设置，保留相同优化器和门控超参数。平移指标按 11 类受扰工况，偏航和力矩按全部样本。

"""
    grid=[]
    for s in SEEDS:
        for m in ['full','fixed','identify','other']:
            name=f'{m}_{s}'
            a=rec[name]['identification']
            grid.append([s,m,*result(name),a['active_fraction'],a['active_cov'],a['rmse_xy']])
    txt+=table(['种子','方法','平移','偏航','力矩 RMS','非零 %','有效增益比例','增益方差','一步平移误差'],grid)
    d=info['comparison']['id_increment']
    txt+=f"""
完整方案相对固定模型的平移降幅为 {d['relative']:.3f}%，配对 95% 区间 [{d['ci'][0]:.3f}%, {d['ci'][1]:.3f}%]。该对照用于判断显式在线辨识在已使用历史特征和动态门控的情况下能提供多少增量。

## 主动探测

在相同 31 号模型上改变探测幅度，记录辨识信息和运动代价。协方差越小表明在当前近似模型下取得更多观测信息，不能单独证明实际动力学估计更准。

"""
    grid=[]
    for p in [0.,.005,.01,.02]:
        name='full_31' if p==lock['probe'] else f'probe{int(p*1000)}'
        a=rec[name]['identification']
        grid.append([p,*result(name),100*a['probe'],100*a['probe_case'][4],a['active_fraction'],a['active_cov'],a['rmse_xy'],100*mean(name,'fall',slice(None))])
    txt+=table(['幅度','平移','偏航','力矩','非零 %','探测 %','低摩擦探测 %','有效增益比例','增益方差','一步误差','跌倒 %'],grid)
    txt+="""
## 传感扰动

偏置、白噪声标准差及丢包触发率共同乘以下列倍率。保留 5 ms 标称量测延迟。结果仅支持所选仿真误差模型。

"""
    grid=[]
    for scale,m,b in [(.5,'half_full','half_base'),(1.,'full_31','baseline'),(2.,'twice_full','twice_base')]:
        grid.append([scale,mean(b),mean(m),100*(1-mean(m)/mean(b)),100*mean(m,'accept',slice(None)),
                 np.mean(rec[m]['estimator']['rmse']),100*mean(m,'fall',slice(None))])
    txt+=table(['倍率','传感基线','完整','降幅 %','非零 %','反馈速度误差','跌倒 %'],grid)
    (root/'ablation.md').write_text(txt)
    print(txt)


if __name__=='__main__':
    generate(Path(sys.argv[1]))
