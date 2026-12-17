# Copyright (c) 2026-2027 zh
"""重建第三轮详细统计附表。用法：PYTHONPATH=. .venv/bin/python scripts/round3_tables.py"""
import json
from pathlib import Path
import numpy as np
from scripts.round3_figures import rows,NAMES,R,CASES,SEEDS

DOC=Path('docs/round3_results.md')
TEXT=[]


def note(s):
    TEXT.append(s+'\n')


def tab(header, values):
    TEXT.append('| '+' | '.join(header.split())+' |')
    TEXT.append('|'+'---|'*len(header.split()))
    for row in values:
        assert len(row)==len(header.split()), row
        TEXT.append('| '+' | '.join(str(a) for a in row)+' |')
    TEXT.append('')


def nums(row, keys, precision=5):
    return [f'{float(row[k]):.{precision}f}' for k in keys.split()]


def table():
    note('# 第三轮实验统计附表')
    if DOC.with_name('pace_supermimic_round3_report.md').is_file():
        note('主文见[第三轮研究报告](pace_supermimic_round3_report.md)。')
    note('工况、方法代码与原始 CSV 同名。所有速度单位为 m/s，偏航为 rad/s，力矩为 N·m。除明确标示百分比外，率均为 0 到 1 的比例。所有重抽区间均以冻结权重为条件。')
    m={(r['method'],r['group']):r for r in rows('closed/metrics.csv')}
    ab={(r['ref'],r['group']):r for r in rows('closed/paired.csv') if r['test']=='full'}
    arms=list(dict.fromkeys(r[0] for r in m))
    note('## 1　闭环对照全表')
    note('按每轨两轴时间均方根，再平均同组母场景和训练种子。无扰、11 类分布内受扰、4 类未见时序、6 类范围外和 21 类受扰分别列出。其余指标按全部 22 类。倾斜为投影重力两水平分量 RMS，动作幅度取无穷范数，变化为相邻修正量之差的逐关节 RMS。峰值是全部样本最大值。')
    tab('方法 无扰 分布内 时序 外推 受扰 偏航 力矩 峰值 触限 跌倒 倾斜 修正率 均幅 最大幅 变化',
        [[a]+[nums(m[a,k],'xy')[0] for k in ('clean','id','temporal','ood','all_disturbed')]+
         nums(m[a,'all'],'yaw torque peak duty fall tilt release norm max_norm jerk',4) for a in arms])
    note('## 2　逐工况的主要基线')
    keys=['baseline','feedback','r2_fixed','r2_bias','r2_full','fixed','bias','response','blind_d','full']
    tab('工况 '+' '.join(keys),[[NAMES[k]]+[nums(m[a,k],'xy')[0] for a in keys] for k in CASES])
    note('完整方法相对各控制器的平移误差降幅（%），正值表示完整方法误差较低。区间按 4,000 次工况内配对重抽计算，各工况探索性区间未作多重比较校正。')
    def ci(r):
        v,l,h=nums(r,'change lo hi',2)
        return f'{v} [{l}, {h}]'
    tab('工况 传感PACE 第二轮完整 第三轮固定 去直接扰动 仅名义适应',
        [[NAMES[k]]+[ci(ab[a,k]) for a in ('baseline','r2_full','fixed','blind_d','bias')] for k in CASES])
    note('## 3　训练种子与交互')
    seeds={(r['method'],int(r['seed']),r['group']):r for r in rows('closed/seeds.csv')}
    note('各训练种子 21 类受扰平移 RMSE，第二轮 31、41、51 分别映射到 301、302、303 列。末列为三个数的样本标准差。')
    arows=[]
    for arm in arms:
        if (arm,302,'all_disturbed') in seeds:
            v=[float(seeds[arm,s,'all_disturbed']['xy']) for s in SEEDS]
            arows.append([arm]+[f'{x:.6f}' for x in v+[np.std(v,ddof=1)]])
    tab('方法 301 302 303 标准差',arows)
    note('差中差按 RMSE 的绝对变化量计算，负值表示额外受益。wm_x_pace 将 11 与 00 两组的去直接扰动世界模型效果相减。actor_x_comp 比较观测开关在两种补偿条件下的效果。wm_d_x_adapt 比较有无直接扰动的完整适应减固定，wm_d_x_response 则代入完整减仅名义适应。')
    tab('对照 组 差中差 下界 上界',[[r['effect'],r['group']]+nums(r,'diff lower upper',7) for r in rows('closed/interaction.csv')])
    note('## 4　沿事件对齐的物理恢复')
    note('每类每种子 64 条。后窗 0.90 s，早期 0.20 s，峰值取前 0.50 s。累计量为瞬时双轴 RMS 的积分（m）。短时恢复成功率和时长按主文定义。末列给出失败按 0.90 s 截断的均值。')
    change={(r['method'],r['event']):r for r in rows('closed/changes.csv')}
    tab('事件 基线后窗 二轮后窗 固定后窗 完整前窗 早期 后窗 峰值 累计 成功率 成功均时 截断均时',
        [[k]+[nums(change[a,k],'post')[0] for a in ('baseline','r2_full','fixed')]+
         nums(v,'pre early post peak iae success time restricted') for (name,k),v in change.items() if name=='full'])
    note('关节损失证据达到或退出 0.30 的三连拍起点，时长为 s。分母为突变首拍仍处于目标另一侧的种子与轨迹组合，计数可含同母的不同种子。确认时刻还需加 40 ms。')
    tab('事件 符合 达到 比例 中位 事前 100ms 400ms 末窗',[[r['event'],r['eligible'],r['reached']]+nums(r,'rate median mean_before mean_100ms mean_400ms mean_end',4) for r in rows('activation.csv')])
    note('## 5　局部响应、排序和动作真值')
    g=[r for r in rows('gradient/summary.csv') if r['seed']=='pooled']
    note('列出相对雅可比误差、总代价梯度余弦、十二分量符号命中、同母 48 种干预的 Pearson 和 Spearman、收益正负命中及进入真实前五的比例。pre 为首次事件前且六拍不跨越事件，post 自首次事件当拍起，early 和 late 按距最近已发生事件是否小于 20 拍划分。')
    tab('分组 模型 母拍 J平移 J三速 J力矩 余弦 符号 Pearson Spearman 方向 前五',
        [[r['group'],r['model'],r['n']]+nums(r,'jxy j3 torque cosine sign pearson spearman direction top5',4)
         for r in g if r['group'] in ('all','stable','pre','post','early','late','ood_post')])
    note('下表只在各自非零修正中计算实际平移与联合成本收益、负收益比例及预测相关。')
    tab('方法 次数 平移收益 负比例 r ρ 命中 联合收益 负比例 r ρ 命中',
        [[r['model'],r['n_active']]+nums(r,'linear_nonzero linear_harm linear_r linear_rho linear_hit chosen_nonzero chosen_harm chosen_r chosen_rho chosen_hit',6) for r in g if r['group']=='all'])
    note('两组逐拍独立随机干预序列。预测 RMSE 和差分 RMSE 都先在单母两组序列内求根，再跨母与种子平均。零响应是预测干预差为零的误差。')
    tab('模型 平移预测 平移差分 零响应 第1拍差分 第3拍差分 第6拍差分 偏航预测 姿态预测 力矩预测',
        [[r['model']]+nums(r,'xy_pred xy_delta xy_null xy_delta_1 xy_delta_3 xy_delta_6 yaw_pred gravity_pred load_pred',6)
         for r in rows('gradient/sequence.csv') if r['seed']=='pooled' and r['group']=='all'])
    note('## 6　训练选择、30 秒闭环和计算预算')
    note('九个模型各自的最优验证检查点。分支分布包括第二轮建议，不能与实际执行动作直接横比。')
    tab('种子 模型 步数 选择分 轨迹损失 配对损失 平移 偏航 收益相关 方向',
        [[r['seed'],r['variant'],r['step']]+nums(r,'selection val_abs val_delta rmse yaw pearson hit') for r in rows('selected.csv')])
    tab('长时方法 22类平移 偏航 力矩 峰值 触限 跌倒 倾斜 修正率 均幅',
        [[r['method']]+nums(r,'xy yaw torque peak duty fall tilt release norm') for r in rows('long/metrics.csv') if r['group']=='all'])
    timing=json.loads((R/'timing.json').read_text())
    tab('设备 分段 P50 P95 P99 最大 超20ms次数',
        [[device,k]+[f'{x:.4f}' for x in v]+[t['overruns'][k]] for device,t in timing.items() for k,v in t['latency'].items()])
    note('## 7　冻结后的独立路径对照')
    routes = {(r['method'],r['group']):r for r in rows('routes/summary.csv')}
    paired = {r['ref']:r for r in rows('routes/paired.csv') if r['group']=='all_disturbed'}
    tab('方法 无扰 分布内 时序 外推 受扰 受扰偏航 01_full相对降幅及区间（%）',
        [[a]+[nums(routes[a,k],'xy')[0] for k in ('clean','id','temporal','ood','all_disturbed')]+
         nums(routes[a,'all_disturbed'],'yaw')+[ci(paired[a]) if a!='01_full' else '—'] for a in dict.fromkeys(r[0] for r in routes)])
    note('路径复核沿用冻结权重和动作预算，使用新的 704 条母场景。该对照在主盲测之后提出，单独统计。强度扫描全表见服务器 logs/round3/calf/summary.csv，配对差见同目录 paired.csv。')
    note('各工况对路径差异的贡献按该工况 11_full 减 01_full 的误差差值除以受扰 21 类差值总和计算。负数表示抵消净改善。两组各自做了匹配训练。')
    selected=['11_full','01','01_feedback','01_fixed','01_bias','01_blind_d','01_full']
    gap = np.array([float(routes['11_full',k]['xy'])-float(routes['01_full',k]['xy']) for k in CASES[1:]])
    tab('工况 '+' '.join(selected)+' 占净差额（%）',
        [[NAMES[k]]+[nums(routes[a,k],'xy',6)[0] for a in selected]+[f'{pct:.2f}']
         for k,pct in zip(CASES[1:],100*gap/gap.sum(),strict=True)])
    DOC.write_text('\n'.join(TEXT))


if __name__=='__main__':
    table()
