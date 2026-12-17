# Copyright (c) 2026-2027 zh
"""仅选模数据的离线诊断。真实上限只在比较干预标签时替换投影，无控制器和物理回写。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_counterfactual.py
"""
from pathlib import Path
import csv
import torch
from agents.supermimic.response3 import Controller
from src.round3.protocol import SEEDS


@torch.no_grad()
def main():
    root = Path('logs/round3')
    blocks = [torch.load(root/'data'/f'val_{s}.pt', weights_only=True) for s in (47098,47099)]
    h, z, u, y, meta = [torch.cat([v[k] for v in blocks]).cuda().float() for k in ('h','z','u','y','source')]
    # 同一时标内错配不同母轨迹，消除证据与当前历史的关联，不能作为部署算法。
    wrong = z.reshape(-1,192,17).roll(73, dims=1).reshape(-1,17)
    pooled = z.clone()
    pooled[:, :12] = z[:, :12].reshape(-1,4,3).amax(-1).repeat_interleave(3, -1)
    # 同腿共因启发式，上限证据只改变动作投影，保持名义与隐状态估计不动。
    known = z.clone()
    known[:, :12] = 0.
    known[:, :3] = 1.-meta[:,6:7]
    stable = (meta[:, 1] >= meta[:, 2]+20)
    subsets = dict(all=torch.ones_like(stable), weak=stable & (meta[:, 6]<.45),
                   saturated=z[:, :12].amax(-1)>.3, ordinary=stable & (meta[:,6]==1))
    # 估计载荷相关与饱和证据覆盖不参与权重选择。
    low = meta[stable, 6]<.45
    high = meta[stable, 6]==1.
    detected = z[stable,:12].amax(1)>.3
    print('mothers', len(y), 'load correlation', float(torch.corrcoef(torch.stack([z[stable,12],meta[stable,3]]))[0,1]),
          'detection', float(detected[low].float().mean()), 'false alarm', float(detected[high].float().mean()))
    results = []
    for seed in SEEDS:
        m = Controller(root/'world'/str(seed)/'pace.pt', len(z), 'cuda', 'full').model
        enc = m.encode(h)
        base = m.dynamics(enc, z*0)
        post = m.dynamics(enc, z)
        oracle = m.dynamics(enc, known)
        choices = dict(fixed=base, full=post, wrong=m.dynamics(enc, wrong),
                       cap_only=(*base[:3], post[3]), learned_only=(*post[:3], base[3]),
                       pooled=(*post[:3], m.dynamics(enc, pooled)[3]),
                       true_cap=(*post[:3], oracle[3]))
        for name, parts in choices.items():
            pred = m.rollout(parts, u)
            e = pred-y
            # 前两组冲击与各自反向的物理响应，第三四组为连续或延迟干预。
            diff = e[:, 1:3, :, :3]-e[:, 5:7, :, :3]
            scale = m.delta[:3]
            relative = (diff/scale).square().mean((1,2,3)).sqrt()
            paired = diff[..., :2].square().mean((1,2,3)).sqrt()
            speed = e[:, 0, :, :2].square().mean((1,2)).sqrt()
            for key, mask in subsets.items():
                results.append(dict(arm=name, group=key, seed=seed, n=int(mask.sum()),
                                    normalized=float(relative[mask].mean()), paired=float(paired[mask].mean()),
                                    state=float(speed[mask].mean())))
    with (root/'diagnostic.csv').open('w') as stream:
        writer = csv.DictWriter(stream, results[0])
        writer.writeheader()
        writer.writerows(results)
    for key in subsets:
        for arm in choices:
            rows = [r for r in results if r['group']==key and r['arm']==arm]
            print(key, arm, rows[0]['n'], *[round(sum(v[k] for v in rows)/len(rows),7)
                                          for k in ['normalized','paired','state']])


if __name__ == '__main__':
    main()
