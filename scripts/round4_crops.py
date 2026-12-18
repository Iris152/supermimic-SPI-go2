# Copyright (c) 2026-2027 zh
"""从校准集截取第一个母状态的观测和动作分叉曲线，供两张架构图使用。用法：.venv/bin/python scripts/round4_crops.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import torch


def draw():
    data = torch.load('logs/round4/phases/48201.pt',weights_only=True,map_location='cpu')
    for file,rows in [('sensors',data['h'][0,:,54:55].T),('branches',data['y'][0,:3,:,0])]:
        fig,ax = plt.subplots(figsize=(1.4,.66))
        for row,c in zip(rows,['#34689A','#BE5517','#178274']):
            ax.plot(row.numpy(),color=c,lw=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for key in ('top','right'):
            ax.spines[key].set_visible(False)
        ax.margins(y=.14)
        fig.subplots_adjust(.04,.07,.99,.97)
        fig.savefig(Path('docs/figures/round4')/(file+'.png'),dpi=600)
        plt.close(fig)


if __name__=='__main__':
    draw()
