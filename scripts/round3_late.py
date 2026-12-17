# Copyright (c) 2026-2027 zh
"""冻结后追查恢复定义与单关节故障。用法：PYTHONPATH=. .venv/bin/python scripts/round3_late.py"""
import numpy as np
from src.round3.evaluation import R3
from src.round3.protocol import SEEDS, CASES, START
from scripts.round3_stats import csvout, rms


def sample(method,seed):
    with np.load(R3/'closed'/f'{method}-{seed}.npz') as data:
        y = data['out']
        error = rms(y[:,:,:2]-data['cmd'][:,:,:2],-1)
        e = data['event']-START
        d = data['obs'][:,:,30:42]
        u = np.abs(data['du']).max(2)
        records = {}
        for case in ('cut','right','calf','mixed','slick','double','restore','rear_restore','unload'):
            ix = CASES.index(case)*64+np.arange(64)
            final = e[ix].max(1)
            steps = final[:,None]+np.arange(100)
            assert steps.max()<len(y)
            r = error[steps,ix[:,None]]
            dmag = np.abs(d[steps,ix[:,None]]).max(2)
            # 三次连续突变的最后一段不保证有完整两秒，前文的 0.90 秒主终点保留所有工况。
            # 原终点之外，以突变后第 2 秒的时间占比和 0.5 s 连续误差窗口评价能否维持。
            final_window = r[:,50:]
            in_band = rms(np.lib.stride_tricks.sliding_window_view(r,25,axis=1),2) <= .035
            stable = in_band[:,-1]
            records[case] = dict(early=rms(r[:,:10],1),second=rms(final_window,1),
                                 late=rms(r[:,-25:],1), fraction=(final_window<=.035).mean(1),
                                 maintained=stable, dpeak=dmag.max(1), umax=u[steps,ix[:,None]].mean(1))
        return records


if __name__=='__main__':
    output = []
    for m in ('baseline','feedback','r2_full','fixed','bias','full','01_blind_d','11_full'):
        values = [sample(m,s) for s in (SEEDS[:1] if m in ('baseline','feedback') else SEEDS)]
        for case in values[0]:
            data = {k:np.mean([d[case][k] for d in values]) for k in values[0][case]}
            output.append(dict(method=m,case=case,**data))
    csvout(R3/'late.csv',output)
