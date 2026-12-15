# Copyright (c) 2026-2027 zh
"""运行 python scripts/evaluate_round2.py develop 或 blind。"""
import argparse
from pathlib import Path
import torch
from src.round2.evaluation import develop,blind

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['develop','blind'])
    p.add_argument('--root',type=Path,default=Path('logs/round2/v1'))
    p.add_argument('--run',default='dev')
    p.add_argument('--destination',default='blind')
    p.add_argument('--n',type=int,default=100)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.stage=='develop':
        develop(a.root,a.run)
    else:
        blind(a.root,a.run,a.destination,a.n)
