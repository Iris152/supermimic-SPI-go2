# Copyright (c) 2026-2027 zh
"""验证迁移和数据分割。短测与完整训练显式分开。
用法：PYTHONPATH=. .venv/bin/python -m unittest discover -s tests/round4 -p test_training.py
冒烟：.venv/bin/python scripts/train_round4.py --output logs/round4/smoke --steps 80 --smoke
实训：.venv/bin/python scripts/train_round4.py --seconds 665
验收：三种子匹配训练，净优化超过 600 秒，所有轨迹有限，冻结继承逐张量一致。
"""
import json
import unittest
import torch
from scripts.train_round4 import ROOT, R1, ARMS, SEEDS, TRAIN, VAL, Fit, evaluate, prepare


class Check(unittest.TestCase):
    def test_initialization(self):
        source = torch.load(R1,map_location='cpu',weights_only=False)['world_model']
        stats = torch.zeros(91),torch.ones(91)
        train,ids = prepare(TRAIN[:1])
        _,test = prepare(VAL)
        self.assertFalse(torch.isin(ids,test).any())
        for arm in ('tune','scratch','frozen','blind_d'):
            run = Fit(401,arm,1,source,stats,ROOT/'test')
            m = run.m
            batch = tuple(x[:64] for x in train)
            mask = torch.ones(64,5,device='cuda')
            self.assertEqual(torch.equal(m.net[2].weight.cpu(),source['net.2.weight']),arm!='scratch')
            loss = evaluate(m,batch,mask)[0]
            self.assertTrue(torch.isfinite(loss).all())
            loss[0].backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in m.parameters() if p.requires_grad))

    def test_training_result(self):
        path = ROOT/'world'
        if not (path/'summary.json').exists():
            self.skipTest('Run after explicit training')
        summary = json.loads((path/'summary.json').read_text())
        self.assertGreaterEqual(summary['seconds'],600)
        source = torch.load(R1,map_location='cpu',weights_only=False)['world_model']
        for s in SEEDS:
            for arm in ARMS:
                ck = torch.load(path/str(s)/(arm+'.pt'),weights_only=True,map_location='cpu')
                self.assertEqual(ck['arm'],arm)
                self.assertEqual(ck['seed'],s)
                self.assertTrue(all(v.isfinite().all() for v in ck['weights'].values()))
                for k,v in source.items():
                    if k.startswith('net.'):
                        self.assertEqual(torch.equal(v,ck['weights'][k]),arm=='frozen')
