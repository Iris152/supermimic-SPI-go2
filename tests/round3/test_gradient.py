# Copyright (c) 2026-2027 zh
"""仅 CPU、人工小场景及未训练权重。不会打开正式盲测或训练中的日志。"""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from agents.supermimic.response3 import World, Controller
from scripts.round3_gradient_metrics import metrics, costs, finite, sequence_metrics, groups, equal_metrics
from src.round3.protocol import CASES
from src.round2.control import Policy, Go2DeploymentObservation, frame, executed
from src.round2.evaluation import physical_cost
from src.round2.protocol import load_actor
from src.round3.gradient import OUT, ROOT, Previous, run, size, K0, N_EXTRA
from src.round3.physics import Pool
from src.round3.protocol import START


class GradientTest(unittest.TestCase):
    def test_cost(self):
        rng = np.random.default_rng(505)
        y, c, u, last = [rng.normal(size=shape) for shape in ((3, 6, 17), (3, 3), (3, 12), (3, 12))]
        val, _ = costs(y[:, None, None], c, u[:, None], last)
        np.testing.assert_allclose(val[:, 0, 0], physical_cost(y, c, u, last), rtol=1e-13)
        val3 = World('pace').cost(*[torch.tensor(a) for a in (y[:, None], c, u[:, None], last)])
        np.testing.assert_allclose(val[:, 0], val3.numpy(), rtol=1e-6)

    def test_pairing(self):
        # 同一母轨迹出现多次事件时，以最近一次为准。恰好在第六拍发生的突变另报。
        n = len(CASES)
        ticks = np.array([70, 95, 110, 144, 161, 200])
        events = np.full((n, 3), -1)
        events[7:] = [100, 155, -1]
        mask = groups(dict(events=events, ticks=ticks), dict(stable=np.ones((3, len(ticks), n), bool)))
        assert mask['crossing'][0, 1, -1] and not mask['pre'][1, 1, -1]
        assert mask['early'][2, 2, -1] and mask['early'][2, 4, -1]
        assert mask['late'][1, 3, -1] and mask['second'][1, 5, -1]
        assert mask['ood_post'][2, 5, -1] and not mask['ood_post'][2, 0, -1]
        assert mask['static'][:, :, :7].all()

    def test_same_mother(self):
        """检查分叉无写回、传感器时序、动作施加顺序、自动微分与重复零。"""
        torch.manual_seed(8901)
        n, ticks = 3, [60, 63]
        cmd = np.full((70, n, 3), [.45, .05, .1], np.float32)
        ids = np.arange(100, 100+n, dtype=np.int32)
        p = np.full((70, n, 7), [0, 0, 0, 1, 1, 0, -1], np.float32)
        p[61:, 0, 0] = 5
        p[61:, 1, 3] = .25
        p[61:, 2, 4] = .25
        OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as trial:
            ckpt = Path(trial)/'fixture.pt'
            path = Path(trial)/'test.npz'
            torch.save(dict(variant='pace', weights=World('pace').state_dict()), ckpt)
            models = {'r3_full': Controller(ckpt, n, 'cpu', 'full'), 'r3_fixed': Controller(ckpt, n, 'cpu', 'fixed'),
                      'r2_full': Previous(31, n, 'cpu', 'full')}
            pool = Pool(size(n, len(models)+N_EXTRA), threads=2)
            run((cmd, ids, p, np.full((n, 3), [61, -1, -1])), models, pool, ticks, path, 'cpu')
            with np.load(path) as f:
                data = dict(f)
        equal = equal_metrics(data, data)
        assert equal['equal_linear'].shape == (2, n, 2)
        seq = sequence_metrics(data)
        assert seq['xy_delta'].shape == (2, n, 2)
        points = data['seq_true'][..., :2]-data['true'][:, :, :1, :, :2]
        np.testing.assert_allclose(seq['xy_null'][:, :, 0], (points**2).mean((-1, -2, -3))**.5, rtol=1.e-6)
        values, flags = metrics(data)
        assert flags['duplicate'].all() and np.isfinite(values['grad']).all()
        y = data['pred'][0, :, -1]
        jac = data['derivative'][0, :, -1]
        np.testing.assert_allclose(finite(y, 0, .01), jac, atol=2e-4)
        assert data['sequence'].shape == (2, n, 2, 6, 12)
        assert np.all((abs(data['sequence']) > 0) & (abs(data['sequence']) <= .06))
        tr = data['trajectory']
        pool = Pool(n, threads=2)
        obs, _, _ = pool.advance(p[0], seeds=ids)
        for t, row in enumerate(tr):
            np.testing.assert_array_equal(obs, row[:, :62])
            if t >= START:
                np.testing.assert_array_equal(pool.telemetry(n), data['packets'][t-START])
            obs, score, _ = pool.advance(p[t], row[:, 62:74]+row[:, 74:86])
            np.testing.assert_array_equal(score, row[:, 86:])
        pool.close()
        # 不使用 fork。重放物理前缀，展开全部候选，以与分叉相同的批形状消除矩阵乘舍入差异。
        k = K0 + len(models) + N_EXTRA
        pool = Pool(n*k, threads=2)
        rows = np.arange(n).repeat(k)
        policy = Policy(load_actor('cpu', ROOT/'actor.pt'))
        obs, _, _ = pool.advance(p[0, rows], seeds=ids[rows])
        for t in range(ticks[0]):
            obs, _, _ = pool.advance(p[t, rows], tr[t, rows, 62:74]+tr[t, rows, 74:86])
        np.testing.assert_array_equal(obs, tr[ticks[0], rows, :62])
        t = ticks[0]
        history = [torch.tensor(tr[t-j, rows, :62]) for j in range(4, -1, -1)]
        policy.history = torch.stack([
            frame(x, torch.tensor(cmd[i, rows]), executed(torch.tensor(tr[i-1, rows, :62]),
                  torch.tensor(tr[i-1, rows, 62:74]+tr[i-1, rows, 74:86])), i)
            for i, x in enumerate(history, t-4)], 1)
        policy.t = t
        policy.current, policy.base = history[-1], torch.tensor(tr[t, rows, 62:74])
        policy.h = torch.zeros(n*k, 8, 103)
        offsets = np.zeros((n, k, 6, 12), np.float32)
        offsets[:, :-N_EXTRA, 0] = data['u'][0]
        offsets[:, -N_EXTRA:-2, 0] = data['equal_u'][0]
        np.testing.assert_allclose(abs(data['equal_u']).max(-1), .05, atol=1e-7)
        offsets[:, -2:] = data['sequence'][0]
        truth = np.concatenate([data['true'][0], data['equal_true'][0], data['seq_true'][0]], 1)
        for step in range(6):
            if step > 0:
                policy.propose(Go2DeploymentObservation(torch.tensor(obs), torch.tensor(cmd[t+step, rows])))
            action = policy.commit(torch.tensor(offsets[:, :, step].reshape(n*k, 12)))
            obs, score, _ = pool.advance(p[t+step, rows], action.numpy())
            np.testing.assert_array_equal(score[:, :17].reshape(n, k, 17), truth[:, :, step, :17])
        pool.close()


if __name__ == '__main__':
    unittest.main()
