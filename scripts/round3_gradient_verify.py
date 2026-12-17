# Copyright (c) 2026-2027 zh
"""内容：独立重放母轨迹，复算所选动作物理收益。用法：.venv/bin/python scripts/round3_gradient_verify.py"""
import csv
import numpy as np
from src.round2.evaluation import physical_cost
from src.round3.gradient import OUT, K0
from src.round3.physics import Pool
from src.round3.protocol import START, SEEDS


def replay(tr, params, ids, packets):
    """不运行任何分叉，使用日志动作逐拍核对真实状态和传感记录。"""
    pool = Pool(len(ids), threads=8)
    x, _, _ = pool.advance(params[0], seeds=ids)
    for t, row in enumerate(tr):
        np.testing.assert_array_equal(x, row[:, :62])
        if t>=START:
            np.testing.assert_array_equal(pool.telemetry(len(ids)), packets[t-START])
        x, y, _ = pool.advance(params[t], row[:, 62:74]+row[:, 74:86])
        np.testing.assert_array_equal(y, row[:, 86:])
    pool.close()


def verify(seed, records):
    with np.load(OUT/f'physical_{seed}.npz') as f, np.load(OUT/f'sample_{seed}.npz') as m:
        for key in f.files:
            if key not in ('names', 'recurrent'):
                assert np.isfinite(f[key]).all(), key
        tr, u, y = f['trajectory'], f['u'], f['true']
        t, ids, p = f['ticks'], f['ids'], f['params']
        assert len(ids)==len(np.unique(ids))==528
        replay(tr, p, ids, f['packets'])
        np.testing.assert_array_equal(tr[t, :, 74:86], u[:, :, K0])
        np.testing.assert_array_equal(tr[t-1, :, 74:86], f['last'])
        np.testing.assert_array_equal(y[:, :, 0], y[:, :, 1])
        assert f['names'][0]=='r3_full' and y.shape[2]==56 and f['equal_true'].shape[2]==2
        assert ((np.abs(f['sequence'])>0)&(np.abs(f['sequence'])<=.06)).all()
        assert abs(u).max()<=.10001
        c = f['cmd'][t].reshape(-1, 3).astype(float)
        last = f['last'].reshape(-1, 12).astype(float)
        def gain(j):
            yy = y[:, :, j, :, :17].reshape(-1, 6, 17).astype(float)
            du = u[:, :, j].reshape(-1, 12).astype(float)
            val = physical_cost(yy, c, du, last)
            speed = np.sqrt(np.mean((yy[:, :, :2]-c[:, None, :2])**2, axis=(1, 2)))
            return val, speed
        val0, speed0 = gain(0)
        for i, name in enumerate(f['names']):
            val, speed = gain(K0+i)
            np.testing.assert_allclose(val0-val, m['chosen'][:, :, i].ravel(), atol=1.e-11)
            np.testing.assert_allclose(speed0-speed, m['linear'][:, :, i].ravel(), atol=1.e-11)
            row = records[(str(seed), name)]
            np.testing.assert_allclose([float(row['chosen']), float(row['linear'])],
                                       [(val0-val).mean(), (speed0-speed).mean()], atol=1.e-11)
        print('verified', seed, 'trajectories', len(ids), 'steps', len(tr), 'snapshots', len(ids)*len(t))
        return tr[:START], f['sequence'], f['ids'], p


if __name__ == '__main__':
    with (OUT/'summary.csv').open() as stream:
        records = {(r['seed'],r['model']):r for r in csv.DictReader(stream) if r['group']=='all'}
    prefix = verify(SEEDS[0], records)
    for seed in SEEDS[1:]:
        for expected, actual in zip(prefix, verify(seed, records), strict=True):
            np.testing.assert_array_equal(expected, actual)
    print('shared inputs and warm-up verified')
