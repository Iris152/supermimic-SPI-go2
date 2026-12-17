# Copyright (c) 2026-2027 zh
"""第三轮协议的可否证检查。运行 .venv/bin/python -m unittest discover -s tests/round3 -p test_protocol.py。"""
import unittest
import numpy as np

from src.round2.protocol import design as previous
from src.round3.protocol import design, CASES, SEEN
from scripts.round3_stats import recovery, bootstrap, events, contrasts


class ProtocolTest(unittest.TestCase):
    def test_old_and_new_ranges(self):
        n = 5
        a, b, p, e = design(n, 3327, 320)
        cmd, ids, spec, t = previous(n, 3327, 320)
        c = n*len(SEEN)
        np.testing.assert_array_equal(a[0, :c], cmd)
        np.testing.assert_array_equal(b[:c], ids)
        np.testing.assert_array_equal(p[:, :c, :5], spec)
        np.testing.assert_array_equal(e[7*n:c, 0], t[7*n:])
        for name in ['restore', 'unload', 'rear_restore']:
            k = n*CASES.index(name)
            assert 0 < e[k, 0] < e[k, 1]
            self.assertFalse(np.array_equal(p[0,k], p[e[k,0],k]))
            np.testing.assert_array_equal(p[0,k], p[-1,k])
        self.assertTrue(np.all(p[-1,n*CASES.index('slick'):n*CASES.index('mixed'),4]<.25))
        r = np.zeros(a.shape[:2])
        changes, curves = events(r, e, n, dict(window=4,threshold=.035,horizon=45), [], a)
        self.assertEqual(len(changes),21)
        self.assertTrue(all(v.shape==(3,65) for v in curves.values()))

    def test_recovery(self):
        x = np.zeros((4,45))
        x[1,1:5] = .07
        x[2] = .1
        x[3, :4] = .07
        x[3, 7] = .06
        success, actual, restricted = recovery(x, .035, 4)
        np.testing.assert_array_equal(success, [True, True, False, True])
        np.testing.assert_allclose(actual, [0., .12, np.nan, .18])
        np.testing.assert_allclose(restricted, [0., .12, .9, .18])

    def test_seed_case_axes(self):
        tr = {'baseline':np.ones((1,22,8,11)),'full':.83*np.ones((3,22,8,11))}
        stats, _, _ = contrasts(tr, {'full':{}}, 8, 64)
        self.assertEqual({r['group'] for r in stats}, set(CASES) | {'id','temporal','ood','all_disturbed','all'})
        for r in stats:
            np.testing.assert_allclose([r['lo'], r['hi'], r['change']], 17.)

    def test_paired(self):
        rng = np.random.default_rng(355)
        a = rng.uniform(.01,.03,(3,5,8))
        w = rng.multinomial(8,np.full(8,1/8),size=(400,5))
        pair = bootstrap(.83*a, a, w)
        np.testing.assert_allclose([pair[k] for k in ['lo','hi','change']],17.)
