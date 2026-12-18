# Copyright (c) 2026-2027 zh
"""第四轮仿真协议。控制器不导入扰动表或未来指令。"""
import numpy as np

START = 50
STEPS = 340
SEEDS = [401, 402, 403]
BLIND, LONG, GRAD = 492611, 492612, 492613
DEV = 49018
TRAIN = [48100 + i for i in range(8)]
VAL = [48200, 48201]
BASE = np.array([0.]*3 + [1.]*16 + [0.]*6, np.float32)
GROUPS = {
    'clean': ['normal'],
    'id': ['static', 'mass', 'offset', 'grip', 'slick', 'leg_fl', 'leg_fr',
           'push_x', 'push_y', 'yaw'],
    'combo': ['cargo_push', 'ice_push', 'shift_grip', 'load_leg'],
    'ood': ['heavy', 'forward', 'high_mu', 'patch', 'leg_rl', 'leg_rr', 'one', 'multi',
            'diagonal', 'sustain', 'roll', 'pulse', 'unload', 'ramp', 'reverse', 'series'],
    'stress': ['old_fr25', 'old_rl22', 'old_mix', 'old_rr28']
}
CASES = sum(GROUPS.values(), [])
GROUP = {c: k for k, names in GROUPS.items() for c in names}
DEVELOP = ['normal', 'mass', 'offset', 'grip', 'slick', 'leg_fl', 'leg_fr', 'push_x', 'push_y', 'yaw']
# 训练与开发只含单因素。先留出组合、未见位置、持续时间及高摩擦尾部。
def schedule(n, seed, steps=STEPS, varying=False, cases=CASES):
    rng = np.random.default_rng(seed)
    count = len(cases)*n
    c = rng.uniform([.25, -.20, -.30], [.80, .20, .30], (count, 3))
    cmd = np.broadcast_to(c, (steps, count, 3)).astype(np.float32)
    ids = rng.choice(2**30, count, replace=False).astype(np.int32)
    p = np.broadcast_to(BASE, (steps, count, len(BASE))).copy()
    event = np.full((count, 4), -1, np.int32)
    for i in range(count):
        kind = cases[i//n]
        t = int(rng.integers(100, 129))
        u = t + int(rng.integers(56, 82))
        v = u + int(rng.integers(57, 79))
        sign = rng.choice([-1, 1])
        row = p[:, i]
        w = row[t:]
        if kind == 'normal':
            continue
        if kind == 'static':
            row[:, 0] = 4.
            continue
        event[i, 0] = t
        if kind == 'mass':
            w[:, 0] = 5.
        elif kind == 'offset':
            w[:, [0, 2]] = [4., .065*sign]
        elif kind == 'grip':
            w[:, 15:19] = 1.25
        elif kind == 'slick':
            w[:, 15:19] = .42
        elif kind in ('leg_fl', 'leg_fr', 'leg_rl', 'leg_rr', 'old_fr25', 'old_rr28'):
            leg = {'leg_fl': 0, 'leg_fr': 1, 'leg_rl': 2, 'leg_rr': 3, 'old_fr25': 1, 'old_rr28': 3}[kind]
            cap = .25 if kind == 'old_fr25' else .28 if kind == 'old_rr28' else .55
            w[:, 3+3*leg:6+3*leg] = cap
            if kind == 'old_rr28':
                event[i, 1] = u
                row[u:] = BASE
        elif kind in ('push_x','push_y','yaw','cargo_push','ice_push','diagonal','sustain','roll','pulse'):
            mag, length = {
                'push_x': ([16,0,0,0,0,0], 13), 'push_y': ([0,16,0,0,0,0], 13),
                'yaw': ([0,0,0,0,0,2.5], 10), 'cargo_push': ([0,15,0,0,0,0], 15),
                'ice_push': ([0,14,0,0,0,0], 12), 'diagonal': ([15,15,0,0,0,0], 12),
                'sustain': ([0,10,0,0,0,0], 90), 'roll': ([0,0,0,2.4,0,0], 12),
                'pulse': ([0,70,0,0,0,0], 2)
            }[kind]
            if kind == 'cargo_push':
                row[:, 0] = 4.
            if kind == 'ice_push':
                row[:, 15:19] = .42
            w[:length, 19:] = np.array(mag)*sign
            event[i, 1] = t+length
        elif kind == 'shift_grip':
            w[:, [0, 2]] = [4., .06*sign]
            w[:, 15:19] = 1.2
        elif kind == 'load_leg':
            w[:, 0] = 4.
            w[:, 6:9] = .6
        elif kind == 'heavy':
            w[:, 0] = 7.5
        elif kind == 'forward':
            w[:, :3] = [4., .112, -.045]
        elif kind == 'high_mu':
            w[:, 15:19] = 1.55
        elif kind == 'patch':
            row[t:u, 15:19] = [.32, 1.2, .32, 1.2]
            event[i, 1] = u
        elif kind == 'one':
            w[:, 11] = .55
        elif kind == 'multi':
            w[:, [4, 8, 14]] = [.65, .6, .48]
        elif kind == 'unload':
            row[t:u, 0] = 5.
            event[i, 1] = u
        elif kind == 'ramp':
            w[:, 0] = np.minimum(np.arange(1,len(w)+1)/60., 1.)*5.
            event[i, 1] = t+60
        elif kind == 'reverse':
            row[t:u, 9:12] = 1.-.55*np.minimum(1., np.arange(1, u-t+1)/22.)[:, None]
            event[i, 1] = u
        elif kind == 'series':
            w[:, 0] = 4.
            row[u:v, 15:19] = .36
            row[v:] = BASE
            row[v:v+12, 19] = -16
            event[i, 1:] = [u, v, v+12]
        elif kind == 'old_rl22':
            w[:, 11] = .22
        elif kind == 'old_mix':
            w[:, :3] = [3., 0., -.055]
            w[:, 6:9] = .32
            w[:, 15:19] = .4
        else:
            raise ValueError(kind)
    if varying:
        for t in range(150, steps-30, 150):
            new = rng.uniform([.25, -.2, -.3], [.8, .2, .3], (count, 3))
            weight = np.minimum(np.arange(1, steps-t+1)/30, 1.)[:, None, None]
            cmd[t:] = cmd[t-1]+weight*(new-cmd[t-1])
    return cmd, ids, p, event


def train_schedule(n, seed, steps):
    rng = np.random.default_rng(seed)
    c = rng.uniform([.25,-.2,-.3],[.8,.2,.3],(n,3)).astype(np.float32)
    ids = rng.choice(2**30, n, replace=False).astype(np.int32)
    p = np.broadcast_to(BASE, (steps,n,25)).copy()
    for i in range(n):
        k = i%10
        t = int(rng.integers(54, steps-38))
        row = p[t:,i]
        if k in (1,2,3):
            if k == 1:
                row = p[:, i]
            row[:,0] = rng.uniform(.5,6.)
            if k == 3:
                row[:,1:3] = rng.uniform([-.065,-.08],[.065,.08])
        if k in (4,5):
            row[:,15:19] = rng.uniform(.35,1.3)
        if k in (6,7):
            j = 3+3*(k-6)
            row[:,j:j+3] = rng.uniform(.45,.90)
        if k in (8,9):
            axis = int(rng.choice([19,20,24]))
            magnitude = rng.uniform(1.,3.) if axis == 24 else rng.uniform(6.,18.)
            row[:rng.integers(6,21),axis] = magnitude*rng.choice([-1.,1.])
    return c, ids, p
