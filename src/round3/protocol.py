# Copyright (c) 2026-2027 zh
"""第三轮外部试验设计。日程和工况只交给物理采样及离线评分。"""
import numpy as np
from src.round2.protocol import CASES as SEEN
from src.round2.protocol import design as schedule

SEQ = ["unload", "restore", "ramp", "sequence"]
OOD = ["front", "right", "calf", "slick", "mixed", "rear_restore"]
CASES = SEEN + SEQ + OOD
BLIND = 3721963
LONG = 3721964
GRAD = 3721965
SEEDS = [301, 302, 303]
START = 50
T = 260


def expand(spec):
    extra = np.broadcast_to(np.array([0, -1], np.float32), (*spec.shape[:-1], 2))
    return np.concatenate((spec, extra), -1)


def design(n, seed, steps=320, varying=False):
    """工况连续分块，事件为绝对步，-1 表示没有该事件，静态扰动从初始化起生效。"""
    k = len(SEEN)
    b = len(CASES) * n
    cmd, ids, spec, event = schedule(n, seed, steps)
    rng = np.random.default_rng(seed + 19000)
    more = b - n*k
    extra = rng.uniform([.25, -.20, -.30], [.8, .20, .30], (more, 3))
    c = np.concatenate((cmd, extra), 0).astype(np.float32)
    commands = np.broadcast_to(c, (steps, b, 3)).copy()
    ids = np.r_[ids, rng.integers(0, 2**31 - 1, more, dtype=np.int32)]
    assert len(np.unique(ids)) == b
    base = np.array([0, 0, 0, 1, 1, 0, -1], np.float32)
    p = np.broadcast_to(base, (steps, b, 7)).copy()
    p[:, :n*k] = expand(spec)
    events = np.full((b, 3), -1, np.int32)
    events[7*n:n*k, 0] = event[7*n:n*k]
    events[11*n:n*k, 1] = event[11*n:n*k] + 50
    for i in range(n*k, b):
        name = CASES[i//n]
        t = rng.integers(86, 120)
        u = t + rng.integers(48, 75)
        v = u + rng.integers(45, 60)
        events[i, 0] = t
        row = p[:, i]
        if name in ("unload", "restore", "sequence", "rear_restore"):
            events[i, 1] = u
        if name == "unload":
            row[t:u, 0] = 7
        elif name == "restore":
            row[t:u, 3] = .25
        elif name == "ramp":
            duration = rng.integers(15, 36)
            row[t:, 0] = 6*np.minimum(np.arange(1, steps-t+1)/duration, 1.)
            row[t:, 2] = -.08
        elif name == "sequence":
            events[i, 2] = v
            row[t:, 0] = 4
            row[u:v, 3] = .28
            row[v:, 4] = .30
        elif name == "front":
            row[t:, :3] = [5, .115, -.045]
        elif name == "right":
            row[t:, [3, 5]] = [.25, 1]
        elif name == "calf":
            row[t:, [3, 5, 6]] = [.22, 2, 2]
        elif name == "slick":
            row[t:, 4] = rng.uniform(.19, .22)
        elif name == "mixed":
            row[t:] = [3, 0, -.055, .32, .40, 1, -1]
        elif name == "rear_restore":
            row[t:u, [3, 5]] = [.28, 3]
    if varying:
        # 约每 3 秒随机改变一次目标，经 0.6 秒线性过渡，只向策略发送当拍指令。
        for t in range(150, steps - 30, 150):
            new = rng.uniform([.25, -.20, -.30], [.8, .20, .30], (b, 3))
            weight = np.minimum(np.arange(1, steps-t+1)/30, 1.)[:, None, None]
            commands[t:] = commands[t-1] + weight*(new - commands[t-1])
    return commands, ids, p, events
