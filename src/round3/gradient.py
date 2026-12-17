# Copyright (c) 2026-2027 zh
"""评估专用。沿完整模型母历史，对齐局部导数、相同干预候选和实选动作的物理后果。"""
import json
from pathlib import Path
import numpy as np
import torch
from agents.supermimic.response2 import Controller as Second, Response
from src.round2.control import Policy, Go2DeploymentObservation, executed, frame, push
from src.round2.evaluation import arr
from src.round2.protocol import load_actor
from src.round3.protocol import START

ROOT = Path('logs/round2/v1')
OUT = Path('logs/round3/gradient')
STEPS = (.01, .02)
K0 = 2 + 24 * len(STEPS)
CHUNK = 20
SEQUENCE_SEED = 720314
EQUAL = ('r3_full', 'r3_fixed')
N_EXTRA = 2 + len(EQUAL)


# ---------- 可微模型和同母动作 ----------
class Previous(Second):
    """二轮只返回摘要，针对冻结权重复现 step 中的预测缓存，核对实选动作代价和梯度。"""
    def __init__(self, seed, batch, device, mode):
        cfg = json.loads((ROOT/'blind/lock.json').read_text())['locked']
        model = ROOT/'models'/str(seed)/cfg['arm']/'student.pt'
        super().__init__(model, batch, device, 'fixed' if mode == 'fixed' else 'full',
                         cfg['probe'], gain_scale=float(mode != 'bias'), **cfg['kwargs'])

    @torch.no_grad()
    def step(self, history):
        du, stats = super().step(history)
        base, jac, bend = self.model(history)[:3]
        z = stats['z']
        base[..., :3] += self.bias_scale * z[:, None, :3]
        if self.online:
            base[..., :3] += self.fast * self.kernel[None, :, None] * self.state.innovation[:, None]
        self.parts = base, jac * (1 + self.gain_scale * z[:, 3:].repeat_interleave(3, -1))[:, None], bend
        return du, stats

    def predict(self, u):
        return self.model.predict(self.parts, u)


def actions(chosen):
    unit = torch.eye(12, device=chosen.device)
    axes = torch.cat([sign * h * unit for h in STEPS for sign in (1, -1)])
    shared = torch.cat((chosen.new_zeros(2, 12), axes))
    return torch.cat((shared.expand(len(chosen), -1, -1), chosen), dim=1)


def model_data(selector, h, u, objective):
    """各候选相互独立，逐候选传入 12 个基方向，一次前向自动微分得到全部列。"""
    x = torch.zeros_like(u[:, :1], requires_grad=True)
    cost = objective.cost(selector.predict(x), objective.goal(h), x, h[:, -1, 79:91])
    grad = torch.autograd.grad(cost.sum(), x)[0][:, 0]
    eye = torch.eye(12, device=u.device).expand(len(u), 12, 12)
    _, tangent = torch.func.jvp(selector.predict, (torch.zeros_like(eye),), (eye,))
    pred = selector.predict(u)
    return dict(pred=arr(pred), derivative=arr(tangent.permute(0, 2, 3, 1)), grad=arr(grad))


# ---------- 无写回物理分叉 ----------
@torch.no_grad()
def branch(pool, policy, commands, params, sequence, t):
    b, k = sequence.shape[:2]
    mother = np.arange(b)
    backup = mother + max(k * min(b, CHUNK), b)
    pool.fork(mother, backup)
    trials = []
    for lo in range(0, b, CHUNK):
        hi = min(lo + CHUNK, b)
        rows = np.arange(lo, hi).repeat(k)
        pool.fork(backup[rows], np.arange(len(rows)))
        hist = policy.history[rows]
        x = policy.current[rows]
        a = (policy.base[lo:hi, None] + sequence[lo:hi, :, 0]).flatten(0, 1)
        window = []
        for i in range(t, t+6):
            previous = executed(x, a)
            obs, score, phys = pool.advance(params[i, rows], arr(a), teacher=True)
            force = np.linalg.norm(phys[:, 61:73].reshape(-1, 4, 3), axis=2)
            window.append(np.column_stack((score[:, :17], score[:, 20], force)))
            if i < t+5:
                x = torch.as_tensor(obs, device=a.device)
                hist = push(hist, frame(x, commands[i+1, rows], previous, i+1), i+1, 5)
                a = policy.actor(hist) + sequence[lo:hi, :, i+1-t].flatten(0, 1)
        trials.append(np.stack(window, axis=1).reshape(hi-lo, k, 6, -1))
    pool.fork(backup, mother)
    return np.concatenate(trials)


def sample(pool, policy, commands, params, t, models, results, objective, recurrent):
    chosen = torch.stack([du for du, _ in results.values()], 1)
    u = actions(chosen)
    estimates = [model_data(m, policy.h, u, objective) for m in models.values()]
    data = {key: np.stack([row[key] for row in estimates], 1) for key in estimates[0]}
    data['u'] = arr(u)
    data['last'] = arr(policy.delta)
    data['reason'] = np.stack([arr(stats['reason']) for _, stats in results.values()], 1)
    for i, (name, (_, stats)) in enumerate(results.items()):
        np.testing.assert_allclose(data['pred'][:, i, K0+i, 0], arr(stats['pred1']), atol=2e-5)
        pair = torch.as_tensor(data['pred'][:, i, [0, K0+i]], device=u.device)
        costs = objective.cost(pair, objective.goal(policy.h), u[:, [0, K0+i]], policy.delta)
        np.testing.assert_allclose(arr(costs[:, 0]-costs[:, 1]), arr(stats['gain']), atol=2e-5)
        if name in recurrent:
            np.testing.assert_allclose(data['grad'][:, i], arr(stats['grad']), atol=2e-5)
        else:
            np.testing.assert_allclose(np.linalg.norm(data['grad'][:, i], axis=-1), arr(stats['grad_norm']), atol=2e-5)
    sequence = torch.nn.functional.pad(u.unsqueeze(-2), (0, 0, 0, 5))
    if recurrent:
        # 连续干预只用于额外的递推精度验证，不进首拍导数和收益统计。
        rng = np.random.default_rng(SEQUENCE_SEED + t)
        seq = torch.as_tensor(rng.uniform(-.06, .06, (len(u), 2, 6, 12)), dtype=u.dtype, device=u.device)
        data['sequence'] = arr(seq)
        data['seq_pred'] = np.stack([arr(m.model.rollout(m.parts, seq)) for m in recurrent.values()], 1)
        data['z'] = np.stack([arr(results[name][1]['z']) for name in recurrent], 1)
        # 只在离线物理分叉比较同等动作预算的原始联合梯度，不经过在线候选和门控。
        g = torch.stack([results[name][1]['grad'] for name in EQUAL], 1)
        equal = -.05*g/g.abs().amax(-1, keepdim=True)
        data['equal_u'] = arr(equal)
        data['equal_pred'] = np.stack([arr(recurrent[name].predict(equal[:, i:i+1]))[:, 0]
                                       for i, name in enumerate(EQUAL)], 1)
        impulse = torch.nn.functional.pad(equal.unsqueeze(-2), (0, 0, 0, 5))
        sequence = torch.cat((sequence, impulse, seq), 1)
    branches = branch(pool, policy, commands, params, sequence, t)
    data['true'] = branches[:, :u.shape[1]]
    if recurrent:
        data['equal_true'] = branches[:, -N_EXTRA:-2]
        data['seq_true'] = branches[:, -2:]
    return data


def run(schedule, models, pool, ticks, path, device):
    cmd, ids, params, events = schedule
    recurrent = {name: m for name, m in models.items() if name.startswith('r3_')}
    primary = 'r3_full' if recurrent else 'r2_full'
    commands = torch.as_tensor(cmd, device=device)
    objective = Response().to(device)
    policy = Policy(load_actor(device, ROOT/'actor.pt'))
    obs, _, _ = pool.advance(params[0], seeds=ids)
    snapshots, trajectory, telemetry = [], [], []
    for t in range(max(ticks)+1):
        base = policy.propose(Go2DeploymentObservation(torch.as_tensor(obs, device=device), commands[t]))
        delta = torch.zeros_like(base)
        if t >= START:
            if recurrent:
                packet = pool.telemetry(len(ids))
                telemetry.append(packet)
                sample_packet = torch.as_tensor(packet, device=device)
                for selector in recurrent.values():
                    selector.observe(sample_packet)
            results = {name: selector.step(policy.h) for name, selector in models.items()}
            delta = results[primary][0]
            if t in ticks:
                snapshots.append(sample(pool, policy, commands, params, t, models, results, objective, recurrent))
                print('snapshot', t, flush=True)
        action = policy.commit(delta)
        prev = obs
        obs, out, _ = pool.advance(params[t], arr(action))
        trajectory.append(np.column_stack((prev, arr(base), arr(delta), out)))
    pool.close()
    data = {key: np.stack([r[key] for r in snapshots]) for key in snapshots[0]}
    if recurrent:
        data['packets'] = np.stack(telemetry)
        data['recurrent'] = list(recurrent)
    np.savez(path, **data, ticks=ticks, cmd=cmd, ids=ids, params=params, events=events,
             trajectory=np.stack(trajectory), names=list(models), steps=STEPS)


def size(batch, nmodels):
    return batch + max(batch, min(batch, CHUNK)*(K0+nmodels))
