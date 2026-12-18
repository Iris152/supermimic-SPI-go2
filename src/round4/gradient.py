# Copyright (c) 2026-2027 zh
"""同母物理分叉。所有提议与预测先于分叉生成，独立物理结果只写文件。"""
from pathlib import Path

import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation, executed, frame, push
from src.round2.evaluation import arr
from src.round4.protocol import START, GRAD
from src.round4.physics import Pool

OUT = Path('logs/round4/gradient')
DEV_CASES = ['normal', 'mass', 'offset', 'grip', 'push_y', 'push_x', 'yaw', 'leg_fl']
METHODS = ['full', 'fixed', 'prior', 'bias', 'response', 'scratch', 'frozen', 'blind_d',
           'no_gate', 'r3_fixed', 'r3_full']
TICKS = [80, 102, 109, 113, 121, 125, 141, 152, 203, 274]
OFFSETS = [-10, -5, 0, 5, 10, 15]
STEP = [.01, .02, .05]
K = 2 + 24*len(STEP)
BLOCK = 12
MAG = .05
GRAD_LOCK = dict(seed=GRAD, n=24, methods=METHODS, feedback="feedback", ticks=TICKS, offsets=OFFSETS,
                 horizon=6, h=STEP, equal=MAG, stable=.25, force_N=1., boot=4000, boot_seed=409316,
                 branches=K+3*len(METHODS)+2)


def aligned(schedule, cases):
    """每工况按母轨迹编号取模拆成六批，交错十个分叉时刻，均衡三十个相位。"""
    cmd, ids, params, events = schedule
    assert len(ids) % (len(cases)*len(OFFSETS)) == 0
    for i, dt in enumerate(OFFSETS):
        group = slice(i, len(ids), len(OFFSETS))
        sub = cmd[:, group].copy(), ids[group], params[:, group].copy(), events[group]
        yield i, sub, [t+dt for t in TICKS]


def velocity_tangent(actor, history):
    """对五帧速度指令施加同一个微调。三个方向列向量的正交基仅用于离线公平比较。"""
    eye = torch.eye(3, device=history.device)
    def fn(shift):
        signal = torch.nn.functional.pad(shift, (42, history.size(-1)-45))
        return actor(history+signal[None, None, :])
    jac = torch.stack([torch.func.jvp(fn, (torch.zeros_like(v),), (v,))[1] for v in eye], dim=-1)
    basis, r = torch.linalg.qr(jac)
    # 不让数值零空间里的额外正交维改变下降方向。
    assert (r.diagonal(dim1=-2, dim2=-1).abs() > 1.e-5).all()
    return jac, basis


def equal(vector):
    return MAG*vector/vector.abs().amax(-1, keepdim=True).clamp_min(1.e-9)


def interventions(chosen, grad, basis, pi):
    """共同参照、逐模型实选、同幅梯度和策略切空间方向，最后为简单反馈及其归一化方向。"""
    eye = torch.eye(12, device=chosen.device)
    axes = torch.cat([sign*h*eye for h in STEP for sign in (1, -1)])
    shared = torch.cat((chosen.new_zeros((2, 12)), axes)).expand(len(chosen), -1, -1)
    projected = (grad @ basis) @ basis.transpose(1, 2)
    return torch.cat((shared, chosen, equal(-grad), equal(-projected), pi[:, None], equal(pi[:, None])), 1)


@torch.no_grad()
def response(selector, u, cmd, last):
    """独立复算梯度。并行输入十二个基向量以获得六拍完整输出雅可比矩阵。"""
    x = torch.zeros_like(u[:, :1], requires_grad=True)
    with torch.enable_grad():
        cost = selector.model.cost(selector.predict(x), cmd, x, last)
        gradient = torch.autograd.grad(cost.sum(), x)[0][:, 0]
    eye = torch.eye(12, device=u.device).expand(len(u), 12, 12)
    _, tangent = torch.func.jvp(selector.predict, (torch.zeros_like(eye),), (eye,))
    y = torch.cat([selector.predict(piece) for piece in u.split(16, dim=1)], dim=1)
    return y, tangent.permute(0, 2, 3, 1), gradient


@torch.no_grad()
def branch(pool, policy, commands, params, u, t):
    """保存随机流与传感记忆。仅首拍变动，余下五拍分支各自重算冻结策略，不再优化。"""
    b, k = u.shape[:2]
    primary = np.arange(b)
    saved = primary + max(k*min(b, BLOCK), b)
    pool.fork(primary, saved)
    outputs, motors = [], []
    for lo in range(0, b, BLOCK):
        hi = min(lo+BLOCK, b)
        rows = np.arange(lo, hi).repeat(k)
        pool.fork(saved[rows], np.arange(len(rows)))
        history = policy.history[rows]
        x = policy.current[rows]
        a = (policy.base[lo:hi, None]+u[lo:hi]).flatten(0, 1)
        window = []
        for i in range(t, t+6):
            prev = executed(x, a)
            obs, y, physical = pool.advance(params[i, rows], arr(a), teacher=True)
            # 末子步接触与首拍执行侧理想力矩只在评分端诊断局部非光滑性。
            force = np.linalg.norm(physical[:, 61:73].reshape(-1, 4, 3), axis=-1)
            window.append(np.column_stack((y[:, :17], y[:, 20], force)))
            if i == t:
                raw = pool.actuation(len(rows)).reshape(hi-lo, k, 4, 48)
                # 仅保留零分支和正负 0.05，便于检验双侧响应不对称。
                motors.append(raw[:, [0, *range(K-24, K)], :, 12:36])
            if i < t+5:
                x = torch.as_tensor(obs, device=a.device)
                history = push(history, frame(x, commands[i+1, rows], prev, i+1), i+1, 5)
                a = policy.actor(history)
        outputs.append(np.stack(window, axis=1).reshape(hi-lo, k, 6, -1))
    pool.fork(saved, primary)
    return np.concatenate(outputs), np.concatenate(motors)


@torch.no_grad()
def snapshot(pool, methods, results, commands, params, t):
    policy = next(iter(methods.values()))[0]
    jac, basis = velocity_tangent(policy.actor, policy.history)
    du = torch.stack([results[name][0] for name in methods], dim=1)
    grad = torch.stack([results[name][1]['grad'] for name in methods], dim=1)
    pi = results['feedback'][0]
    u = interventions(du, grad, basis, pi)
    assert torch.isfinite(u).all() and u.abs().max() <= .08401
    items = []
    for i, (name, (_, selector)) in enumerate(methods.items()):
        cols = [*range(K), K+i, K+len(methods)+i, K+2*len(methods)+i, -2, -1]
        inputs = u[:, cols]
        y, jacobian, gradient = response(selector, inputs, commands[t], policy.delta)
        check = selector.model.cost(y[:, [0, K]], commands[t], inputs[:, [0, K]], policy.delta)
        stats = results[name][1]
        np.testing.assert_allclose(arr(gradient), arr(stats['grad']), rtol=2.e-4, atol=5.e-5)
        np.testing.assert_allclose(arr(check[:, 0]-check[:, 1]), arr(stats['gain']), rtol=2.e-4, atol=5.e-5)
        items.append(dict(pred=arr(y), derivative=arr(jacobian), grad=arr(gradient)))
    data = {key: np.stack([row[key] for row in items], axis=1) for key in items[0]}
    data.update(u=arr(u), last=arr(policy.delta), command=arr(commands[t]), actor_jac=arr(jac),
                reason=np.stack([arr(results[name][1]['reason']) for name in methods], axis=1))
    if list(methods)==METHODS:
        # 传感历史重放只依赖部署侧输入，便于独立评估不同样本预算的模型。
        ref = methods['full'][1]
        data.update(history=arr(policy.h),vertical=arr(ref.evidence.vertical),ready=arr(ref.fresh))
        for key in ('z','count','innovation','uncertainty','risk','gap','best_action'):
            data[key] = arr(results['full'][1][key])
    # 从此行开始才进行有特权的物理分叉，不接触选择器和在线辨识记忆。
    data['truth'], data['motor'] = branch(pool, policy, commands, params, u, t)
    np.testing.assert_array_equal(data['truth'][:, 0], data['truth'][:, 1])
    return data


def run(schedule, cases, methods, feedback, ticks, directory, device, threads):
    """所有方法共用第一个控制器实际执行的历史。简单反馈也以相同历史计算提议。"""
    cmd, ids, params, events = schedule
    arms = dict(methods, feedback=feedback)
    primary = next(iter(methods))
    b = len(ids)
    assert len(set(ids)) == b
    assert all(p.augment and p.compensate for p, _ in arms.values())
    assert np.equal(cmd, cmd[:1]).all() and max(ticks)+6 <= len(cmd)
    directory.mkdir(parents=True)
    branches = K+3*len(methods)+2
    pool = Pool(b+max(b, min(b, BLOCK)*branches), threads=threads, comp=.1)
    obs, _, _ = pool.advance(params[0], seeds=ids)
    commands = torch.as_tensor(cmd, device=device)
    trajectory, packages, freshness = [], [], []
    for t in range(max(ticks)+1):
        inp = Go2DeploymentObservation(torch.as_tensor(obs, device=device), commands[t])
        for policy, _ in arms.values():
            policy.propose(inp)
        base = arms[primary][0].base
        delta = torch.zeros_like(base)
        if t >= START:
            packet = pool.telemetry(b)
            fresh = pool.fresh(b)
            packages.append(packet)
            freshness.append(fresh)
            sample = torch.as_tensor(packet, device=device)
            valid = torch.as_tensor(fresh, device=device)
            for name, (_, selector) in methods.items():
                if name.startswith('r3_'):
                    selector.observe(sample)
                else:
                    selector.observe(sample, valid)
            results = {name: controller.step(p.h) for name, (p, controller) in arms.items()}
            delta = results[primary][0]
            if t in ticks:
                for p, _ in arms.values():
                    assert torch.equal(p.h, arms[primary][0].h)
                snap = snapshot(pool, methods, results, commands, params, t)
                np.savez(directory/f'step_{t}.npz', **snap)
                print('snapshot', t, b, branches, flush=True)
        for policy, _ in arms.values():
            policy.commit(delta)
        previous = obs
        obs, out, _ = pool.advance(params[t], arr(base+delta))
        trajectory.append(np.column_stack((previous, arr(base), arr(delta), out)))
    pool.close()
    np.savez(directory/'mother.npz', names=list(methods), cases=cases, cmd=cmd, ticks=ticks,
             ids=ids, events=events, params=params, steps=STEP, trajectory=np.stack(trajectory),
             packets=np.stack(packages), fresh=np.stack(freshness))
