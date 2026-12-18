# Copyright (c) 2026-2027 zh
"""内容：首轮检查点的离线状态桥、六拍可微递推与第三轮原生物理分叉诊断。"""

import ctypes as ct
from pathlib import Path
import subprocess

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from agents.supermimic.interfaces import TaskState, append_history
from agents.supermimic.response2 import Response
from agents.supermimic.response3 import Controller
from src.round2.control import Go2DeploymentObservation
from src.round2.physics import make_model
from src.round2.protocol import load_actor
from src.round2.teacher import Teacher
from src.round3.actor import ActorPolicy
from src.round3.gradient import branch, CHUNK
from src.round3.physics import Pool
from src.tasks.locomotion.go2_supermimic.mdp.reference_rotations import mv3
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import GRAVITY, JOINT_TORQUE, yaw_rotate_inverse
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import (
    PREVIOUS_ACTION, PREVIOUS_PREVIOUS_ACTION, PACE_DISTURBANCE, ELAPSED_TIME,
    COMMAND_OVERRIDE, COMMAND_TIMER, CONTACT, CONTEXT_DIM, CONTEXT_FRICTION,
)

OUT = Path('logs/round4/legacy')
ACTOR = Path('logs/round2/v1/actor.pt')
CASES = ('normal', 'load2', 'load5', 'side5', 'low', 'high', 'FR55', 'RR25', 'RLcalf22')
NOMINAL = [0., 0., 0., 1., 1., 0., -1.]
CONFIG = [NOMINAL, [2., 0., 0., 1., 1., 0., -1.], [5., 0., 0., 1., 1., 0., -1.],
          [5., 0., .09, 1., 1., 0., -1.], [0., 0., 0., 1., .35, 0., -1.],
          [0., 0., 0., 1., 1.35, 0., -1.], [0., 0., 0., .55, 1., 1., -1.],
          [0., 0., 0., .25, 1., 3., -1.], [0., 0., 0., .22, 1., 2., 2.]]
EVENT = 80
# 真值分支保留原始二轮适配桥，随后逐项隔离足力方向、积分前后量、物理上下文与时延。
LEGACY = ('bridge', 'sign', 'truth', 'nominal', 'est_known', 'est_lag', 'est', 'truth_now', 'est_now')
ARMS = LEGACY+('r3_fixed', 'r3_full')
EPS = (.01, .02)
RADIUS = .05
N_COMMON = 2+24*len(EPS)


def compile_pool():
    mj = Path(mujoco.__file__).parent
    so, = mj.glob('libmujoco.so.*')
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC', '-O3', '-fopenmp', '-Wall',
                    '-I'+str(mj/'include'), 'src/round4/legacy_refresh.cpp', str(so),
                    '-Wl,-rpath,'+str(mj), '-o', str(OUT/'legacy.so')], check=True)


class LegacyPool(Pool):
    """同一翻译单元构建、释放物理池；不改变已有构建和控制器接口。"""

    def __init__(self, size, threads):
        self.model = make_model()
        self.lib = ct.CDLL(str(OUT/'legacy.so'))
        p, i = ct.c_void_p, ct.c_int
        self.lib.make_pool.argtypes = [p, i, i, ct.c_double, ct.c_double]
        self.lib.make_pool.restype = p
        self.lib.advance.argtypes = [p, i, p, p, p, ct.c_float, p, p, p]
        self.lib.branch_rows.argtypes = [p, i, p, p]
        self.lib.free_pool.argtypes = [p]
        self.lib.read_telemetry.argtypes = [p, i, p]
        self.lib.refreshed.argtypes = [p, i, p]
        self.lib.lag_probe.argtypes = [p, i, p, p, p]
        self.lib.lag_probe.restype = None
        for f in (self.lib.advance, self.lib.branch_rows, self.lib.free_pool, self.lib.read_telemetry, self.lib.refreshed):
            f.restype = None
        self.size = size
        self.handle = self.lib.make_pool(self.model._address, size, threads, .1, 1.)

    def lag_probe(self, base, u):
        a, axes = np.ascontiguousarray(base, np.float32), np.ascontiguousarray(u, np.float32)
        assert axes.shape == (24, 12)
        y = np.empty((len(a), 5, 24, 3), np.float32)
        self.lib.lag_probe(self.handle, len(a), a.ctypes.data, axes.ctypes.data, y.ctypes.data)
        return y

    def refreshed(self, n):
        x = np.empty((n, 80), np.float32)
        self.lib.refreshed(self.handle, n, x.ctypes.data)
        return x


def design(n, seed, steps):
    # 每条指令与测量随机流跨工况配对，80 拍后切换。只供开发诊断。
    rng = np.random.default_rng(seed)
    cmd = rng.uniform([.25, -.2, -.3], [.8, .2, .3], (n, 3)).astype(np.float32)
    noise = rng.integers(0, 2**31-1, n, dtype=np.int32)
    assert len(np.unique(noise)) == n
    schedule = np.broadcast_to(np.array(NOMINAL, np.float32), (steps, len(CASES)*n, 7)).copy()
    schedule[EVENT:] = np.repeat(np.array(CONFIG, np.float32), n, 0)
    return np.tile(cmd, (steps, len(CASES), 1)), np.tile(noise, len(CASES)), schedule


def level_rotation(gravity):
    # 以零航向为局部规范，机体竖直轴由 IMU 给出。
    z = -F.normalize(gravity, dim=-1)
    y = F.normalize(torch.stack((torch.zeros_like(z[:, 0]), z[:, 2], -z[:, 1]), -1), dim=-1)
    return torch.stack((torch.cross(y, z, dim=-1), y, z), dim=1)


def estimated_state(task, h, vertical, step, advance):
    """传感器近似的诊断接口。全部派生量仅由观测、已发指令、控制时钟和名义几何得到。"""
    f = h[:, -1]
    rotation = level_rotation(f[:, 3:6])
    p = torch.zeros_like(f[:, :3])
    w = mv3(rotation, f[:, :3])
    dq = f[:, 18:30]
    q = f[:, 6:18]+advance*.005*dq
    v = mv3(rotation, F.pad(f[:, 54:56], (0, 1)))
    limbs, feet = task.kinematics(p, rotation, v, w, q, dq)
    support = (vertical-8.).clamp_min(0.)
    weight = support/support.sum(-1, keepdim=True).clamp_min(1.)
    reliability = weight.sum(-1)
    p[:, 2] = ((.022-limbs[:, -4:, 2])*weight).sum(-1)+.29*(1.-reliability)
    v[:, 2] -= (feet[:, :, 2]*weight).sum(-1)
    # 未传入切向力、碰撞历史、角动量；用零表示未知。加速度由两次已到达的关节速度差得到。
    contact = (vertical > 8.).float()
    dqd = (dq-h[:, -2, 18:30])/task.dt
    reaction = F.pad(-vertical[:, :, None], (2, 0)).flatten(1)
    aux = torch.cat((dqd, contact, reaction, f[:, 42:54], f.new_zeros(len(f), 4)), 1)
    physical = task.physical_state((p, rotation, v, w, q, dq), aux)
    memory = f.new_zeros(len(f), task.memory_dim)
    memory[:, PREVIOUS_ACTION] = f[:, 67:79]
    memory[:, PREVIOUS_PREVIOUS_ACTION] = h[:, -2, 67:79]
    memory[:, PACE_DISTURBANCE] = f[:, 30:42]
    memory[:, ELAPSED_TIME] = step*task.dt
    memory[:, COMMAND_TIMER] = memory[:, COMMAND_OVERRIDE] = 1.
    memory[:, CONTACT] = contact
    context = f.new_zeros(len(f), CONTEXT_DIM)
    context[:, CONTEXT_FRICTION] = 1.
    return TaskState(physical, memory, f[:, 62:65], context)


def initial(teacher, raw, aligned, spec, hist, h, vertical, step):
    # 仅此离线对照读取真实动力学。原回放桥的历史仍用同一套传感器观测。
    def actual(phys, sign):
        physical = phys.clone()
        physical[:, 61:73] *= sign
        return teacher._state(physical, hist, spec, step*teacher.task.dt)

    truth = actual(aligned, -1)
    est = estimated_state(teacher.task, h, vertical, step, 1)
    def conditions(state, source):
        return TaskState(state.physical, state.memory, state.command, source.context)

    return dict(bridge=actual(raw, 1), sign=actual(raw, -1), truth=truth, nominal=conditions(truth, est),
                est_known=conditions(est, truth), est_lag=estimated_state(teacher.task, h, vertical, step, 0),
                est=est, truth_now=truth, est_now=est)


CONTEXT = ('est', 'est_u', 'est_now', 'mass_now', 'force15_now', 'force30_now', 'force60_now',
           'ls_now', 'fusion_now', 'guard_now', 'known_now')


def mapped(teacher, state, z):
    """证据单位分别为 4 kg、0.3 kg·m、0.3 kg·m。按基座和焊接负载的平行轴合成质心。"""
    mass = (4.*z[:, :1]).clamp(0., 8.)
    moment = (.3*z[:, 1:]).clamp(-.12*mass, .12*mass)
    context = state.context.clone()
    xyz = torch.cat((moment, .1*mass), 1)
    context[:, 13:16] = (xyz-mass*teacher.base_com)/(mass+teacher.base_mass)
    context[:, 26] = mass[:, 0]/1.5
    return TaskState(state.physical, state.memory, state.command, context)


class ConditionProbe:
    """开发侧对照。用支撑运动学和冻结首轮模型的正向残差重建三个条件，绝不改变母轨迹动作。"""

    def __init__(self, teacher, b):
        self.teacher = teacher
        d = teacher.device
        self.pressure = torch.zeros((b, 60, 3), device=d)
        self.over = torch.zeros((b, 30, 12), device=d)
        self.info = torch.zeros((b, 30, 3, 3), device=d)
        self.rhs = torch.zeros((b, 30, 3), device=d)
        self.unit = torch.eye(3, device=d)
        self.scale = torch.tensor([.012,.012,.18,.14,.065]+[.5,.7,.95]*4, device=d)
        self.directions = torch.tensor([[0,0,0], [1,0,0], [1,1,0], [1,-1,0], [1,0,1], [1,0,-1]],
                                       device=d, dtype=torch.float32)
        # 固定 MJCF 在默认姿态下的质量与整机质心。整机质心不同于基座本体的惯性中心。
        model = make_model()
        data = mujoco.MjData(model)
        data.qpos[7:] = teacher.task.default_joint_pos.cpu().numpy()
        mujoco.mj_forward(model, data)
        self.mass = model.body_mass.sum()
        self.com = torch.tensor(data.subtree_com[1]-data.qpos[:3], dtype=torch.float32, device=d)
        self.ready = False

    @torch.no_grad()
    def observe(self, h, telemetry, step):
        f = h[:, -1]
        state = estimated_state(self.teacher.task, h, telemetry[:, -1, 24:28], step, 1)
        rotation = level_rotation(f[:, 3:6])
        # 逐子步剔除完全相同的保持包，本层只接收到第三轮旧遥测，没有硬件的序列号。
        live = (telemetry[:, 1:, :24] != telemetry[:, :-1, :24]).any(-1)
        if self.ready:
            first = (telemetry[:, 0, :24] != self.last).any(-1)
        else:
            first = torch.ones(len(f), device=f.device, dtype=torch.bool)
        live = torch.cat((first[:, None], live), 1)
        self.last = telemetry[:, -1, :24]
        ground = (telemetry[:, :, 24:28]*live[..., None]).sum(1)/live.sum(1, keepdim=True).clamp_min(1)/9.81
        demand, measured = telemetry[:, :, :24].split(12, -1)
        clipped = (demand.abs()-measured.abs() > 1.15) & (demand*measured>0.)
        self.over[:, step % 30] = (clipped & live[..., None]).sum(1)
        load = ground.sum(1, keepdim=True)-self.mass
        # 5 ms 锁存、四子步均值和低通群延迟约 22 ms，使用前一策略边界的足部几何。
        q = h[:, -2, 6:18]
        zeros = torch.zeros_like(f[:, :3])
        limbs, _ = self.teacher.task.kinematics(zeros, level_rotation(h[:, -2, 3:6]), zeros,
                                                 zeros, q, torch.zeros_like(q))
        foot = limbs[:, -4:]
        base = (rotation @ self.com)*self.mass
        # 忽略加速度项的准静态力矩平衡。运动干扰用整数个步态周期平均检验。
        moment = (ground[..., None]*foot[:, :, :2]).sum(1)-base[:, :2]-.1*load*rotation[:, :2, 2]
        self.pressure[:, step % 60] = torch.cat((load/4., moment/.3), 1)
        y = torch.cat((f[:, 54:56], f[:, :3], f[:, 18:30]), 1)
        if self.ready:
            residual = ((y-self.expected)/self.scale).clamp(-4., 4.)
            design = self.jacobian/self.scale[None, :, None]
            design = design * (live[:, -1] & self.valid)[:, None, None]
            self.info[:, step % 30] = design.transpose(1, 2) @ design
            self.rhs[:, step % 30] = (design.transpose(1, 2) @ residual[:, :, None]).squeeze(-1)
        # 只在已到达的反馈写入统计后，才产生下一拍预测。母策略一直执行零动作偏置。
        st = mapped(self.teacher, state.map(lambda a: a.repeat(6, 1)), self.directions.repeat_interleave(len(f), 0))
        x = self.teacher.task.model_input(st, f[:, 91:].repeat(6, 1))
        x[:, 134:146] = x[:, 122:134]
        d = self.teacher.selector.world_model.predict_delta(x).view(6, len(f), -1)
        out = torch.cat((d[..., 6:8], .72*d[..., 9:12], .75*d[..., 24:36]), -1)
        self.expected = y+out[0]
        self.jacobian = torch.stack((out[1]-out[0], (out[2]-out[3])*.5, (out[4]-out[5])*.5), -1)
        self.valid = live[:, -1]
        self.ready = True

    def states(self, initial, step):
        idx = (step-torch.arange(60, device=self.pressure.device)) % 60
        recent = self.pressure[:, idx]
        p15, p30, p60 = [recent[:, :n].mean(1) for n in (15, 30, 60)]
        z_mass = F.pad(p30[:, :1], (0, 2))
        precision = self.info.sum(1)
        rhs = self.rhs.sum(1)
        # 零中心弱岭对照与物理先验强岭对照。方向信息不足时，修正受岭项抑制。
        ls = torch.linalg.solve(precision+4.*self.unit, rhs[..., None]).squeeze(-1)
        fused = torch.linalg.solve(precision+48.*self.unit, (rhs+48.*p30)[..., None]).squeeze(-1)
        # 过驱动证据不支持刚性负载假设时，保留独立法向冲量估计，拒绝用残差认载。
        guarded = torch.where((self.over.sum(1).amax(1, keepdim=True)>=3.), p30, fused)
        est = initial['est']
        variants = dict(est=est, est_u=est, est_now=est, known_now=initial['est_known'])
        for name, z in zip(CONTEXT[3:10], (z_mass, p15, p30, p60, ls, fused, guarded), strict=True):
            variants[name] = mapped(self.teacher, est, z)
        evidence = torch.stack([variants[name].context[:, [26, 13, 14, 15]] for name in CONTEXT], 1)
        return variants, dict(context=evidence, spectrum=torch.linalg.eigvalsh(precision))


def rollout(wm, actor, state, history, now, u):
    """当前动作偏置只加一次；后续五拍以各预测状态继续冻结的传感 Actor。"""
    task = wm.task
    outputs = []
    for i in range(6):
        a = actor(history)
        if not i:
            a = a+u
        # 延迟敏感性对照：只替换网络内部的前一目标槽。Actor 历史仍按自然时序更新。
        inputs = task.model_input(state, a)
        prev = torch.where(now[:, None]==1, inputs[:, 122:134], inputs[:, 134:146])
        if not i:
            prev = prev+.65*(now[:, None]==2)*u
        delta = wm.predict_delta(torch.cat((inputs[:, :134], prev, inputs[:, 146:]), -1))
        state = task.advance(state, a, task.integrate(state, a, delta), model_delta=delta)
        y = torch.cat((task.tracking_velocity(state), state.physical[:, GRAVITY][:, :2],
                       state.physical[:, JOINT_TORQUE]), 1)
        outputs.append(y)
        history = append_history(history, task.observe(state, noisy=False))
    return torch.stack(outputs, dim=1)


def g_step(cost, y, goal, u):
    # 与三轮相同的六拍联合代价。母策略在此前无修正。
    return cost.cost(y, goal, u, torch.zeros_like(u[:, 0]))


@torch.no_grad()
def examine(teacher, policy, rivals, raw, refreshed, telemetry, spec, t, labels, study):
    device = policy.h.device
    states = initial(teacher, raw, refreshed, spec, policy.history, policy.h, telemetry[:, -1, 24:28], t)
    info = dict(actual=states['truth'].physical, estimated=states['est'].physical)
    if labels == CONTEXT:
        states, measured = study.states(states, t)
        info.update(measured)
    b, m = len(raw), len(labels)
    st = TaskState.from_flat(torch.cat([states[a].data for a in labels]), states['est'].widths)
    history = policy.history.repeat(m, 1, 1)
    now = torch.tensor([2 if k.endswith('_u') else int(k.endswith('_now')) for k in labels], device=device).repeat_interleave(b)
    model = teacher.selector.world_model
    cost = Response().to(device)
    goal = cost.goal(policy.h)
    with torch.enable_grad():
        u = history.new_zeros((m*b, 12), requires_grad=True)
        zero = rollout(model, policy.actor, st, history, now, u)
        loss = g_step(cost, zero[:, None], goal.repeat(m, 1), u[:, None])
        g = torch.autograd.grad(loss.sum(), u)[0].detach().reshape(m, b, 12).transpose(0, 1)
    g_other = []
    for r in rivals:
        _, detail = r.step(policy.h)
        g_other.append(detail['grad'])
    g = torch.cat((g, torch.stack(g_other, 1)), 1)
    equal = -RADIUS*g/g.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    axes = torch.eye(12, device=device)
    actions = torch.cat([sign*eps*axes for eps in EPS for sign in (1, -1)])
    interventions = torch.cat((g.new_zeros((b, 2, 12)), actions.expand(b, -1, -1), equal, .5*equal), 1)
    # 预测同一组 24 个 ±0.02 轴向动作、各模型自身的两个等方向候选。
    common = interventions[:, N_COMMON-24:N_COMMON].unsqueeze(0).expand(m+len(rivals), -1, -1, -1)
    own = torch.stack((equal, .5*equal), 2).transpose(0, 1)
    candidates = torch.cat((common, own), 2)
    k = candidates.shape[2]
    raw_output = []
    # 切块限制诊断显存，无需保留候选分支的图。
    for x in candidates[:m].flatten(0, 2).split(4096):
        offset = sum(len(item) for item in raw_output)
        idx = torch.arange(offset, offset+len(x), device=device)//k
        raw_output.append(rollout(model, policy.actor, st.index(idx), history[idx], now[idx], x))
    pred = torch.cat(raw_output).reshape(m, b, k, 6, 17).transpose(0, 1)
    zero = zero.reshape(m, b, 6, 17).transpose(0, 1)
    rivals_pred = [r.predict(torch.cat((interventions[:, :1], candidates[m+i]), 1)) for i, r in enumerate(rivals)]
    pred = torch.cat((torch.cat((zero[:, :, None], pred), 2), torch.stack(rivals_pred, 1)), 1)
    return dict(pred=pred, grad=g, u=interventions, command=goal[:, :3], **info)


def simulate(n, seed, ticks, threads, device, labels):
    torch.set_num_threads(threads if device == "cpu" else 1)
    torch.manual_seed(seed)
    teacher = Teacher(device)
    actor = load_actor(device, ACTOR)
    policy = ActorPolicy(actor)
    cmd, ids, schedule = design(n, seed, max(ticks)+6)
    commands = torch.as_tensor(cmd, device=device)
    b = len(ids)
    rivals = [Controller('logs/round3/world/301/pace.pt', b, device, arm) for arm in ('fixed', 'full')]
    study = ConditionProbe(teacher, b)
    arms = labels+ARMS[-2:]
    count = N_COMMON+2*len(arms)
    pool = LegacyPool(max(b, min(CHUNK, b)*count)+b, threads)
    obs, _, raw = pool.advance(schedule[0], seeds=ids, teacher=True)
    logs = []
    for t in range(max(ticks)+1):
        x = torch.as_tensor(obs, device=device)
        base = policy.propose(Go2DeploymentObservation(x, commands[t]))
        telemetry = torch.as_tensor(pool.telemetry(b), device=device)
        if t >= 50:
            for r in rivals:
                r.observe(telemetry)
        if labels == CONTEXT and t >= 8:
            study.observe(policy.h, telemetry, t)
        if t in ticks:
            aligned = pool.refreshed(b)
            np.testing.assert_array_equal(aligned[:, :37], raw[:, :37])
            args = [torch.as_tensor(a, device=device) for a in (raw, aligned, telemetry, schedule[t])]
            data = examine(teacher, policy, rivals, *args, t, labels, study)
            result = {k:v.cpu().numpy() for k, v in data.items()}
            seq = F.pad(data['u'][:, :, None], (0, 0, 0, 5))
            # 旧版分叉函数暂存并完整恢复母轨迹，含传感噪声与观测器记忆。
            truth = branch(pool, policy, commands, schedule, seq, t)
            np.testing.assert_array_equal(truth[:, 0], truth[:, 1])
            lag = pool.lag_probe(base.cpu().numpy(), result['u'][0, N_COMMON-24:N_COMMON])
            np.testing.assert_array_equal(lag[:, 0], truth[:, N_COMMON-24:N_COMMON, 0, :3])
            np.testing.assert_array_equal(lag[:, -1, 0], truth[:, 0, 0, :3])
            result.update(truth=truth, last=raw, endpoint=aligned, lag=lag)
            logs.append(result)
            print('snapshot', t, 'mothers', b, 'branches', b*count, flush=True)
        action = policy.commit(torch.zeros_like(base))
        obs, _, raw = pool.advance(schedule[t], action.cpu().numpy(), teacher=True)
    pool.close()
    return {k:np.stack([entry[k] for entry in logs]) for k in logs[0]} | dict(
        ticks=ticks, cases=CASES, ids=ids, schedule=schedule, arms=arms, seed=seed)


# ---------- 旧检查点初态误差分解 ----------

# 对广义量做独立替换并重算 FK。所有角速度用机身系，线速度用航向系。
GROUPS = {'height': (0,), 'tilt': (1,2,3), 'xy': (4,5), 'vz': (6,),
          'gyro': (7,8,9), 'encoders': range(10,34), 'qacc': range(73,85), 'contact': range(93,97),
          'feet': range(97,109), 'torque': range(109,121), 'momentum': range(122,125),
          'base': range(10), 'body': range(34), 'aux': range(73,125), 'all_local': range(125)}


def replace_group(task, est, truth, columns):
    # 用相同零航向规范，足端切向力从参考状态世界系旋转至航向系。
    p = est.physical.clone()
    p[:, columns] = truth.physical[:, columns]
    zero = p[:, :1]*0.
    R = level_rotation(p[:, 1:4])
    pos = torch.cat((zero, zero, p[:, :1]), 1)
    general = (pos, R, p[:, 4:7], mv3(R, p[:, 7:10]), p[:, 10:22]+task.default_joint_pos, p[:, 22:34])
    forces = p[:, 97:109].view(-1, 4, 3)
    if 97 in columns:
        forces = yaw_rotate_inverse(forces, truth.physical[:, 72:73])
    aux = torch.cat((p[:, 73:85], p[:, 93:97], forces.flatten(1), p[:, 109:125]), 1)
    return TaskState(task.physical_state(general, aux), est.memory, est.command, est.context)


def replay_initialization(ticks, n, seed, device):
    """同一数据发生器重放旧开发母轨迹。只有离线诊断分支替换物理量，梯度不下发。"""
    torch.set_num_threads(1 if device=='cuda' else 4)
    torch.manual_seed(seed)
    teacher = Teacher(device)
    model = teacher.selector.world_model
    actor = load_actor(device, ACTOR)
    policy = ActorPolicy(actor)
    cmd, ids, schedule = design(n, seed, max(ticks)+6)
    b = len(ids)
    cost = Response().to(device)
    pool = LegacyPool(b, 4)
    obs, _, raw = pool.advance(schedule[0], seeds=ids, teacher=True)
    results = []
    for t in range(max(ticks)+1):
        policy.propose(Go2DeploymentObservation(torch.as_tensor(obs, device=device), torch.as_tensor(cmd[t], device=device)))
        if t in ticks:
            args = [torch.as_tensor(a, device=device) for a in (raw, pool.refreshed(b), schedule[t])]
            load = torch.as_tensor(pool.telemetry(b)[:, -1, 24:28], device=device)
            src = initial(teacher, *args, policy.history, policy.h, load, t)
            x, y = src['est'], src['nominal']
            grouped = dict(sensor=x)
            grouped.update({k:replace_group(teacher.task, x, y, fields) for k,fields in GROUPS.items()})
            grouped.update(nominal=y, sensor_known=src['est_known'], truth=src['truth'])
            m = len(grouped)
            state = TaskState.from_flat(torch.cat([s.data for s in grouped.values()]), x.widths)
            h = policy.history.repeat(m, 1, 1)
            target = cost.goal(policy.h).repeat(m, 1)
            predictions, gradients = [], []
            for idx in torch.arange(m*b, device=device).split(6*b):
                u = h.new_zeros((len(idx),12), requires_grad=True)
                yhat = rollout(model, actor, state.index(idx), h[idx], torch.ones(len(idx), device=device), u)
                value = g_step(cost, yhat[:, None], target[idx], u[:, None])
                predictions.append(yhat.detach())
                gradients.append(torch.autograd.grad(value.sum(), u)[0])
            pred, grad = torch.cat(predictions), torch.cat(gradients)
            def flat(v):
                return v.detach().reshape(m, b, *v.shape[1:]).transpose(0,1).cpu().numpy()
            results.append((raw.copy(), flat(pred), flat(grad)))
        action = policy.commit(torch.zeros_like(policy.base))
        obs, _, raw = pool.advance(schedule[t], action.cpu().numpy(), teacher=True)
    pool.close()
    last, pred, grad = [np.stack(v) for v in zip(*results, strict=True)]
    return dict(last=last, pred=pred, grad=grad, groups=list(grouped))
