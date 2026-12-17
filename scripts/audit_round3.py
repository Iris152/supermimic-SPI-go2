# Copyright (c) 2026-2027 zh
"""审计第三轮部署调用链、传感器与物理边界，并运行全配对反事实测试。
用法：PYTHONPATH=. .venv/bin/python -B scripts/audit_round3.py
      PYTHONPATH=. .venv/bin/python -B scripts/audit_round3.py --trained --lock logs/round3/lock.json
"""
import argparse
import ast
import io
import json
import os
from pathlib import Path
import re
import sys
import unittest

from scripts.audit_round2 import DENIED
from tests.round3.test_privilege import pairings

ROOT = Path(__file__).resolve().parents[1]
ONLINE = ('src/round2/control.py','src/round3/actor.py','src/round3/evidence.py',
          'src/round3/feedback.py','agents/supermimic/response2.py','agents/supermimic/response3.py',
          'agents/supermimic/policy.py','agents/supermimic/world_model.py')
FORBIDDEN = DENIED | {'real','truth','oracle','Pool','diagnostics','physics','mjData',
                      'params','specs','source','seeds','schedule','events','efc_force','mj_contactForce'}
IMPORTS = {'torch','torch.nn','torch.nn.functional','time','math','dataclasses','__future__',
           'src.round2.control','src.round3.evidence','.world_model'}


def content(name):
    return (ROOT/name).read_text(encoding='utf-8')


def inspect_online(name,issues):
    tree = ast.parse(content(name))
    if name.endswith('/world_model.py'):
        selected = [f for f in tree.body if isinstance(f,ast.ClassDef) and f.name=='RunningNorm']
        if len(selected)!=1:
            issues.append(name+' missing RunningNorm')
        tree = ast.Module(body=selected,type_ignores=[])
    for node in ast.walk(tree):
        fields = []
        imports = []
        if isinstance(node,ast.Import):
            imports = [v.name for v in node.names]
        if isinstance(node,ast.ImportFrom):
            imports = ['.'*node.level + node.module]
            fields = [v.name for v in node.names]
            if imports==['.world_model'] and fields!=['RunningNorm']:
                issues.append(name+' unexpected world_model dependency')
        if isinstance(node,ast.Name):
            fields = [node.id]
        if isinstance(node,ast.Attribute) and node.attr!='eval':
            fields = [node.attr]
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            fields = [node.value]
        for key in fields:
            if key in FORBIDDEN:
                issues.append(f'{name}:{node.lineno} denied field {key}')
        for module in imports:
            if module not in IMPORTS:
                issues.append(f'{name}:{node.lineno} unexpected import {module}')


def compact(name):
    text = re.sub(r'//[^\n]*','',content(name))
    return re.sub(r'\s+','',text)


def scan_native(issues):
    pool = next(n for n in ast.parse(content('src/round3/physics.py')).body
                if isinstance(n,ast.ClassDef) and n.name=='Pool')
    paths = {
        'advance': ('self.lib.advance(self.handle, n, params.ctypes.data, act, ids, noise, obs.ctypes.data, '
                    'score.ctypes.data, phys.ctypes.data if teacher else None)', 'return (obs, score, phys)'),
        'telemetry': ('self.lib.read_telemetry(self.handle, n, data.ctypes.data)', 'return data'),
    }
    for name,(call,returns) in paths.items():
        method = next(n for n in pool.body if isinstance(n,ast.FunctionDef) and n.name==name)
        if [ast.unparse(n) for n in method.body[-2:]]!=[call,returns]:
            issues.append('physics.py changed native output '+name)
        native = [ast.unparse(n) for n in ast.walk(method) if isinstance(n,ast.Call)
                  and ast.unparse(n.func).startswith('self.lib.')]
        if native != [call]:
            issues.append('physics.py mixed source '+name)
    batch = compact('src/round3/batch.cpp')
    sensor = content('src/round3/sensor.hpp')
    sensor = re.sub(r'//[^\n]*','',sensor)
    for key in ('qfrc_constraint','sensordata','actuator_force','body_mass','body_ipos','contact',
                'ncon','xquat','efc_force','site_xpos','body_inertia','qfrc_bias','state','spec',
                'qfrc_actuator','mj_contactForce','geom_friction','actuator_forcerange'):
        if re.search(r'\b'+key+r'\b',sensor):
            issues.append('sensor.hpp denied '+key)
    for ptr,allowed in [('nominal',{'dof_armature','site_bodyid','site_pos'}),
                        ('d',{'qpos','qvel','qacc','xmat','xpos'})]:
        found=set(re.findall(r'\b'+ptr+r'->(\w+)',sensor))
        if found!=allowed:
            issues.append('sensor.hpp changed fields '+str(sorted(found^allowed)))
    required = (
        'j<3?d->sensordata[j]:j<6?d->sensordata[j+3]:j<30?joints[j-6]:d->actuator_force[j-30]',
        'p[j]=raw+bias[j]+scale*sd*normal(gen)',
        'p[j+42]=kp[j%3]*(d->ctrl[j]-p[j+6])-kd[j%3]*p[j+18]',
        'std::copy_n(d->qpos+7,12,joints);std::copy_n(d->qvel+6,12,joints+12);',
        'model[i]=mj_copyModel(nullptr,m)', 'tmp=p->scratch[omp_get_thread_num()]',
        'r.reader.sample(d,joints,r.packet,seeds!=nullptr);r.estimator.update(p->nom,tmp,r.packet,r.obs);',
        'std::copy_n(r.obs,62,obs)', 'mj_copyData(p->state[j],p->model[j],p->state[i]);p->rows[j]=p->rows[i];',
    )
    for token in required:
        if token not in batch:
            issues.append('batch.cpp missing '+token)
    sample = batch.split('voidsample(',1)[1].split('structRow',1)[0]
    if set(re.findall(r'd->(\w+)',sample))!={'ctrl','actuator_force','sensordata'}:
        issues.append('batch.cpp sample source')
    if re.findall(r'sensordata\[([^\]]+)\]',sample)!=['j','j+3']:
        issues.append('batch.cpp IMU selection')
    if 'qfrc_constraint' in batch:
        issues.append('batch.cpp constraint field')
    tele = ('auto*tele=r.telemetry[k];std::copy_n(r.packet+42,12,tele);'
            'std::copy_n(r.packet+30,12,tele+12);for(intl=0;l<4;l++)tele[24+l]=r.estimator.force[l][2];')
    if tele not in batch or batch.count('.telemetry[')!=2:
        issues.append('batch.cpp telemetry source')
    read = batch.split('voidread_telemetry(',1)[1].split('voiddiagnostics(',1)[0]
    if 'std::copy_n(p->rows[i].telemetry[k],28,out+(4*i+k)*28)' not in read:
        issues.append('batch.cpp telemetry extraction')
    if (ROOT/'build/round3.so').stat().st_mtime_ns < max(
            (ROOT/'src/round3'/p).stat().st_mtime_ns for p in ('batch.cpp','sensor.hpp')):
        issues.append('Rebuild native library using bash scripts/build_round3.sh')


def function(name,fn):
    items = ast.parse(content(name)).body
    return next(node for node in items if isinstance(node,ast.FunctionDef) and node.name==fn)


def scan_sources(issues):
    fn = function('src/round3/evaluation.py','evaluate')
    calls = [node for node in ast.walk(fn) if isinstance(node,ast.Call)]
    observed = [n for n in calls if ast.unparse(n.func)=='selector.observe']
    act = [n for n in calls if ast.unparse(n.func)=='policy.act']
    telemetry = [n for n in calls if ast.unparse(n.func)=='pool.telemetry']
    advance = [n for n in calls if ast.unparse(n.func)=='pool.advance']
    wanted = 'policy.act(Go2DeploymentObservation(torch.as_tensor(obs, device=device), commands[t]))'
    if [ast.unparse(n) for n in act]!=[wanted]:
        issues.append('evaluation.py control inputs')
    if [ast.unparse(n) for n in observed]!=['selector.observe(torch.as_tensor(telemetry, device=device))']:
        issues.append('evaluation.py evidence inputs')
    if len(telemetry)!=1 or len(advance)!=2 or not (
            advance[0].lineno<telemetry[0].lineno<observed[0].lineno<act[0].lineno<advance[1].lineno):
        issues.append('evaluation.py feedback timing')
    for node in ast.walk(fn):
        if isinstance(node,ast.Assign):
            for target in node.targets:
                field = ast.unparse(target)
                value = ast.unparse(node.value)
                if field in ('obs','commands','telemetry') and value!=dict(
                        obs='x',commands='torch.as_tensor(cmd, device=device)',telemetry='pool.telemetry(b)')[field]:
                    issues.append('evaluation.py unexpected rewrite '+field)
                if field.startswith(('obs[','commands[','telemetry[','cmd[','x[')):
                    issues.append('evaluation.py in-place overwrite '+field)
                if isinstance(target,ast.Tuple) and any(ast.unparse(v) in ('obs','x') for v in target.elts):
                    if ast.unparse(target.elts[0]) not in ('obs','x') or not value.startswith('pool.advance('):
                        issues.append('evaluation.py physics stream order')
    data = ast.unparse(function('scripts/round3_collect.py','collect'))
    order = ['policy.propose(Go2DeploymentObservation(x, command))','evidence.estimate()',
             'branch(pool, policy, command, p, t, u)','policy.commit(perturb)',
             'pool.advance(p[t], a.cpu().numpy())',
             'evidence.observe(torch.as_tensor(pool.telemetry(n), device=DEV))']
    locs = [data.find(s) for s in order]
    if min(locs)<0 or locs!=sorted(locs):
        issues.append('round3_collect.py support order')
    saved = ast.unparse(function('scripts/round3_collect.py','branch'))
    if 'pool.fork(np.arange(n) + K * n, np.arange(n))' not in saved:
        issues.append('round3_collect.py missing parent restore')
    train = ast.unparse(function('scripts/train_response3.py','dataset'))
    if "tuple((d[k] for k in ('h', 'z', 'u', 'y')))" not in train:
        issues.append('train_response3.py label or source isolation')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trained',action='store_true')
    parser.add_argument('--lock',type=Path)
    args = parser.parse_args()
    if args.trained != (args.lock is not None):
        parser.error('Specify both --trained and --lock, or neither for the fixture audit.')
    if args.trained:
        lock = json.loads(args.lock.read_text())
        for path,stamp in lock['weights'].items():
            stat = Path(path).stat()
            assert [stat.st_size,stat.st_mtime_ns]==stamp
        cfg = lock['cfg']
    else:
        cfg = dict(wm=dict(radius=.084,weight=1.,window=20),pi=1.)
    os.environ['R3_AUDIT_CONFIG'] = json.dumps(dict(cfg,trained=args.trained))
    issues = []
    for path in ONLINE:
        inspect_online(path,issues)
    scan_native(issues)
    scan_sources(issues)
    suite = unittest.TestSuite()
    for pattern in ('test_privilege.py','test_physics.py'):
        suite.addTests(unittest.TestLoader().discover(str(ROOT/'tests/round3'),pattern=pattern))
    output = io.StringIO()
    result = unittest.TextTestRunner(output,verbosity=2).run(suite)
    sys.stderr.write(output.getvalue())
    ok = result.wasSuccessful() and result.testsRun>=17 and not result.skipped and not issues
    mode = 'trained' if args.trained else 'fixture'
    report = dict(passed=ok,mode=mode,device='cpu',cfg=cfg,combinations=pairings(args.trained),
                  online=ONLINE,violations=issues,tests=result.testsRun,failures=len(result.failures),
                  errors=len(result.errors),skipped=len(result.skipped),log=output.getvalue().splitlines())
    folder = ROOT/'logs/round3/audit'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(mode+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='log'}))
    if not ok:
        raise SystemExit(1)


if __name__=='__main__':
    main()
