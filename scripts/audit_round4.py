# Copyright (c) 2026-2027 zh
"""审核实际模型的在线依赖与传感接口。用法：PYTHONPATH=. .venv/bin/python scripts/audit_round4.py"""
import ast
import re
import json
from pathlib import Path
import unittest

from scripts.audit_round3 import inspect_online, IMPORTS, FORBIDDEN, compact, function, scan_native
from scripts.round4_run import weights
from src.round4.evaluation import ROOT

DEPLOY = ['src/round2/control.py','agents/supermimic/policy.py','agents/supermimic/world_model.py',
          'src/round3/actor.py','src/round3/feedback.py','src/round4/port.py','src/round4/evidence.py',
          'src/round4/controller.py','agents/supermimic/transfer4.py']


def audit():
    lock = json.loads((ROOT/'lock.json').read_text())
    assert weights()==lock['weights']
    issues = []
    IMPORTS.update({'agents.supermimic.transfer4','src.round4.port','src.round3.feedback','.evidence','.port',
                    'src.tasks.locomotion.go2_supermimic.mdp.reference_kinematics'})
    FORBIDDEN.update({'xfrc_applied','qfrc_applied','branch','actuation','protocol','legacy','Pool','future'})
    for f in DEPLOY:
        inspect_online(f,issues)
    # 核对复用的 R3 估计器和 R4 的接线。原生仿真输出之外只许读取已完成的遥测与标志。
    scan_native(issues)
    batch = compact('src/round4/batch.cpp')
    readout = batch.split('voidsample(',1)[1].split('structRow',1)[0]
    assert set(re.findall(r'd->(\w+)',readout))=={'sensordata','actuator_force','ctrl'}
    assert re.findall(r'sensordata\[([^\]]+)\]',readout)==['j','j+3']
    assert 'qfrc_constraint' not in batch
    assert Path('build/round4.so').stat().st_mtime_ns>=max(Path(v).stat().st_mtime_ns for v in (
        'src/round3/sensor.hpp','src/round4/batch.cpp'))
    assert 'std::copy_n(p->rows[i].telemetry[k],28,out+(4*i+k)*28);' in batch
    for text in ('#include"../round3/sensor.hpp"','r.estimator.update(p->nom,tmp,r.packet,r.obs);',
                 'r.reader.sample(d,joints,r.packet,seeds!=nullptr);','r.fresh[k]=r.reader.fresh;',
                 'std::copy_n(r.packet+42,12,tele);','std::copy_n(r.packet+30,12,tele+12);',
                 'tele[24+l]=r.estimator.force[l][2];'):
        assert text in batch,text
    fk = Path('src/tasks/locomotion/go2_supermimic/mdp/reference_kinematics.py').read_text()
    assert 'MjModel.from_xml_path(str(GO2_XML))' in fk and 'MjData' not in fk
    fn = function('src/round4/evaluation.py','evaluate')
    calls = [ast.unparse(a) for a in ast.walk(fn) if isinstance(a,ast.Call)]
    assert [v for v in calls if v.startswith('policy.act(')]==[
        'policy.act(Go2DeploymentObservation(torch.as_tensor(obs, device=device), sent[t]))']
    body = ast.unparse(fn)
    assert body.index('observe(selector, pool')<body.index('policy.act(')<body.index('pool.advance(spec[t]')
    observe = ast.unparse(function('src/round4/evaluation.py','observe'))
    assert 'pool.telemetry(b)' in observe and 'pool.fresh(b)' in observe
    assert not issues,issues
    print('Static boundary passed',DEPLOY,'checkpoints',len(lock['weights']))
    suite = unittest.defaultTestLoader.discover('tests/round4')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful() and not result.skipped
    print('Tests passed',result.testsRun)


if __name__=='__main__':
    audit()
