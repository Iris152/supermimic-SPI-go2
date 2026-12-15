# Copyright (c) 2026-2027 zh
"""
内容：
    扫描第二轮线上依赖、采样字段和调用边界，运行污染、因果性和回退测试。
用法：
    PYTHONPATH=. .venv/bin/python -B scripts/audit_round2.py --actor 策略.pt --checkpoint 学生.pt
    未指定 --checkpoint 时只使用固定随机权重检查接口，不出具训练权重结论。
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


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ("src/round2/control.py", "agents/supermimic/response2.py", "agents/supermimic/policy.py",
          "agents/supermimic/world_model.py")
DENIED = {
    "TaskState", "PaceObserver", "PaceFeedback", "Teacher", "raw_env", "adapter", "sim",
    "mujoco", "mjlab", "qpos", "qvel", "qfrc_constraint", "qacc", "state_context", "context",
    "tracking_velocity", "body_linear_velocity", "actuator_force", "foot_force", "site_velocity",
    "contact_force", "root_quat", "physical", "body_mass", "body_ipos", "geom_friction", "teacher",
    "effort_scale", "payload_mass_kg", "ground_truth", "support_target_ring", "sensordata",
    "eval", "exec", "getattr", "__import__", "globals", "locals", "open", "compile",
}


def scan_python(name, findings):
    tree = ast.parse((ROOT / name).read_text())
    # 策略仅导入 RunningNorm；世界模型训练接口不属于部署计算。
    if name.endswith("/world_model.py"):
        selected = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RunningNorm"]
        if len(selected) != 1:
            findings.append(f"{name} normalization class missing")
        tree = ast.Module(body=selected, type_ignores=[])
    imports = []
    for node in ast.walk(tree):
        token = ""
        if isinstance(node, ast.Name):
            token = node.id
        elif isinstance(node, ast.Attribute):
            # PyTorch 的 Module.eval() 冻结训练行为，独立名字 eval 仍禁止。
            token = "" if node.attr == "eval" else node.attr
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            token = node.value
        elif isinstance(node, ast.Import):
            imports.extend(part.name for part in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            if module == ".world_model" and name.endswith("/policy.py"):
                if [n.name for n in node.names] != ["RunningNorm"]:
                    findings.append(f"{name}:{node.lineno} unexpected world model dependency")
            else:
                imports.append(module)
        if token in DENIED:
            findings.append(f"{name}:{node.lineno} denied token {token}")
    for package in imports:
        if package.split(".")[0] not in {"torch", "time", "dataclasses", "math", "__future__"}:
            findings.append(f"{name} unexpected import {package}")


def scan_evaluation(findings):
    """限制混合评估器传给控制器的数据源，只读输入第一项与指令。"""
    code = (ROOT / "src/round2/evaluation.py").read_text()
    functions = {f.name: f for f in ast.parse(code).body if isinstance(f, ast.FunctionDef)}
    boundary = functions["instruments"]
    allowed = "return Go2DeploymentObservation(torch.as_tensor(x, device=DEVICE), cmd)"
    if len(boundary.body) != 1 or ast.unparse(boundary.body[0]) != allowed:
        findings.append("evaluation.py packet constructor changed")
    calls = []
    for node in ast.walk(functions["evaluate"]):
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            if callee in {"policy.act", "policy.propose", "instruments"}:
                calls.append(ast.unparse(node))
        if not isinstance(node, ast.Assign):
            continue
        source = ast.unparse(node.value)
        for target in node.targets:
            field = ast.unparse(target)
            if field == "packet" and source != "instruments(x, c)":
                findings.append(f"evaluation.py:{node.lineno} packet rewritten")
            if field == "c" and source != "torch.tensor(cmd, device=DEVICE)":
                findings.append(f"evaluation.py:{node.lineno} command rewritten")
            if field.startswith(("x[", "xx[", "c[", "cmd[", "packet.")):
                findings.append(f"evaluation.py:{node.lineno} actuator input mutated")
            if isinstance(target, ast.Tuple):
                targets = [ast.unparse(t) for t in target.elts]
                if set(targets) & {"x", "xx"}:
                    valid = (targets[0] in {"x", "xx"} and source.startswith("pool.advance("))
                    shadow = targets == ["x", "y"] and source == "(xx[:b], yy[:b])"
                    if not (valid or shadow):
                        findings.append(f"evaluation.py:{node.lineno} unverified sensor stream")
            if field in ("x", "xx"):
                findings.append(f"evaluation.py:{node.lineno} direct sensor overwrite")
    if sorted(calls) != ["instruments(x, c)", "policy.act(packet)", "policy.propose(packet)"]:
        findings.append("evaluation.py review policy call sites")


def scan_native(findings):
    sensor, batch = [(ROOT / "src/round2" / name).read_text() for name in ("sensor.hpp", "batch.cpp")]
    sensor, batch = [re.sub(r"//[^\n]*", "", src) for src in (sensor, batch)]
    blacklist = ("qfrc_constraint", "actuator_force", "sensordata", "mj_contactForce", "body_mass", "body_ipos",
                 "cfrc_ext", "efc_force", "geom_friction", "actuator_forcerange", "site_xpos", "site_xvelp",
                 "qfrc_actuator", "body_inertia", "xquat", "ncon", "qfrc_bias", "contact", "state", "spec")
    for token in blacklist:
        if re.search(r"\b" + token + r"\b", sensor):
            findings.append(f"sensor.hpp denied field {token}")
    for ptr, expected in (("nominal", {"dof_armature", "site_bodyid", "site_pos"}),
                          ("d", {"qvel", "qpos", "qacc", "xpos", "xmat"})):
        fields = set(re.findall(r"\b" + ptr + r"->(\w+)", sensor))
        if fields != expected:
            findings.append(f"sensor.hpp {ptr} field drift {sorted(fields ^ expected)}")
    sample = batch.split("void sample(", 1)[1].split("struct Row", 1)[0]
    if set(re.findall(r"\bd->(\w+)", sample)) != {"ctrl", "sensordata", "actuator_force"}:
        findings.append("batch.cpp sensor source changed")
    compact = re.sub(r"\s+", "", batch)
    required = (
        "j<3?d->sensordata[j]:j<6?d->sensordata[j+3]:j<30?joints[j-6]:d->actuator_force[j-30]",
        "p[j]=raw+bias[j]+scale*sd*normal(gen)",
        "std::copy_n(d->qpos+7,12,joints)", "std::copy_n(d->qvel+6,12,joints+12)",
        "model[i]=mj_copyModel(nullptr,m)", "scratch[omp_get_thread_num()]",
        "if(mode==0){r.reader.sample(d,joints,r.packet,seeds!=nullptr);"
        "r.estimator.update(p->nom,tmp,r.packet,r.obs);}elsep->legacy(i,tmp,tau);",
        "std::copy_n(r.obs,62,obs)",
    )
    for fragment in required:
        if fragment not in compact:
            findings.append(f"batch.cpp review required for {fragment}")
    # 物理评分及第一轮特权基线允许访问真值，约束力不得跨入 mode=0。
    outside = batch.split("void legacy(", 1)[0] + batch.split("void emit(", 1)[1]
    if "qfrc_constraint" in outside:
        findings.append("batch.cpp constraint access outside legacy")
    if re.findall(r"sensordata\[([^\]]+)\]", re.sub(r"\s+", "", sample)) != ["j", "j+3"]:
        findings.append("batch.cpp unexpected sensor index")
    files = [ROOT / "src/round2" / name for name in ("sensor.hpp", "batch.cpp")]
    if (ROOT / "build/round2.so").stat().st_mtime < max(p.stat().st_mtime for p in files):
        findings.append("Rebuild stale physics library with bash scripts/build_round2.sh")


def main():
    parser = argparse.ArgumentParser(description="Go2 online sensor boundary and causality audit")
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selection", type=Path, help="development selection.json")
    args = parser.parse_args()
    for key, value in (("R2_AUDIT_ACTOR", args.actor), ("R2_AUDIT_CHECKPOINT", args.checkpoint)):
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value.resolve(strict=True))
    settings = dict(probe=.01)
    if args.selection is not None:
        chosen = json.loads(args.selection.read_text())["best"]
        settings = dict(chosen["kwargs"], probe=chosen["probe"])
    os.environ["R2_AUDIT_SETTINGS"] = json.dumps(settings)
    findings = []
    for file in DEPLOY:
        scan_python(file, findings)
    scan_evaluation(findings)
    scan_native(findings)
    suite = unittest.TestSuite()
    for name in ("test_privilege.py", "test_sensor.py"):
        suite.addTests(unittest.TestLoader().discover(str(ROOT / "tests/round2"), pattern=name))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    sys.stderr.write(stream.getvalue())
    ok = result.wasSuccessful() and result.testsRun >= 21 and not result.skipped and not findings
    report = dict(passed=ok, mode="trained" if args.checkpoint is not None else "fixture", device="cpu",
                  actor=str(args.actor) if args.actor is not None else "round1",
                  response=str(args.checkpoint) if args.checkpoint is not None else "random_seed_8207",
                  settings=settings, sources=[*DEPLOY, "src/round2/evaluation.py", "src/round2/sensor.hpp", "src/round2/batch.cpp"],
                  violations=findings, tests=result.testsRun, skipped=len(result.skipped),
                  failures=len(result.failures), errors=len(result.errors), log=stream.getvalue().splitlines())
    if args.output is not None:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "log"}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
