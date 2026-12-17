# Copyright (c) 2026-2027 zh
"""复核四象限训练的原始轨迹索引、模型、选择规则与验证误差。
运行 PYTHONPATH=. .venv/bin/python -B scripts/round3_actor_verify.py logs/round3/actors
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from src.round2.protocol import load_actor


def verify(root):
    config = json.loads((root / "config.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if not config["replay_steps"]:
        assert summary["optimization_s"] >= config["train_seconds"]
    assert summary["peak_bytes"] < 4e9
    sources = []
    for seed in config["seeds"]:
        group = root / str(seed)
        reference = []
        for arm in config["factors"]:
            path = group / f"{arm}.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False)
            assert ck["seed"] == seed and ck["factor"] == arm
            actor = load_actor("cpu", path)
            z = torch.load(group / f"{arm}_data.pt", map_location="cpu", weights_only=True)
            assert z["x"].shape == (len(config["levels"]) * config["train_n"] * config["horizon"], 5, 59)
            assert z["xv"].shape == (config["val_n"] * config["horizon"], 5, 59)
            for data in (z["x"], z["xv"]):
                assert bool(data[..., 47:59].abs().max() > 0) == (arm[0] == "1")
            with path.with_suffix(".csv").open() as stream:
                rows = list(csv.DictReader(stream))
            best = min(rows, key=lambda row: float(row["val_mse"]))
            assert int(rows[-1]["step"]) == summary["steps_per_arm"]
            assert float(best["val_mse"]) == ck["val_mse"] and int(best["step"]) == ck["step"]
            output = torch.cat([actor(batch) for batch in z["xv"].split(1024)])
            measured = (output - z["yv"]).square().mean().item()
            np.testing.assert_allclose(ck["val_mse"], measured, rtol=1e-4, atol=1e-9)
            src = np.load(group / f"{arm}_sources.npz")
            reference.append(np.r_[src["train"], src["val"]])
            print("verified", seed, arm, ck["step"], ck["val_mse"], measured)
        for rows in reference[1:]:
            np.testing.assert_array_equal(rows, reference[0])
        sources.extend(reference[0][:, 0])
    assert len(sources) == len(np.unique(sources))
    print("verified sources", len(sources))


if __name__ == "__main__":
    torch.set_num_threads(2)
    verify(Path(sys.argv[1]))
