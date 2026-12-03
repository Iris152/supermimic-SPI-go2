# Copyright (c) 2026-2027 zh
"""
内容：
    训练真值质量条件 Actor 匹配的四步世界模型并保存盲测结果。

用法：
    PYTHONPATH=. .venv/bin/python scripts/train_go2_matched_payload.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.tasks.locomotion.go2_supermimic.rl.payload_matched_model import MatchedWorldConfig, fit_matched_world


DATASET = Path("logs/round4/go2_payload_matched/dataset.pt")
OUTPUT = DATASET.parent / "world"
LEGACY = Path("logs/round2/go2_payload_20261125/world_model/s31/world_model_selected.pt")


def main() -> None:
    defaults = MatchedWorldConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--legacy-world", type=Path, default=LEGACY)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--partition-seed", type=int, default=defaults.partition_seed)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--minimum-updates", type=int, default=defaults.minimum_updates)
    parser.add_argument("--minimum-training-seconds", type=float, default=defaults.minimum_training_seconds)
    parser.add_argument("--validation-interval", type=int, default=defaults.validation_interval)
    parser.add_argument("--development-limit", type=int, default=defaults.development_limit)
    args = parser.parse_args()
    config = MatchedWorldConfig(seed=args.seed, partition_seed=args.partition_seed, batch_size=args.batch_size,
                                learning_rate=args.learning_rate, minimum_updates=args.minimum_updates,
                                minimum_training_seconds=args.minimum_training_seconds,
                                validation_interval=args.validation_interval, development_limit=args.development_limit)
    fit_matched_world(args.dataset, args.legacy_world, args.output_dir, device=args.device, config=config)


if __name__ == "__main__":
    main()
