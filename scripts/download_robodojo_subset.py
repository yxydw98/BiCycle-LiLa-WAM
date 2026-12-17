"""Download RoboDojo LeRobot v2.1 subsets (demo, subset8, or full34) from Hugging Face Hub."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bicycle_wam.data.robodojo_dataset import (
    DIAGNOSTIC_8_TASKS,
    GEN_TASKS,
    LONG_HORIZON_TASKS,
    MEMORY_TASKS,
    PRECISION_TASKS,
)


def build_allow_patterns(subset: str) -> List[str]:
    prefix = "RoboDojo_lerobot_v21_video"
    if subset == "demo":
        return [
            f"{prefix}/meta/*",
            f"{prefix}/*stack_bowls*",
            f"{prefix}/*insert_key*",
        ]
    if subset == "subset8":
        patterns = [f"{prefix}/meta/*", f"{prefix}/*.json"]
        for task in DIAGNOSTIC_8_TASKS:
            patterns.append(f"{prefix}/*{task}*")
        return patterns
    if subset == "full34":
        patterns = [f"{prefix}/meta/*", f"{prefix}/*.json"]
        for task in GEN_TASKS + MEMORY_TASKS + PRECISION_TASKS + LONG_HORIZON_TASKS:
            patterns.append(f"{prefix}/*{task}*")
        return patterns
    raise ValueError(f"Unknown subset '{subset}'. Choose from: demo, subset8, full34.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download RoboDojo LeRobot v2.1 dataset subset.")
    parser.add_argument(
        "--subset",
        type=str,
        default="subset8",
        choices=["demo", "subset8", "full34"],
        help="Dataset slice to download.",
    )
    parser.add_argument("--repo-id", type=str, default="RoboDojo-Benchmark/RoboDojo")
    parser.add_argument("--out-dir", type=str, default="data/RoboDojo")
    parser.add_argument("--dry-run", action="store_true", help="Print patterns without downloading.")
    args = parser.parse_args()

    patterns = build_allow_patterns(args.subset)
    if args.dry_run:
        print(f"Repository: {args.repo_id}")
        print(f"Destination: {Path(args.out_dir).resolve()}")
        print("allow_patterns:")
        for p in patterns:
            print(f"  - {p}")
        return

    from huggingface_hub import snapshot_download

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    local_dir = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(out),
        allow_patterns=patterns,
    )
    print(f"Downloaded RoboDojo '{args.subset}' into: {local_dir}")


if __name__ == "__main__":
    main()
