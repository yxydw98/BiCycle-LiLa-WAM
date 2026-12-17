"""Download RoboDojo LeRobot v2.1 / HDF5 subsets (demo, subset8, or full34) from Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bicycle_wam.data.robodojo_dataset import (
    DIAGNOSTIC_8_TASKS,
    GEN_TASKS,
    LONG_HORIZON_TASKS,
    MEMORY_TASKS,
    PRECISION_TASKS,
    match_task_name,
)


def _normalize_task_token(text: str) -> str:
    return text.strip().lower().replace("_", " ")


def select_lerobot_episode_indices(meta_dir: Path, target_tasks: Sequence[str]) -> List[int]:
    """Parse LeRobot meta/episodes.jsonl (+ meta/tasks.jsonl) and return matching episode indices."""
    episodes_path = meta_dir / "episodes.jsonl"
    if not episodes_path.exists():
        raise FileNotFoundError(f"Missing LeRobot metadata file: {episodes_path}")

    tasks_map: Dict[int, str] = {}
    tasks_path = meta_dir / "tasks.jsonl"
    if tasks_path.exists():
        with tasks_path.open("r", encoding="utf-8") as tf:
            for line in tf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "task_index" in rec and "task" in rec:
                    tasks_map[int(rec["task_index"])] = str(rec["task"])

    target_set = set(target_tasks)
    norm_targets = [(t, t.lower(), _normalize_task_token(t)) for t in target_tasks]
    per_task_counts: Dict[str, int] = {t: 0 for t in target_tasks}

    selected: List[int] = []
    sample_entries: List[str] = []
    with episodes_path.open("r", encoding="utf-8") as ef:
        for line in ef:
            if not line.strip():
                continue
            rec = json.loads(line)
            ep_idx = int(rec["episode_index"])
            cand_strings: List[str] = []
            for key in ("task", "task_name"):
                if key in rec and rec[key]:
                    cand_strings.append(str(rec[key]))
            for t_item in rec.get("tasks", []):
                if isinstance(t_item, int) and t_item in tasks_map:
                    cand_strings.append(tasks_map[t_item])
                else:
                    cand_strings.append(str(t_item))
            if "task_index" in rec and int(rec["task_index"]) in tasks_map:
                cand_strings.append(tasks_map[int(rec["task_index"])])

            if len(sample_entries) < 5:
                sample_entries.append(f"ep={ep_idx}: {cand_strings}")

            matched_task: str | None = None
            for s in cand_strings:
                canonical = match_task_name(s)
                if canonical in target_set:
                    matched_task = canonical
                    break
                s_lo = s.lower()
                s_sp = _normalize_task_token(s)
                for orig_t, tok_lo, tok_sp in norm_targets:
                    if tok_lo in s_lo or tok_sp in s_sp:
                        matched_task = orig_t
                        break
                if matched_task is not None:
                    break
            if matched_task is not None:
                selected.append(ep_idx)
                per_task_counts[matched_task] = per_task_counts.get(matched_task, 0) + 1

    print(f"LeRobot subset selection breakdown: {per_task_counts}")
    missing_tasks = [t for t, cnt in per_task_counts.items() if cnt == 0]
    if missing_tasks:
        print(
            f"[WARN] Zero episodes matched for target tasks: {missing_tasks}. "
            f"Sample entries: {sample_entries}"
        )

    if not selected:
        raise ValueError(
            f"No episodes matched target_tasks={list(target_tasks)} in {episodes_path}. "
            f"Sample entries: {sample_entries}"
        )
    return sorted(set(selected))


def build_episode_patterns(ep_indices: Sequence[int]) -> List[str]:
    prefix = "data/RoboDojo_lerobot_v21_video"
    patterns: List[str] = []
    for idx in ep_indices:
        patterns.append(f"{prefix}/data/*/episode_{int(idx):06d}.parquet")
        patterns.append(f"{prefix}/videos/*/*/episode_{int(idx):06d}.mp4")
    return patterns


def build_allow_patterns(subset: str, fmt: str = "lerobot_v21") -> List[str]:
    if subset == "demo":
        return ["data/demo/*"]
    if fmt == "hdf5":
        tasks = (
            DIAGNOSTIC_8_TASKS
            if subset == "subset8"
            else (GEN_TASKS + MEMORY_TASKS + PRECISION_TASKS + LONG_HORIZON_TASKS)
        )
        return [f"data/RoboDojo/{task}/*" for task in tasks]
    if subset == "full34":
        return ["data/RoboDojo_lerobot_v21_video/*"]
    if subset == "subset8":
        # Two-step download: Step A fetches meta/*; Step B filters episodes.jsonl -> chunk/episode patterns
        return [
            "data/RoboDojo_lerobot_v21_video/meta/*",
            "data/RoboDojo_lerobot_v21_video/*.json",
        ]
    raise ValueError(f"Unknown subset '{subset}'. Choose from: demo, subset8, full34.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download RoboDojo dataset subset from Hugging Face.")
    parser.add_argument(
        "--subset",
        type=str,
        default="subset8",
        choices=["demo", "subset8", "full34"],
        help="Dataset slice to download.",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="lerobot_v21",
        choices=["lerobot_v21", "hdf5"],
        help="Source format under RoboDojo-Benchmark/RoboDojo/data/.",
    )
    parser.add_argument("--repo-id", type=str, default="RoboDojo-Benchmark/RoboDojo")
    parser.add_argument("--out-dir", type=str, default="data/RoboDojo")
    parser.add_argument("--dry-run", action="store_true", help="Print download plan without fetching files.")
    args = parser.parse_args()

    step_a_patterns = build_allow_patterns(args.subset, fmt=args.format)
    if args.dry_run:
        print(f"Repository: {args.repo_id}")
        print(f"Destination: {Path(args.out_dir).resolve()}")
        print(f"Subset: {args.subset} | Format: {args.format}")
        if args.subset == "subset8" and args.format == "lerobot_v21":
            print("Two-step selective LeRobot v2.1 plan:")
            print("  Step A (fetch metadata):")
            for p in step_a_patterns:
                print(f"    - {p}")
            print(f"  Step B: parse meta/episodes.jsonl matching {DIAGNOSTIC_8_TASKS}")
            print("    and fetch data/RoboDojo_lerobot_v21_video/data/*/episode_<idx>.parquet")
            print("    plus data/RoboDojo_lerobot_v21_video/videos/*/*/episode_<idx>.mp4")
        else:
            print("allow_patterns:")
            for p in step_a_patterns:
                print(f"  - {p}")
        return

    from huggingface_hub import snapshot_download

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    local_dir = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(out),
        allow_patterns=step_a_patterns,
    )

    if args.subset == "subset8" and args.format == "lerobot_v21":
        meta_dir = Path(local_dir) / "data" / "RoboDojo_lerobot_v21_video" / "meta"
        ep_indices = select_lerobot_episode_indices(meta_dir, DIAGNOSTIC_8_TASKS)
        ep_patterns = build_episode_patterns(ep_indices)
        print(f"Matched {len(ep_indices)} episodes for subset8; downloading parquet + mp4 files...")
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(out),
            allow_patterns=ep_patterns,
        )

    print(f"Downloaded RoboDojo '{args.subset}' ({args.format}) into: {local_dir}")


if __name__ == "__main__":
    main()
