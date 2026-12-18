"""RoboDojo LeRobot v2.1 / HDF5 dataset + deterministic synthetic dataset for BiCycle-LiLa-WAM."""

from __future__ import annotations

import io
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data.event_segmenter import segment_episode_events
from bicycle_wam.data.stationary_cleaner import find_active_indices
from bicycle_wam.data.stats_normalizer import ActionStateNormalizer

logger = logging.getLogger(__name__)

# Official RoboDojo-Sim 42 tasks organized by capability axis
GEN_TASKS = [
    "stack_bowls",
    "push_T",
    "pack_objects_into_box",
    "fold_clothes",
    "hang_mugs",
    "sweep_blocks",
    "pour_liquid_into_cup",
    "make_toast",
    "arrange_largest_number",
    "sort_nesting_dolls_by_size",
    "store_laptop_and_headphones",
    "stack_blocks",
]
MEMORY_TASKS = [
    "cover_blocks",
    "match_and_pick_from_conveyor",
    "swap_blocks",
    "swap_T",
    "press_by_number",
    "imitate_sorting_sequence",
]
PRECISION_TASKS = [
    "fasten_screws",
    "plug_in_charger",
    "insert_tubes",
    "pour_balls_into_vase",
    "play_Xylophone",
    "deposit_coin",
    "insert_key",
    "build_tower",
]
LONG_HORIZON_TASKS = [
    "fill_pen_holder",
    "classify_objects",
    "put_bottles_into_dustbin",
    "play_tic_tac_toe",
    "fill_egg_holder",
    "organize_table",
    "make_kong",
    "play_stacking_toy",
]
OPEN_TASKS = [
    "align_blocks",
    "general_pickup",
    "solve_equation",
    "stack_blocks_by_language",
    "classify_objects_by_language",
    "pick_from_conveyor_by_image",
    "store_tools_in_toolbox",
    "pour_by_language",
]

# Balanced 8-task diagnostic subset spanning all 4 trainable axes (~15 GB in LeRobot v2.1)
DIAGNOSTIC_8_TASKS = [
    "insert_key",
    "plug_in_charger",
    "cover_blocks",
    "swap_blocks",
    "stack_bowls",
    "hang_mugs",
    "fill_pen_holder",
    "put_bottles_into_dustbin",
]

TASK_DEFAULT_INSTRUCTIONS = {
    "insert_key": "Pick up the key and insert it precisely into the keyhole.",
    "plug_in_charger": "Grasp the charger plug and insert it firmly into the socket.",
    "cover_blocks": "Cover each colored block with a lid and remove lids in target color order.",
    "swap_blocks": "Observe the two blocks and swap their positions on the table.",
    "stack_bowls": "Pick up the bowls and stack them neatly one inside another.",
    "hang_mugs": "Pick up each mug by its handle and hang it onto the mug rack.",
    "fill_pen_holder": "Pick up all pens on the desk and place them upright into the pen holder.",
    "put_bottles_into_dustbin": "Pick up the bottles and throw them into the dustbin, using handover when needed.",
}

ALL_KNOWN_TASKS = GEN_TASKS + MEMORY_TASKS + PRECISION_TASKS + LONG_HORIZON_TASKS + OPEN_TASKS

TASK_KEYWORD_RULES: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "insert_key": (("key", "insert"), ("key", "lock"), ("keyhole",)),
    "plug_in_charger": (("charger",), ("plug", "socket"), ("plug", "outlet"), ("plug", "strip")),
    "cover_blocks": (("cover", "block"), ("lid", "block")),
    "swap_blocks": (("swap", "block"), ("exchange", "block"), ("switch", "block")),
    "stack_bowls": (("stack", "bowl"), ("bowl", "stack"), ("bowls",)),
    "hang_mugs": (("hang", "mug"), ("mug", "rack"), ("mug", "hook")),
    "fill_pen_holder": (("pen", "holder"), ("pens", "holder"), ("penholder",)),
    "put_bottles_into_dustbin": (
        ("bottle", "dustbin"),
        ("bottle", "trash"),
        ("bottle", "bin"),
        ("bottles", "dustbin"),
    ),
}


def match_task_name(raw_str: str) -> Optional[str]:
    """Resolve raw task identifier or natural-language instruction to canonical RoboDojo task name."""
    if not raw_str:
        return None
    low = raw_str.strip().lower()
    sp = low.replace("_", " ")
    for known in sorted(ALL_KNOWN_TASKS, key=len, reverse=True):
        k_lo = known.lower()
        k_sp = k_lo.replace("_", " ")
        if re.search(r"(?<![a-z0-9_])" + re.escape(k_lo) + r"(?![a-z0-9_])", low):
            return known
        if re.search(r"\b" + re.escape(k_sp) + r"\b", sp):
            return known
    for task_name, rule_groups in TASK_KEYWORD_RULES.items():
        for keywords in rule_groups:
            if all(kw in sp for kw in keywords):
                return task_name
    return None


def decode_hdf5_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode RoboDojo HDF5 JPEG bytes safely respecting XPL-RGB1 COM marker.

    If `XPolicyLab.utils.process_data.decode_image_bit` is available in the runtime
    environment, delegates directly to it. Otherwise follows the official XPolicyLab
    PIL specification: checks `Image.info.get("comment") == b"XPL-RGB1"` and swaps
    BGR->RGB only when the marker is absent (legacy BGR-encoded JPEG).
    """
    try:
        from XPolicyLab.utils.process_data import decode_image_bit  # type: ignore

        return np.asarray(decode_image_bit(raw_bytes), dtype=np.uint8)
    except ImportError:
        pass

    if isinstance(raw_bytes, (np.ndarray, np.void)):
        buf = raw_bytes.tobytes()
    else:
        buf = bytes(raw_bytes)
    with Image.open(io.BytesIO(buf)) as im:
        comment = im.info.get("comment", b"")
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if comment != b"XPL-RGB1":
        arr = arr[..., ::-1].copy()
    return arr


def resolve_task_list(task_subset: str | Sequence[str]) -> Optional[List[str]]:
    if isinstance(task_subset, (list, tuple)):
        return list(task_subset)
    if task_subset == "subset8":
        return list(DIAGNOSTIC_8_TASKS)
    if task_subset == "demo":
        return None  # Include whatever tasks exist in the demo bundle
    if task_subset == "full34":
        return GEN_TASKS + MEMORY_TASKS + PRECISION_TASKS + LONG_HORIZON_TASKS
    return None


def _img_to_tensor(arr: np.ndarray, target_hw: Tuple[int, int]) -> torch.Tensor:
    t = torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).float() / 255.0
    if t.shape[-2:] != target_hw:
        t = F.interpolate(t.unsqueeze(0), size=target_hw, mode="bilinear", align_corners=False)[0]
    return t


def _sample_history_indices(t: int, stride: int, max_frames: int) -> List[int]:
    """Sample sparse history keyframes anchored at t=0 and latest keyframe within max_frames."""
    max_f = max(1, int(max_frames))
    raw = list(range(0, max(0, int(t)) + 1, max(1, int(stride))))
    if not raw:
        return [0]
    if len(raw) <= max_f:
        return raw
    sel = np.linspace(0, len(raw) - 1, max_f).round().astype(int)
    out: List[int] = []
    for pos in sel:
        val = raw[int(pos)]
        if not out or out[-1] != val:
            out.append(val)
    return out


def _group_frame_clusters(
    sorted_indices: Sequence[int],
    max_gap: int = 45,
) -> List[Tuple[int, int]]:
    """Group sorted frame indices into (cluster_start, cluster_end) ranges within max_gap."""
    if not sorted_indices:
        return []
    clusters: List[Tuple[int, int]] = []
    c_start = int(sorted_indices[0])
    c_end = c_start
    for raw_idx in sorted_indices[1:]:
        idx = int(raw_idx)
        if idx - c_end <= max_gap:
            c_end = idx
        else:
            clusters.append((c_start, c_end))
            c_start = idx
            c_end = idx
    clusters.append((c_start, c_end))
    return clusters


def _decode_clusters_from_container(
    container: Any,
    stream: Any,
    unique_sorted: Sequence[int],
    fps_fallback: float,
    max_gap: int = 45,
    seek_threshold: int = 45,
) -> Dict[int, np.ndarray]:
    """Decode requested frame indices using per-cluster backward keyframe seeking with huge-GOP guard."""
    if not unique_sorted:
        return {}

    avg_rate = getattr(stream, "average_rate", None)
    fps_val = float(avg_rate) if avg_rate else fps_fallback
    time_base = getattr(stream, "time_base", None)
    target_set = set(int(i) for i in unique_sorted)
    max_target = int(unique_sorted[-1])
    clusters = _group_frame_clusters(unique_sorted, max_gap=max_gap)

    result: Dict[int, np.ndarray] = {}
    last_decoded_idx = -1
    allow_seek = bool(time_base is not None and fps_val > 0)
    frame_iter = None

    try:
        for c_start, c_end in clusters:
            cluster_targets = [
                int(i) for i in unique_sorted if c_start <= int(i) <= c_end and int(i) not in result
            ]
            if not cluster_targets:
                continue

            need_seek = (
                allow_seek
                and (c_start > 30)
                and (last_decoded_idx < 0 or (c_start - last_decoded_idx) > seek_threshold)
            )
            if need_seek:
                seek_frame = max(0, c_start - 2)
                target_pts = int(round((seek_frame / fps_val) / float(time_base)))
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                frame_iter = container.decode(video=0)
            elif frame_iter is None:
                frame_iter = container.decode(video=0)

            first_after_seek = need_seek
            for frame in frame_iter:
                if frame.pts is not None and time_base is not None and fps_val > 0:
                    f_idx = int(round(float(frame.pts * time_base) * fps_val))
                else:
                    f_idx = last_decoded_idx + 1

                if first_after_seek:
                    first_after_seek = False
                    if last_decoded_idx >= 0 and f_idx <= last_decoded_idx:
                        allow_seek = False

                last_decoded_idx = max(last_decoded_idx, f_idx)
                if f_idx in target_set and f_idx not in result:
                    result[f_idx] = frame.to_ndarray(format="rgb24")

                if len(result) == len(target_set):
                    return result

                if allow_seek:
                    if all(t in result for t in cluster_targets) or f_idx > c_end + 2:
                        break
                else:
                    if f_idx > max_target + 2:
                        break

            if not allow_seek:
                break
    except Exception:
        result.clear()

    if len(result) < len(target_set):
        container.seek(0)
        for f_idx, frame in enumerate(container.decode(video=0)):
            if f_idx in target_set and f_idx not in result:
                result[f_idx] = frame.to_ndarray(format="rgb24")
                if len(result) == len(target_set):
                    break
            if f_idx > max_target + 2:
                break

    return result


class SyntheticRoboDojoDataset(Dataset):
    """Deterministic synthetic dual-arm ARX X5 trajectories for CPU/GPU tests & profiling."""

    def __init__(
        self,
        cfg: BiCycleWAMConfig,
        num_episodes: int = 12,
        episode_len: int = 64,
        tasks: Optional[Sequence[str]] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.fps = 25.0
        self.tasks = list(tasks or DIAGNOSTIC_8_TASKS)
        self.episodes: List[Dict[str, Any]] = []
        self.index_map: List[Tuple[int, int]] = []

        rng = np.random.default_rng(seed)
        h_img, w_img = cfg.vision.image_size

        for ep_idx in range(num_episodes):
            task_name = self.tasks[ep_idx % len(self.tasks)]
            t_grid = np.linspace(0.0, 1.0, episode_len, dtype=np.float32)

            # Smooth sinusoidal 14-DoF bimanual motion + distinct grasp/insert phases
            freq = rng.uniform(1.0, 2.5, size=(1, 14)).astype(np.float32)
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, 14)).astype(np.float32)
            states = 0.6 * np.sin(2.0 * np.pi * t_grid[:, None] * freq + phase)

            # Gripper transitions at 30% (grasp) and 75% (release/seat)
            g_left = np.where((t_grid > 0.30) & (t_grid < 0.78), 0.1, 0.9).astype(np.float32)
            g_right = np.where((t_grid > 0.35) & (t_grid < 0.80), 0.1, 0.9).astype(np.float32)
            states[:, 6] = g_left
            states[:, 13] = g_right

            # RoboDojo convention: action[t] = state[t + 1], final frame padded
            actions = np.concatenate([states[1:], states[-1:]], axis=0).astype(np.float32)

            _, event_end_idx, progress = segment_episode_events(states, actions)

            # Generate compact synthetic RGB textures tied to joint phase + task color
            base_color = rng.uniform(0.2, 0.8, size=(3,)).astype(np.float32)
            frames = {}
            for cam in cfg.vision.camera_names:
                cam_seed = rng.uniform(0.0, 1.0, size=(3,)).astype(np.float32)
                imgs = np.zeros((episode_len, h_img, w_img, 3), dtype=np.uint8)
                for t in range(episode_len):
                    grad = np.linspace(0.0, 1.0, w_img, dtype=np.float32)[None, :, None]
                    val = np.clip(0.35 * base_color + 0.35 * cam_seed + 0.30 * t_grid[t] * grad, 0.0, 1.0)
                    imgs[t] = (val * 255.0).astype(np.uint8)
                frames[cam] = imgs

            self.episodes.append(
                {
                    "task_name": task_name,
                    "instruction": TASK_DEFAULT_INSTRUCTIONS.get(task_name, f"Perform {task_name.replace('_', ' ')}."),
                    "states": states,
                    "actions": actions,
                    "frames": frames,
                    "event_end_idx": event_end_idx,
                    "progress": progress,
                }
            )
            for t in range(0, episode_len - 2, 2):
                self.index_map.append((ep_idx, t))

        self.normalizer = ActionStateNormalizer(cfg.dit.state_dim, cfg.dit.action_dim).fit(
            [e["states"] for e in self.episodes],
            [e["actions"] for e in self.episodes],
        )

    def __len__(self) -> int:
        return len(self.index_map)

    def _slice_chunk(self, arr: np.ndarray, start: int, length: int) -> np.ndarray:
        t_len = arr.shape[0]
        idx = np.clip(np.arange(start, start + length), 0, t_len - 1)
        return arr[idx]

    def _slice_history_actions(self, actions: np.ndarray, curr_t: int, hist_len: int) -> np.ndarray:
        start = curr_t - hist_len
        out = np.zeros((hist_len, actions.shape[1]), dtype=np.float32)
        for i in range(hist_len):
            src = start + i
            if src >= 0:
                out[i] = actions[min(src, actions.shape[0] - 1)]
        return out

    def __getitem__(self, item: int) -> Dict[str, Any]:
        ep_idx, t = self.index_map[item]
        ep = self.episodes[ep_idx]
        t_len = ep["states"].shape[0]
        t_mid = min(t + self.cfg.dit.near_delta, t_len - 1)
        t_far = min(t + self.cfg.dit.far_delta, t_len - 1)
        t_ev = int(ep["event_end_idx"][t])

        img_hw = tuple(self.cfg.vision.image_size)
        vlm_hw = tuple(self.cfg.vlm.vlm_image_size)

        def _pack_views(frame_idx: int) -> Dict[str, torch.Tensor]:
            return {
                cam: _img_to_tensor(ep["frames"][cam][frame_idx], img_hw)
                for cam in self.cfg.vision.camera_names
            }

        # Sparse timestamped cam_head history at history_fps (anchored at t=0)
        stride = max(1, int(round(self.fps / max(0.1, self.cfg.vlm.history_fps))))
        hist_indices = _sample_history_indices(t, stride, self.cfg.vlm.max_history_frames)
        hist_frames = torch.stack(
            [_img_to_tensor(ep["frames"]["cam_head"][i], vlm_hw) for i in hist_indices], dim=0
        )
        hist_ts = torch.tensor([float(i) / self.fps for i in hist_indices], dtype=torch.float32)

        state_norm = self.normalizer.normalize_state(ep["states"][t])
        act_curr = self.normalizer.normalize_action(
            self._slice_chunk(ep["actions"], t, self.cfg.dit.action_horizon)
        )
        act_mid = self.normalizer.normalize_action(
            self._slice_chunk(ep["actions"], t_mid, self.cfg.dit.action_horizon)
        )
        act_hist = self.normalizer.normalize_action(
            self._slice_history_actions(ep["actions"], t, self.cfg.dit.action_history_len)
        )

        is_precision = ep["task_name"] in PRECISION_TASKS
        sample_weight = self.cfg.train.precision_task_weight if is_precision else 1.0

        return {
            "curr_images": _pack_views(t),
            "mid_images": _pack_views(t_mid),
            "far_images": _pack_views(t_far),
            "event_images": _pack_views(t_ev),
            "history_frames": hist_frames,
            "history_timestamps": hist_ts,
            "state": torch.from_numpy(state_norm),
            "action_curr": torch.from_numpy(act_curr),
            "action_mid": torch.from_numpy(act_mid),
            "hist_actions": torch.from_numpy(act_hist),
            "progress": torch.tensor(float(ep["progress"][t]), dtype=torch.float32),
            "instruction": ep["instruction"],
            "task_name": ep["task_name"],
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),
        }


class RoboDojoDataset(Dataset):
    """Dataset loader supporting RoboDojo HDF5 and RoboDojo LeRobot v2.1 exports."""

    def __init__(
        self,
        cfg: BiCycleWAMConfig,
        data_root: str | Path,
        normalizer: Optional[ActionStateNormalizer] = None,
        clean_stationary: bool = True,
        split: str = "train",
        val_ratio: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.data_root = Path(data_root)
        self.clean_stationary = clean_stationary
        self.fps = 25.0
        self.allowed_tasks = set(resolve_task_list(cfg.task_subset) or [])
        self.episodes: List[Dict[str, Any]] = []
        self.index_map: List[Tuple[int, int]] = []

        self._discover_episodes(split=split, val_ratio=val_ratio, seed=seed)

        if not self.episodes:
            raise FileNotFoundError(
                f"No RoboDojo episodes found under '{self.data_root}' for task_subset='{cfg.task_subset}'."
            )

        if normalizer is not None:
            self.normalizer = normalizer
        else:
            self.normalizer = ActionStateNormalizer(cfg.dit.state_dim, cfg.dit.action_dim).fit(
                [e["states"] for e in self.episodes],
                [e["actions"] for e in self.episodes],
            )

    def _discover_episodes(self, split: str, val_ratio: float, seed: int) -> None:
        hdf5_files = sorted(self.data_root.rglob("*.hdf5"))
        if hdf5_files:
            self._index_hdf5_files(hdf5_files, split, val_ratio, seed)
            return

        parquet_files = sorted(self.data_root.rglob("*.parquet"))
        parquet_files = [p for p in parquet_files if "data" in p.parts]
        if parquet_files:
            self._index_lerobot_files(parquet_files, split, val_ratio, seed)

    def _keep_task(self, task_name: str) -> bool:
        if not self.allowed_tasks:
            return True
        return task_name in self.allowed_tasks

    def _split_indices(self, n: int, split: str, val_ratio: float, seed: int) -> set:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * val_ratio))) if n > 1 else 0
        if split == "val":
            return set(perm[:n_val].tolist())
        return set(perm[n_val:].tolist()) if n_val > 0 else set(range(n))

    def _index_hdf5_files(self, files: List[Path], split: str, val_ratio: float, seed: int) -> None:
        filtered: List[Tuple[str, Path]] = []
        for fpath in files:
            # Layout: <root>/<task_name>/<embodiment>/data/episode_XXXX.hdf5
            parts = fpath.parts
            task_name = parts[-4] if len(parts) >= 4 else fpath.parent.name
            if self._keep_task(task_name):
                filtered.append((task_name, fpath))

        keep_set = self._split_indices(len(filtered), split, val_ratio, seed)
        for idx, (task_name, fpath) in enumerate(filtered):
            if idx not in keep_set:
                continue
            with h5py.File(fpath, "r") as hf:
                st = hf["state"]
                states = np.concatenate(
                    [
                        np.asarray(st["left_arm_joint_states"], dtype=np.float32),
                        np.asarray(st["left_ee_joint_states"], dtype=np.float32),
                        np.asarray(st["right_arm_joint_states"], dtype=np.float32),
                        np.asarray(st["right_ee_joint_states"], dtype=np.float32),
                    ],
                    axis=-1,
                )
                ac = hf["action"]
                actions = np.concatenate(
                    [
                        np.asarray(ac["left_arm_joint_states"], dtype=np.float32),
                        np.asarray(ac["left_ee_joint_states"], dtype=np.float32),
                        np.asarray(ac["right_arm_joint_states"], dtype=np.float32),
                        np.asarray(ac["right_ee_joint_states"], dtype=np.float32),
                    ],
                    axis=-1,
                )
                raw_instr = hf.get("instruction", None)
                if raw_instr is not None:
                    val = raw_instr[()]
                    instr = val.decode("utf-8") if isinstance(val, bytes) else str(val)
                else:
                    instr = TASK_DEFAULT_INSTRUCTIONS.get(task_name, task_name.replace("_", " "))

            active_idx = (
                find_active_indices(states, actions) if self.clean_stationary else np.arange(len(states))
            )
            states_c = states[active_idx]
            actions_c = actions[active_idx]
            _, event_end_idx, progress = segment_episode_events(states_c, actions_c)

            ep_idx = len(self.episodes)
            self.episodes.append(
                {
                    "format": "hdf5",
                    "path": fpath,
                    "task_name": task_name,
                    "instruction": instr,
                    "active_idx": active_idx,
                    "states": states_c,
                    "actions": actions_c,
                    "event_end_idx": event_end_idx,
                    "progress": progress,
                }
            )
            for t in range(len(states_c)):
                self.index_map.append((ep_idx, t))

    def _index_lerobot_files(self, files: List[Path], split: str, val_ratio: float, seed: int) -> None:
        import pyarrow.parquet as pq

        def _find_lerobot_root(pq_path: Path) -> Path:
            for parent in pq_path.parents:
                if (parent / "meta").is_dir():
                    return parent
            root_dir = pq_path.parent.parent
            return root_dir.parent if root_dir.name == "data" else root_dir

        meta_cache: Dict[Path, Tuple[Dict[int, str], Dict[int, Dict[str, Any]]]] = {}
        mp4_index_cache: Dict[Path, Dict[str, List[Path]]] = {}

        def _get_meta(lr_root: Path) -> Tuple[Dict[int, str], Dict[int, Dict[str, Any]]]:
            if lr_root in meta_cache:
                return meta_cache[lr_root]
            tasks_map: Dict[int, str] = {}
            eps_map: Dict[int, Dict[str, Any]] = {}
            t_file = lr_root / "meta" / "tasks.jsonl"
            if t_file.exists():
                with t_file.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            if "task_index" in rec and "task" in rec:
                                tasks_map[int(rec["task_index"])] = str(rec["task"])
            e_file = lr_root / "meta" / "episodes.jsonl"
            if e_file.exists():
                with e_file.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            if "episode_index" in rec:
                                eps_map[int(rec["episode_index"])] = rec
            meta_cache[lr_root] = (tasks_map, eps_map)
            return tasks_map, eps_map

        def _get_mp4_index(lr_root: Path) -> Dict[str, List[Path]]:
            if lr_root in mp4_index_cache:
                return mp4_index_cache[lr_root]
            idx_map: Dict[str, List[Path]] = {}
            for mp4 in lr_root.rglob("*.mp4"):
                idx_map.setdefault(mp4.stem, []).append(mp4)
            mp4_index_cache[lr_root] = idx_map
            return idx_map

        def _infer_task_name(raw_str: str) -> str:
            matched = match_task_name(raw_str)
            return matched if matched is not None else (raw_str.strip() or "unknown")

        filtered: List[Tuple[str, str, Path, Path, Any]] = []
        for fpath in files:
            lr_root = _find_lerobot_root(fpath)
            tasks_map, eps_map = _get_meta(lr_root)
            table = pq.read_table(fpath)
            df = table.to_pandas()

            ep_idx_val = None
            if "episode_index" in df.columns:
                ep_idx_val = int(df["episode_index"].iloc[0])
            elif fpath.stem.startswith("episode_"):
                try:
                    ep_idx_val = int(fpath.stem.split("_")[-1])
                except ValueError:
                    ep_idx_val = None

            raw_task_str = ""
            for part in reversed(fpath.parts):
                if part in ALL_KNOWN_TASKS:
                    raw_task_str = part
                    break
            if not raw_task_str and "task" in df.columns:
                raw_task_str = str(df["task"].iloc[0])
            if not raw_task_str and "task_index" in df.columns:
                raw_task_str = tasks_map.get(int(df["task_index"].iloc[0]), "")
            if not raw_task_str and ep_idx_val is not None and ep_idx_val in eps_map:
                ep_tasks = eps_map[ep_idx_val].get("tasks", [])
                if ep_tasks:
                    first_t = ep_tasks[0]
                    raw_task_str = (
                        tasks_map.get(int(first_t), str(first_t))
                        if isinstance(first_t, int)
                        else str(first_t)
                    )

            task_name = _infer_task_name(raw_task_str)
            if not self._keep_task(task_name):
                continue

            if "language_instruction" in df.columns:
                instr = str(df["language_instruction"].iloc[0])
            elif raw_task_str and raw_task_str != task_name:
                instr = raw_task_str
            else:
                instr = TASK_DEFAULT_INSTRUCTIONS.get(task_name, task_name.replace("_", " "))

            filtered.append((task_name, instr, lr_root, fpath, df))

        keep_set = self._split_indices(len(filtered), split, val_ratio, seed)
        cam_aliases = {
            "cam_head": ("cam_head", "cam_high"),
            "cam_left_wrist": ("cam_left_wrist",),
            "cam_right_wrist": ("cam_right_wrist",),
        }

        for idx, (task_name, instr, lr_root, fpath, df) in enumerate(filtered):
            if idx not in keep_set:
                continue
            states = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
            actions = np.stack(df["action"].to_numpy()).astype(np.float32)

            active_idx = (
                find_active_indices(states, actions) if self.clean_stationary else np.arange(len(states))
            )
            states_c = states[active_idx]
            actions_c = actions[active_idx]
            _, event_end_idx, progress = segment_episode_events(states_c, actions_c)

            ep_idx = len(self.episodes)
            ep_stem = fpath.stem
            mp4_candidates = _get_mp4_index(lr_root).get(ep_stem, [])
            video_paths: Dict[str, Optional[Path]] = {}
            for cam in self.cfg.vision.camera_names:
                chosen_path: Optional[Path] = None
                for alias in cam_aliases.get(cam, (cam,)):
                    for cand in mp4_candidates:
                        if alias in cand.as_posix():
                            chosen_path = cand
                            break
                    if chosen_path is not None:
                        break
                video_paths[cam] = chosen_path

            self.episodes.append(
                {
                    "format": "lerobot",
                    "path": fpath,
                    "video_paths": video_paths,
                    "task_name": task_name,
                    "instruction": instr,
                    "active_idx": active_idx,
                    "states": states_c,
                    "actions": actions_c,
                    "event_end_idx": event_end_idx,
                    "progress": progress,
                }
            )
            for t in range(len(states_c)):
                self.index_map.append((ep_idx, t))

    def _load_video_frames(
        self,
        ep: Dict[str, Any],
        indices_by_cam: Dict[str, Sequence[int]] | Sequence[int],
    ) -> Dict[str, Dict[int, np.ndarray]]:
        if not isinstance(indices_by_cam, dict):
            indices_by_cam = {cam: indices_by_cam for cam in self.cfg.vision.camera_names}

        out: Dict[str, Dict[int, np.ndarray]] = {cam: {} for cam in self.cfg.vision.camera_names}

        if ep["format"] == "hdf5":
            with h5py.File(ep["path"], "r") as hf:
                for cam in self.cfg.vision.camera_names:
                    unique_sorted = sorted(set(int(i) for i in indices_by_cam.get(cam, ())))
                    ds = hf["vision"][cam]["colors"]
                    for idx in unique_sorted:
                        clamped_idx = min(max(0, idx), len(ds) - 1)
                        out[cam][idx] = decode_hdf5_image_bytes(ds[clamped_idx])
            return out

        import av

        for cam in self.cfg.vision.camera_names:
            unique_sorted = sorted(set(int(i) for i in indices_by_cam.get(cam, ())))
            if not unique_sorted:
                continue
            vpath = ep["video_paths"].get(cam)
            if vpath is None or not Path(vpath).exists():
                h, w = self.cfg.vision.image_size
                for idx in unique_sorted:
                    out[cam][idx] = np.zeros((h, w, 3), dtype=np.uint8)
                continue

            with av.open(str(vpath)) as container:
                stream = container.streams.video[0]
                out[cam] = _decode_clusters_from_container(
                    container=container,
                    stream=stream,
                    unique_sorted=unique_sorted,
                    fps_fallback=self.fps,
                )
        return out

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        ep_idx, t = self.index_map[item]
        ep = self.episodes[ep_idx]
        t_len = ep["states"].shape[0]
        t_mid = min(t + self.cfg.dit.near_delta, t_len - 1)
        t_far = min(t + self.cfg.dit.far_delta, t_len - 1)
        t_ev = int(ep["event_end_idx"][t])

        stride = max(1, int(round(self.fps / max(0.1, self.cfg.vlm.history_fps))))
        hist_cleaned = _sample_history_indices(t, stride, self.cfg.vlm.max_history_frames)

        active_idx = ep["active_idx"]
        core_cleaned = {t, t_mid, t_far, t_ev}
        head_cleaned = set(hist_cleaned) | core_cleaned
        indices_by_cam = {
            cam: [int(active_idx[i]) for i in sorted(head_cleaned if cam == "cam_head" else core_cleaned)]
            for cam in self.cfg.vision.camera_names
        }
        decoded = self._load_video_frames(ep, indices_by_cam)

        img_hw = tuple(self.cfg.vision.image_size)
        vlm_hw = tuple(self.cfg.vlm.vlm_image_size)

        def _get_decoded_frame(cam: str, raw_i: int, fallback_hw: Tuple[int, int]) -> np.ndarray:
            cam_map = decoded[cam]
            if raw_i in cam_map:
                return cam_map[raw_i]
            if cam_map:
                nearest = min(cam_map.keys(), key=lambda k: abs(k - raw_i))
                return cam_map[nearest]
            return np.zeros((fallback_hw[0], fallback_hw[1], 3), dtype=np.uint8)

        def _pack_views(cleaned_idx: int) -> Dict[str, torch.Tensor]:
            raw_i = int(active_idx[cleaned_idx])
            return {
                cam: _img_to_tensor(_get_decoded_frame(cam, raw_i, img_hw), img_hw)
                for cam in self.cfg.vision.camera_names
            }

        hist_frames = torch.stack(
            [
                _img_to_tensor(_get_decoded_frame("cam_head", int(active_idx[i]), vlm_hw), vlm_hw)
                for i in hist_cleaned
            ],
            dim=0,
        )
        hist_ts = torch.tensor(
            [float(active_idx[i]) / self.fps for i in hist_cleaned], dtype=torch.float32
        )

        act_arr = ep["actions"]
        h_chunk = self.cfg.dit.action_horizon
        idx_curr = np.clip(np.arange(t, t + h_chunk), 0, t_len - 1)
        idx_mid = np.clip(np.arange(t_mid, t_mid + h_chunk), 0, t_len - 1)

        l_hist = self.cfg.dit.action_history_len
        hist_act = np.zeros((l_hist, act_arr.shape[1]), dtype=np.float32)
        for i in range(l_hist):
            src = t - l_hist + i
            if src >= 0:
                hist_act[i] = act_arr[min(src, t_len - 1)]

        is_precision = ep["task_name"] in PRECISION_TASKS
        sample_weight = self.cfg.train.precision_task_weight if is_precision else 1.0

        return {
            "curr_images": _pack_views(t),
            "mid_images": _pack_views(t_mid),
            "far_images": _pack_views(t_far),
            "event_images": _pack_views(t_ev),
            "history_frames": hist_frames,
            "history_timestamps": hist_ts,
            "state": torch.from_numpy(self.normalizer.normalize_state(ep["states"][t])),
            "action_curr": torch.from_numpy(self.normalizer.normalize_action(act_arr[idx_curr])),
            "action_mid": torch.from_numpy(self.normalizer.normalize_action(act_arr[idx_mid])),
            "hist_actions": torch.from_numpy(self.normalizer.normalize_action(hist_act)),
            "progress": torch.tensor(float(ep["progress"][t]), dtype=torch.float32),
            "instruction": ep["instruction"],
            "task_name": ep["task_name"],
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),
        }


def collate_robodojo_batch(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length head-history RoboDojo samples into a clean batch dict."""
    cam_names = list(samples[0]["curr_images"].keys())
    max_hist = max(s["history_frames"].shape[0] for s in samples)
    bsz = len(samples)
    _, c, h_v, w_v = samples[0]["history_frames"].shape

    hist_frames = torch.zeros(bsz, max_hist, c, h_v, w_v, dtype=torch.float32)
    hist_ts = torch.zeros(bsz, max_hist, dtype=torch.float32)
    hist_lens: List[int] = []
    for b, s in enumerate(samples):
        n = s["history_frames"].shape[0]
        hist_lens.append(n)
        hist_frames[b, :n] = s["history_frames"]
        hist_ts[b, :n] = s["history_timestamps"]

    def _stack_cam_group(key: str) -> Dict[str, torch.Tensor]:
        return {cam: torch.stack([s[key][cam] for s in samples], dim=0) for cam in cam_names}

    return {
        "curr_images": _stack_cam_group("curr_images"),
        "mid_images": _stack_cam_group("mid_images"),
        "far_images": _stack_cam_group("far_images"),
        "event_images": _stack_cam_group("event_images"),
        "history_frames": hist_frames,
        "history_timestamps": hist_ts,
        "history_lengths": torch.tensor(hist_lens, dtype=torch.long),
        "state": torch.stack([s["state"] for s in samples], dim=0),
        "action_curr": torch.stack([s["action_curr"] for s in samples], dim=0),
        "action_mid": torch.stack([s["action_mid"] for s in samples], dim=0),
        "hist_actions": torch.stack([s["hist_actions"] for s in samples], dim=0),
        "progress": torch.stack([s["progress"] for s in samples], dim=0),
        "instruction": [s["instruction"] for s in samples],
        "task_name": [s["task_name"] for s in samples],
        "sample_weight": torch.stack([s["sample_weight"] for s in samples], dim=0),
    }
