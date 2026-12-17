"""Tests for data pipeline, HDF5 XPL-RGB1 decoding, event segmentation, training & eval CLI."""

import io
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, PngImagePlugin

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data import (
    ActionStateNormalizer,
    RoboDojoDataset,
    decode_hdf5_image_bytes,
    find_active_indices,
    segment_episode_events,
)
from bicycle_wam.training.train import run_training
from scripts.eval_offline import evaluate_checkpoint


def _encode_jpeg_bytes(rgb_arr: np.ndarray, with_xpl_marker: bool) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(rgb_arr, mode="RGB")
    if with_xpl_marker:
        im.save(buf, format="JPEG", quality=95, comment=b"XPL-RGB1")
    else:
        # Legacy RoboDojo format stores BGR bytes without comment marker
        bgr = rgb_arr[..., ::-1].copy()
        Image.fromarray(bgr, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_stationary_cleaner_and_event_segmenter():
    # Trajectory: 5 active steps, 20 stationary steps, gripper event at step 25, 10 active steps
    states = np.zeros((36, 14), dtype=np.float32)
    states[:6, 0] = np.linspace(0.0, 0.5, 6)
    states[6:25, 0] = 0.5
    states[25:, 6] = 1.0  # Gripper transition at 25
    states[25:, 1] = np.linspace(0.0, 0.6, 11)
    actions = np.concatenate([states[1:], states[-1:]], axis=0)

    active = find_active_indices(states, actions, min_keep_stride=15)
    assert len(active) < len(states)
    assert 0 in active and 35 in active and 25 in active

    bounds, end_idx, progress = segment_episode_events(states, actions, min_gap=4)
    assert 25 in bounds
    assert bounds[-1] == 35
    assert end_idx[10] == 25
    assert (progress >= 0.0).all() and (progress <= 1.0).all()


def test_normalizer_and_hdf5_xpl_rgb1_decoding(tmp_path: Path):
    # Test normalizer roundtrip
    norm = ActionStateNormalizer(state_dim=14, action_dim=14)
    s_data = [np.random.randn(20, 14).astype(np.float32)]
    a_data = [np.random.randn(20, 14).astype(np.float32)]
    norm.fit(s_data, a_data)
    stats_path = tmp_path / "stats.json"
    norm.save_json(stats_path)
    norm2 = ActionStateNormalizer.load_json(stats_path)
    sample = a_data[0][:5]
    # Unnormalized quantile reconstruction matches up to q01/q99 clipping at extremes
    mid = np.clip(sample, norm2.action_q01, norm2.action_q99)
    assert np.allclose(norm2.unnormalize_action(norm2.normalize_action(mid)), mid, atol=1e-4)

    # Test JPEG XPL-RGB1 vs legacy BGR decoding
    red_patch = np.zeros((32, 32, 3), dtype=np.uint8)
    red_patch[:, :, 0] = 240  # Strong red in RGB
    b_marked = _encode_jpeg_bytes(red_patch, with_xpl_marker=True)
    b_legacy = _encode_jpeg_bytes(red_patch, with_xpl_marker=False)

    dec_marked = decode_hdf5_image_bytes(b_marked)
    dec_legacy = decode_hdf5_image_bytes(b_legacy)
    assert dec_marked[..., 0].mean() > 200 and dec_marked[..., 2].mean() < 30
    assert dec_legacy[..., 0].mean() > 200 and dec_legacy[..., 2].mean() < 30

    # Create miniature RoboDojo HDF5 dataset directory
    ep_dir = tmp_path / "robodojo_hdf5" / "insert_key" / "arx_x5" / "data"
    ep_dir.mkdir(parents=True)
    t_len = 24
    states = np.linspace(0.0, 0.4, t_len, dtype=np.float32)[:, None].repeat(14, axis=1)
    actions = np.concatenate([states[1:], states[-1:]], axis=0)
    max_len = len(b_marked) + 16
    jpeg_arr = np.array([b_marked] * t_len, dtype=f"|S{max_len}")

    with h5py.File(ep_dir / "episode_0000000.hdf5", "w") as hf:
        hf.create_dataset("instruction", data=b"insert key into lock")
        g_st = hf.create_group("state")
        g_st.create_dataset("left_arm_joint_states", data=states[:, :6])
        g_st.create_dataset("left_ee_joint_states", data=states[:, 6:7])
        g_st.create_dataset("right_arm_joint_states", data=states[:, 7:13])
        g_st.create_dataset("right_ee_joint_states", data=states[:, 13:14])
        g_ac = hf.create_group("action")
        g_ac.create_dataset("left_arm_joint_states", data=actions[:, :6])
        g_ac.create_dataset("left_ee_joint_states", data=actions[:, 6:7])
        g_ac.create_dataset("right_arm_joint_states", data=actions[:, 7:13])
        g_ac.create_dataset("right_ee_joint_states", data=actions[:, 13:14])
        g_vis = hf.create_group("vision")
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            gc = g_vis.create_group(cam)
            gc.create_dataset("colors", data=jpeg_arr)

    cfg = BiCycleWAMConfig.tiny_test_config()
    cfg.task_subset = "subset8"
    ds = RoboDojoDataset(cfg, data_root=tmp_path / "robodojo_hdf5", split="train")
    assert len(ds) > 0
    item = ds[0]
    assert item["curr_images"]["cam_head"].shape == (3, 64, 64)
    # Red channel stays dominant through dataset decoding
    assert item["curr_images"]["cam_head"][0].mean() > 0.7


def test_end_to_end_training_eval_and_vram_smoke(tmp_path: Path):
    cfg1 = BiCycleWAMConfig.tiny_test_config()
    cfg1.train.stage = 1
    cfg1.train.total_steps = 2
    cfg1.train.save_every_steps = 2
    cfg1.train.eval_every_steps = 2

    out_s1 = tmp_path / "stage1"
    drive_bak = tmp_path / "gdrive"
    res1 = run_training(cfg1, output_dir=out_s1, drive_backup_dir=drive_bak, synthetic=True, device_str="cpu")
    assert res1["final_step"] == 2
    assert (drive_bak / "latest" / "model.pt").exists()

    # Stage 2 using init_from Stage 1
    cfg2 = BiCycleWAMConfig.tiny_test_config()
    cfg2.train.stage = 2
    cfg2.train.total_steps = 2
    cfg2.train.save_every_steps = 2
    cfg2.train.eval_every_steps = 2
    out_s2 = tmp_path / "stage2"
    res2 = run_training(
        cfg2, output_dir=out_s2, init_from_dir=out_s1 / "latest", synthetic=True, device_str="cpu"
    )
    assert res2["final_step"] == 2
    assert "val_cycle_cos" in res2["val_metrics"]

    # Offline evaluator
    eval_rep = evaluate_checkpoint(
        out_s2 / "latest", synthetic=True, max_samples=2, device_str="cpu", out_json=str(tmp_path / "eval.json")
    )
    assert "fast" in eval_rep["modes"] and "birrt" in eval_rep["modes"]
    assert (tmp_path / "eval.json").exists()

    # Profile VRAM CPU smoke
    proc = subprocess.run(
        [sys.executable, "scripts/profile_vram.py", "--cpu-smoke"],
        capture_output=True,
        text=True,
        check=True,
    )
    prof = json.loads(proc.stdout)
    assert prof["device"] == "cpu"
    assert prof["inference_fast_ms"] > 0


def test_lerobot_subset_selection_and_patterns(tmp_path: Path):
    from scripts.download_robodojo_subset import (
        build_episode_patterns,
        select_lerobot_episode_indices,
    )

    meta_dir = tmp_path / "data" / "RoboDojo_lerobot_v21_video" / "meta"
    meta_dir.mkdir(parents=True)
    with (meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"task_index": 0, "task": "insert_key: pick key and insert"}) + "\n")
        f.write(json.dumps({"task_index": 1, "task": "unrelated_task"}) + "\n")
    with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"episode_index": 0, "tasks": ["insert_key: pick key and insert"], "length": 100}) + "\n")
        f.write(json.dumps({"episode_index": 1, "tasks": ["unrelated_task"], "length": 80}) + "\n")
        f.write(json.dumps({"episode_index": 12, "tasks": ["cover_blocks"], "length": 120}) + "\n")

    matched = select_lerobot_episode_indices(meta_dir, ["insert_key", "cover_blocks"])
    assert matched == [0, 12]
    pats = build_episode_patterns(matched)
    assert "data/RoboDojo_lerobot_v21_video/data/*/episode_000000.parquet" in pats
    assert "data/RoboDojo_lerobot_v21_video/videos/*/*/episode_000012.mp4" in pats


def test_natural_language_task_matching_and_subset_selection(tmp_path: Path):
    from bicycle_wam.data import match_task_name
    from scripts.download_robodojo_subset import select_lerobot_episode_indices

    nl_cases = {
        "Pick up the key and insert it into the keyhole.": "insert_key",
        "Grasp the charger and plug it into the outlet.": "plug_in_charger",
        "Cover each colored block with its lid.": "cover_blocks",
        "Swap the positions of the two blocks on the desk.": "swap_blocks",
        "Stack the bowls neatly one inside another.": "stack_bowls",
        "Hang the mugs on the mug rack by their handles.": "hang_mugs",
        "Pick up every pen and place it upright into the pen holder.": "fill_pen_holder",
        "Place all plastic bottles into the dustbin.": "put_bottles_into_dustbin",
    }
    for instr, expected in nl_cases.items():
        assert match_task_name(instr) == expected

    meta_dir = tmp_path / "data" / "RoboDojo_lerobot_v21_video" / "meta"
    meta_dir.mkdir(parents=True)
    with (meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for idx, instr in enumerate(nl_cases.keys()):
            f.write(json.dumps({"task_index": idx, "task": instr}) + "\n")
        f.write(json.dumps({"task_index": 99, "task": "Fold the shirt on the table."}) + "\n")

    with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for idx, instr in enumerate(nl_cases.keys()):
            f.write(json.dumps({"episode_index": idx, "tasks": [instr], "length": 100}) + "\n")
        f.write(json.dumps({"episode_index": 99, "tasks": ["Fold the shirt on the table."], "length": 100}) + "\n")

    selected = select_lerobot_episode_indices(meta_dir, list(nl_cases.values()))
    assert selected == list(range(len(nl_cases)))


def test_history_subsampling_and_lengths_collate():
    from bicycle_wam.data.robodojo_dataset import (
        SyntheticRoboDojoDataset,
        _sample_history_indices,
        collate_robodojo_batch,
    )

    hist = _sample_history_indices(t=800, stride=25, max_frames=12)
    assert len(hist) == 12
    assert hist[0] == 0 and hist[-1] == 800
    assert hist == sorted(hist)

    cfg = BiCycleWAMConfig.tiny_test_config()
    ds = SyntheticRoboDojoDataset(cfg, num_episodes=2, episode_len=40, seed=0)
    s_short = ds[0]
    s_long = ds[len(ds) // 2 - 1]
    batch = collate_robodojo_batch([s_short, s_long])
    assert "history_lengths" in batch
    assert batch["history_lengths"].tolist() == [
        s_short["history_frames"].shape[0],
        s_long["history_frames"].shape[0],
    ]

