"""Automatic event-joint segmentation for long-horizon subgoals and progress targets."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def segment_episode_events(
    states: np.ndarray,
    actions: Optional[np.ndarray] = None,
    visual_embeddings: Optional[np.ndarray] = None,
    gripper_indices: Sequence[int] = (6, 13),
    gripper_thresh: float = 0.04,
    vel_low_quantile: float = 0.15,
    vis_cosine_thresh: float = 0.08,
    min_gap: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect semantically meaningful event joints (grasp/release, contact pauses, visual shifts).

    Args:
        states: [T, D] robot joint states.
        actions: Optional [T, D] action sequence.
        visual_embeddings: Optional [T, D_v] visual frame embeddings.
        gripper_indices: Indices of left/right grippers.
        gripper_thresh: Threshold for gripper change event.
        vel_low_quantile: Quantile threshold for kinematic pause/inflection boundaries.
        vis_cosine_thresh: Cosine distance threshold across short visual window.
        min_gap: Minimum frames between consecutive event boundaries.

    Returns:
        event_boundaries: Sorted 1D array of boundary indices (always includes T-1).
        event_end_idx: [T] array mapping each frame t to its next event boundary >= t.
        progress: [T] float32 array in [0, 1] giving progress within the active event segment.
    """
    t_len = int(states.shape[0])
    if t_len <= 1:
        return (
            np.array([0], dtype=np.int64),
            np.zeros(max(1, t_len), dtype=np.int64),
            np.ones(max(1, t_len), dtype=np.float32),
        )

    gripper_cands = set()
    secondary_cands = set()

    # 1. Gripper transitions (strongest event-joint signal)
    for gi in gripper_indices:
        if 0 <= gi < states.shape[1]:
            g = states[:, gi]
            g_diff = np.abs(np.diff(g))
            for idx in np.flatnonzero(g_diff > gripper_thresh):
                gripper_cands.add(int(idx + 1))

    # 2. Kinematic velocity inflection valleys / plateau entries
    arm_mask = np.ones(states.shape[1], dtype=bool)
    for gi in gripper_indices:
        if 0 <= gi < states.shape[1]:
            arm_mask[gi] = False

    vel = np.linalg.norm(np.diff(states[:, arm_mask], axis=0), axis=-1)
    if actions is not None and actions.shape == states.shape:
        act_vel = np.linalg.norm(actions[:-1, arm_mask] - states[:-1, arm_mask], axis=-1)
        vel = 0.5 * (vel + act_vel)

    if vel.size >= 4:
        low_thr = float(np.quantile(vel, vel_low_quantile))
        for t in range(1, len(vel) - 1):
            is_strict_valley = vel[t] <= low_thr and (vel[t] < vel[t - 1] or vel[t] < vel[t + 1])
            if is_strict_valley:
                secondary_cands.add(int(t + 1))

    # 3. Optional visual embedding cosine shifts
    if visual_embeddings is not None and visual_embeddings.shape[0] == t_len and t_len > 4:
        norms = np.linalg.norm(visual_embeddings, axis=-1, keepdims=True) + 1e-8
        v_norm = visual_embeddings / norms
        cos_jump = 1.0 - np.sum(v_norm[2:] * v_norm[:-2], axis=-1)
        for idx in np.flatnonzero(cos_jump > vis_cosine_thresh):
            secondary_cands.add(int(idx + 2))

    # Select primary gripper events first, then add non-conflicting secondary events
    selected: list[int] = []
    min_end_margin = max(2, min_gap // 2)
    for c in sorted(c for c in gripper_cands if 0 < c < t_len - 1):
        if (not selected or c - selected[-1] >= min_gap) and (t_len - 1 - c) >= min_end_margin:
            selected.append(c)

    for c in sorted(c for c in secondary_cands if 0 < c < t_len - 1):
        if (t_len - 1 - c) < min_end_margin:
            continue
        if all(abs(c - s) >= min_gap for s in selected):
            selected.append(c)

    selected.sort()
    boundaries = selected + [t_len - 1]
    event_boundaries = np.array(boundaries, dtype=np.int64)

    event_end_idx = np.zeros(t_len, dtype=np.int64)
    progress = np.zeros(t_len, dtype=np.float32)

    seg_start = 0
    b_ptr = 0
    for t in range(t_len):
        while b_ptr < len(event_boundaries) - 1 and t > int(event_boundaries[b_ptr]):
            seg_start = int(event_boundaries[b_ptr])
            b_ptr += 1
        seg_end = int(event_boundaries[b_ptr])
        event_end_idx[t] = seg_end
        denom = max(1, seg_end - seg_start)
        progress[t] = float(np.clip((t - seg_start) / denom, 0.0, 1.0))

    return event_boundaries, event_end_idx, progress
