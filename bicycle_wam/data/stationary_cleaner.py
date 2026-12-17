"""Stationary frame filtering borrowed from LiLa-WAM for cleaner motion supervision."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def find_active_indices(
    states: np.ndarray,
    actions: Optional[np.ndarray] = None,
    joint_vel_thresh: float = 1e-3,
    gripper_thresh: float = 0.02,
    gripper_indices: Sequence[int] = (6, 13),
    min_keep_stride: int = 12,
) -> np.ndarray:
    """Identify non-stationary frame indices while preserving episode boundaries and gripper events.

    Args:
        states: Trajectory joint states [T, D].
        actions: Optional target actions [T, D].
        joint_vel_thresh: Minimum L2 joint movement to consider frame active.
        gripper_thresh: Minimum gripper state change to force retention.
        gripper_indices: Indices of left/right gripper dimensions (default 6 and 13 for ARX X5).
        min_keep_stride: Always retain at least one frame every `min_keep_stride` steps so
            long-horizon temporal anchoring is never lost.

    Returns:
        Sorted integer array of retained frame indices.
    """
    t_len = int(states.shape[0])
    if t_len <= 2:
        return np.arange(t_len, dtype=np.int64)

    arm_mask = np.ones(states.shape[1], dtype=bool)
    for gi in gripper_indices:
        if 0 <= gi < states.shape[1]:
            arm_mask[gi] = False

    deltas = np.linalg.norm(np.diff(states[:, arm_mask], axis=0), axis=-1)
    if actions is not None and actions.shape == states.shape:
        act_deltas = np.linalg.norm(actions[:-1, arm_mask] - states[:-1, arm_mask], axis=-1)
        deltas = np.maximum(deltas, act_deltas)

    active = np.zeros(t_len, dtype=bool)
    active[0] = True
    active[-1] = True
    active[1:] |= deltas > joint_vel_thresh

    for gi in gripper_indices:
        if 0 <= gi < states.shape[1]:
            g_diff = np.abs(np.diff(states[:, gi]))
            active[1:] |= g_diff > gripper_thresh

    # Periodic heartbeat frames so stationary memory waiting phases stay represented
    if min_keep_stride > 0:
        active[::min_keep_stride] = True

    return np.flatnonzero(active).astype(np.int64)
