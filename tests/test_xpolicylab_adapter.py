"""Contract tests for XPolicyLab adapter, shell scripts, and Colab notebooks."""

import subprocess
from pathlib import Path

import nbformat
import numpy as np
import yaml

from xpolicylab_adapter.BiCycle_LiLa_WAM import Model
from xpolicylab_adapter.BiCycle_LiLa_WAM.deploy import handle_rpc


def _make_readonly_obs(fill_rgb=(200, 50, 20), instr="insert key into lock"):
    obs = {
        "vision": {},
        "state": {
            "left_arm_joint_states": np.zeros(6, dtype=np.float32),
            "left_ee_joint_states": np.zeros(1, dtype=np.float32),
            "right_arm_joint_states": np.zeros(6, dtype=np.float32),
            "right_ee_joint_states": np.zeros(1, dtype=np.float32),
        },
        "instruction": instr,
        "extra_info": {"detailed_instruction": "Public task description."},
    }
    for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[..., 0] = fill_rgb[0]
        arr[..., 1] = fill_rgb[1]
        arr[..., 2] = fill_rgb[2]
        arr.flags.writeable = False  # Simulate msgpack read-only view!
        obs["vision"][cam] = {"color": arr}
    return obs


def test_xpolicylab_model_contract_and_readonly_rgb():
    with Path("xpolicylab_adapter/BiCycle_LiLa_WAM/deploy.yml").open("r", encoding="utf-8") as f:
        deploy_cfg = yaml.safe_load(f)
    assert deploy_cfg["policy_name"] == "BiCycle_LiLa_WAM"
    assert deploy_cfg["protocol"] == "ws"

    policy = Model({"device": "cpu", "use_birrt": True})
    policy.reset()

    obs = _make_readonly_obs(fill_rgb=(220, 40, 10))
    policy.update_obs(obs)

    # Confirm zero BGR/RGB channel swap inside planner image buffer
    head_t = policy.planner.buffers[0].latest_images["cam_head"]
    assert head_t[0].mean() > 0.8 and head_t[2].mean() < 0.1

    actions = policy.get_action()
    assert isinstance(actions, list) and len(actions) == policy.model.cfg.dit.execute_horizon
    expected_keys = {
        "left_arm_joint_states",
        "left_ee_joint_states",
        "right_arm_joint_states",
        "right_ee_joint_states",
    }
    assert set(actions[0].keys()) == expected_keys
    assert actions[0]["left_arm_joint_states"].shape == (6,)
    assert actions[0]["left_ee_joint_states"].shape == (1,)

    # Batch interface + RPC handler
    policy.update_obs_batch([_make_readonly_obs(), _make_readonly_obs()])
    batch_acts = policy.get_action_batch([0, 1])
    assert len(batch_acts) == 2
    assert len(batch_acts[0]) == policy.model.cfg.dit.execute_horizon

    assert handle_rpc(policy, {"method": "HELLO"})["status"] == "ok"
    assert handle_rpc(policy, {"method": "reset"})["status"] == "ok"
    assert handle_rpc(policy, {"method": "update_obs", "obs": _make_readonly_obs()})["status"] == "ok"
    assert handle_rpc(policy, {"method": "get_action"})["status"] == "ok"


def test_shell_scripts_and_notebooks_valid():
    sh_files = sorted(Path("xpolicylab_adapter/BiCycle_LiLa_WAM").glob("*.sh"))
    assert len(sh_files) == 4
    for sh in sh_files:
        subprocess.run(["bash", "-n", str(sh)], check=True)

    nb_files = sorted(Path("notebooks").glob("*.ipynb"))
    assert len(nb_files) == 3
    for nbp in nb_files:
        nb = nbformat.read(nbp, as_version=4)
        nbformat.validate(nb)
