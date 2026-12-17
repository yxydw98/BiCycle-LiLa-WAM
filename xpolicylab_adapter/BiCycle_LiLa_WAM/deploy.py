"""Policy server & XPolicyLab WebSocket deployment entrypoint for BiCycle_LiLa_WAM."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Dict

import yaml

from xpolicylab_adapter.BiCycle_LiLa_WAM.model import Model


def load_deploy_cfg(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def handle_rpc(policy: Model, req: Dict[str, Any]) -> Dict[str, Any]:
    """Handle one RPC payload (supports reset, update_obs, update_obs_batch, get_action, get_action_batch)."""
    method = req.get("method")
    if method == "HELLO":
        return {"status": "ok", "policy_name": policy.model_cfg.get("policy_name", "BiCycle_LiLa_WAM")}
    if method == "reset":
        policy.reset()
        return {"status": "ok"}
    if method == "update_obs":
        policy.update_obs(req["obs"])
        return {"status": "ok"}
    if method == "update_obs_batch":
        policy.update_obs_batch(req["obs_list"])
        return {"status": "ok"}
    if method == "get_action":
        actions = policy.get_action()
        return {"status": "ok", "actions": actions}
    if method == "get_action_batch":
        actions_batch = policy.get_action_batch(req.get("env_idx_list"))
        return {"status": "ok", "actions_batch": actions_batch}
    raise ValueError(f"Unknown RPC method: {method}")


async def serve_websocket(policy: Model, host: str, port: int) -> None:
    import msgpack
    import msgpack_numpy as m
    import websockets

    m.patch()

    async def _handler(websocket):
        async for raw_msg in websocket:
            if isinstance(raw_msg, (bytes, bytearray)):
                req = msgpack.unpackb(raw_msg, raw=False)
                resp = handle_rpc(policy, req)
                await websocket.send(msgpack.packb(resp, use_bin_type=True))
            else:
                req = json.loads(raw_msg)
                resp = handle_rpc(policy, req)
                await websocket.send(json.dumps(resp))

    print(f"[BiCycle_LiLa_WAM] WebSocket server listening on ws://{host}:{port}")
    async with websockets.serve(_handler, host, port, max_size=64 * 1024 * 1024):
        await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start BiCycle_LiLa_WAM WebSocket policy server.")
    parser.add_argument("--deploy-yml", type=str, default="deploy.yml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    cfg = load_deploy_cfg(args.deploy_yml)
    if args.checkpoint:
        cfg["checkpoint_path"] = args.checkpoint
    host = args.host or cfg.get("host", "127.0.0.1")
    port = int(args.port or cfg.get("port", 9999))

    # If running inside XPolicyLab repo, prefer XPolicyLab's official server runner if available
    try:
        from XPolicyLab.client_server.policy_server import start_policy_server  # type: ignore

        policy = Model(cfg)
        start_policy_server(policy, host=host, port=port, deploy_cfg=cfg)
        return
    except ImportError:
        pass

    policy = Model(cfg)
    asyncio.run(serve_websocket(policy, host=host, port=port))


if __name__ == "__main__":
    main()
