"""Export decoder-free StormDeployPolicy to ONNX and verify ONNXRuntime parity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import onnxruntime as ort
import torch
import yaml

from rl_training.algorithms.train_storm import build_storm_config
from rl_training.common.schema import DEPTH_GRID_SIZE, STATE_DIM, TOTAL_ACTION_DIM
from rl_training.world_model.storm import (
    StormActorCritic,
    StormConfig,
    StormDeployPolicy,
    StormWorldModel,
    load_storm_checkpoint,
)


def export_storm_onnx(
    output_path: Path,
    checkpoint_path: Path | None = None,
    config_path: Path | None = None,
) -> float:
    """Export StormDeployPolicy to static-shape ONNX and return max_abs_diff."""
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        storm_cfg = StormConfig.from_dict(ckpt["storm_config"])
        wm = StormWorldModel(storm_cfg)
        ac = StormActorCritic(storm_cfg)
        load_storm_checkpoint(wm, ac, ckpt)
    elif config_path is not None:
        raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        storm_cfg = build_storm_config(raw_cfg)
        wm = StormWorldModel(storm_cfg)
        ac = StormActorCritic(storm_cfg)
    else:
        raise ValueError("Provide either an existing --checkpoint or --config.")

    deploy = StormDeployPolicy(wm, ac).eval().cpu()

    state = torch.randn(1, storm_cfg.state_dim, dtype=torch.float32)
    prev_action = torch.zeros(1, TOTAL_ACTION_DIM, dtype=torch.float32)
    token_history = torch.zeros(1, storm_cfg.context_len, storm_cfg.d_model, dtype=torch.float32)
    prev_prior_logits = torch.zeros(1, storm_cfg.stoch_dims, storm_cfg.stoch_classes, dtype=torch.float32)

    if storm_cfg.use_depth_cnn:
        depth_grid = torch.rand(1, 1, DEPTH_GRID_SIZE, DEPTH_GRID_SIZE, dtype=torch.float32)
        inputs = (state, prev_action, token_history, prev_prior_logits, depth_grid)
        input_names = ["state", "prev_action", "token_history", "prev_prior_logits", "depth_grid"]
    else:
        inputs = (state, prev_action, token_history, prev_prior_logits)
        input_names = ["state", "prev_action", "token_history", "prev_prior_logits"]

    with torch.no_grad():
        pt_action, pt_hist, pt_prior, pt_surprise = deploy(*inputs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        deploy,
        inputs,
        output_path.as_posix(),
        input_names=input_names,
        output_names=["raw_action", "next_token_history", "next_prior_logits", "wm_surprise"],
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(output_path.as_posix(), providers=["CPUExecutionProvider"])
    feed = {
        "state": state.numpy(),
        "prev_action": prev_action.numpy(),
        "token_history": token_history.numpy(),
        "prev_prior_logits": prev_prior_logits.numpy(),
    }
    if storm_cfg.use_depth_cnn:
        feed["depth_grid"] = depth_grid.numpy()

    ort_action, ort_hist, ort_prior, ort_surprise = sess.run(None, feed)
    max_diff = max(
        float(np.max(np.abs(pt_action.numpy() - ort_action))),
        float(np.max(np.abs(pt_hist.numpy() - ort_hist))),
        float(np.max(np.abs(pt_prior.numpy() - ort_prior))),
        float(np.max(np.abs(pt_surprise.numpy() - ort_surprise))),
    )
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNXRuntime parity check failed: max_abs_diff={max_diff:.3e}")

    print(
        f"[Export] Exported decoder-free STORM policy to {output_path} "
        f"(use_depth_cnn={storm_cfg.use_depth_cnn}, max_abs_diff={max_diff:.2e})"
    )
    return max_diff


def main() -> int:
    parser = argparse.ArgumentParser(description="Export STORM policy to ONNX for Jetson Orin")
    parser.add_argument("--config", type=Path, default=Path("configs/dev_1660.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/storm_policy.onnx"))
    args = parser.parse_args()
    export_storm_onnx(args.output, checkpoint_path=args.checkpoint, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
