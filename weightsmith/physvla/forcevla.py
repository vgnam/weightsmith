"""Checkpoint-backed ForceVLA adapter using the archived ForceBench OpenPI runtime."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from weightsmith.physvla._openpi import CheckpointPolicy, OpenPIWorker, serve_openpi

EDITABLE = r"^(force_in_proj|action_out_proj)/"
SNAPSHOTS = ("base", "stove_sep14", "stovepress_sep13")


class ForceVLA(OpenPIWorker):
    """Run the archived force-conditioned model in its own Python environment."""

    def __init__(
        self,
        *,
        task: str,
        python: str,
        forcebench_checkout: str,
        checkpoint: str,
        norm_file: str,
        source_snapshot: str = "base",
        editable: str = EDITABLE,
        cuda_visible_devices: str | None = None,
        timeout_s: float = 900,
    ):
        if source_snapshot not in SNAPSHOTS or timeout_s <= 0:
            raise ValueError("invalid ForceVLA snapshot or timeout")
        runtime = Path(forcebench_checkout).resolve() / "baselines" / "forcevla" / f"runtime_{source_snapshot}"
        if not (runtime / "src" / "openpi").is_dir():
            raise ValueError(f"ForceVLA OpenPI runtime missing from {runtime}")
        super().__init__(
            "weightsmith.physvla.forcevla", "ForceVLA", python, timeout_s, cuda_visible_devices,
            (runtime, Path(checkpoint).resolve(), Path(norm_file).resolve(), editable, task),
        )


class _ForceVLA(CheckpointPolicy):
    def __init__(self, runtime: Path, checkpoint: Path, norm_file: Path, editable: str, task: str):
        sys.path[:0] = [str(runtime / part) for part in ("src", "packages/openpi-client/src", "flaxformer")]
        from openpi.models import pi0_force
        from openpi.training.config import LeRobotForcevlaDataConfig

        super().__init__(checkpoint, norm_file, editable, f"{task}:{runtime.name}")
        config = pi0_force.Pi0_GuidanceConfig(proprio_dim=7, force_dim=6)
        data = LeRobotForcevlaDataConfig(
            action_sequence_keys=("actions",),
            autobio_format=True,
            real_action_dim=7,
            proprio_dim=7,
            force_dim=6,
            has_wrist_image_2=False,
            wrap_rpy_action_deltas=True,
        ).create(checkpoint / "assets", config)
        self.force_input = data.data_transforms.inputs[0]
        self.configure_policy(config, data)

    def _policy_input(self, observation: dict, instruction: str) -> dict:
        return {**super()._policy_input(observation, instruction), "eef_wrench": observation["wrench"]}

    def activations(self, observation: dict) -> dict:
        kernel = self.active_params.get(("force_in_proj", "kernel"))
        bias = self.active_params.get(("force_in_proj", "bias"))
        if kernel is None or bias is None:
            return {}
        data = self.normalize(self.force_input(self._policy_input(observation, "")))
        force = data["state"][7:13]
        projection = force.astype(np.float32) @ kernel.astype(np.float32) + bias.astype(np.float32)
        return {
            "force_in_proj": {
                "mean": float(projection.mean()),
                "std": float(projection.std()),
                "l2": float(np.linalg.norm(projection)),
            }
        }


if __name__ == "__main__":
    serve_openpi(_ForceVLA)
