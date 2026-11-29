"""ForceBench's task-trained π₀ reference policy with WeightSmith-editable weights."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from weightsmith.physvla._openpi import CheckpointPolicy, OpenPIWorker, serve_openpi

EDITABLE = r"^(state_proj|action_out_proj)/"


class Pi0(OpenPIWorker):
    """Use the released π₀ policy and its task normalization in a separate runtime."""

    def __init__(
        self,
        *,
        task: str,
        python: str,
        forcebench_checkout: str,
        checkpoint: str,
        norm_file: str,
        editable: str = EDITABLE,
        cuda_visible_devices: str | None = None,
        timeout_s: float = 900,
    ):
        if timeout_s <= 0:
            raise ValueError("Pi0 timeout must be positive")
        runtime = Path(forcebench_checkout).resolve() / "baselines" / "pi0"
        if not (runtime / "openpi" / "src" / "openpi").is_dir() or not (runtime / "pi0_coribench").is_dir():
            raise ValueError(f"ForceBench Pi0 runtime missing from {runtime}")
        super().__init__(
            "weightsmith.physvla.pi0", "Pi0", python, timeout_s, cuda_visible_devices,
            (runtime, Path(checkpoint).resolve(), Path(norm_file).resolve(), editable, task),
        )


class _Pi0(CheckpointPolicy):
    def __init__(self, runtime: Path, checkpoint: Path, norm_file: Path, editable: str, task: str):
        sys.path[:0] = [
            str(runtime / part) for part in ("openpi/src", "openpi/packages/openpi-client/src", "pi0_coribench")
        ]
        from openpi.models.pi0_config import Pi0Config
        from pi0_config import Data

        super().__init__(checkpoint, norm_file, editable, f"{task}:pi0")
        config = Pi0Config(pi05=False, discrete_state_input=False, action_dim=32, action_horizon=50)
        self.configure_policy(config, Data().create(checkpoint / "assets", config))

    def infer(self, observation: dict, instruction: str) -> np.ndarray:
        actions = super().infer(observation, instruction)
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError("Pi0 must return finite absolute TCP actions with shape (50, 7)")
        return actions


if __name__ == "__main__":
    serve_openpi(_Pi0)
