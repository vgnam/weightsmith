"""Single-environment ForceBench simulator adapter for PhysVLA."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from weightsmith.physvla._process import WorkerProcess, pack_array, pack_arrays, serve, unpack_array, unpack_arrays


class ForceBenchEnv:
    """Keep Kit's process shutdown separate from WeightSmith's result writer."""

    def __init__(self, *, task: str, device: str = "cuda:0", render_interval: int = 8000, timeout_s: float = 900):
        if timeout_s <= 0:
            raise ValueError("ForceBench timeout must be positive")
        self.worker = WorkerProcess("weightsmith.physvla.forcebench", sys.executable, "ForceBench", timeout_s)
        try:
            self.worker.call("open", task, device, render_interval)
        except BaseException:
            self.close()
            raise

    def reset(self, seed: int) -> None:
        self.worker.call("reset", seed)

    def observe(self, *, images: bool) -> dict[str, np.ndarray]:
        return unpack_arrays(self.worker.call("observe", images))

    def step(self, action: np.ndarray) -> None:
        self.worker.call("step", pack_array(action))

    def success(self) -> bool:
        return self.worker.call("success")

    def close(self) -> None:
        self.worker.close()


class _Simulator:
    def __init__(self, task: str, device: str, render_interval: int):
        from forcebench.policy_api import CANONICAL_ACTION_SPACE, WRENCH_SEMANTICS

        from weightsmith.physvla.rollouts import ACTION_SPACE, WRENCH_FRAME

        if (CANONICAL_ACTION_SPACE, WRENCH_SEMANTICS) != (ACTION_SPACE, WRENCH_FRAME):
            raise ValueError("ForceBench observation/action contract has changed")
        from isaaclab.app import AppLauncher

        self.app = AppLauncher(
            argparse.Namespace(headless=True, enable_cameras=True, device=device, fast_shutdown=True)
        ).app
        self.task = task
        self.device = device
        self.render_interval = render_interval
        self.env = None

    def reset(self, seed: int) -> None:
        if self.env is None:
            import torch
            from forcebench.env import ForceBenchEnv as Simulator
            from forcebench.env_cfg import ASSET_DIR, ForceBenchEnvCfg, configure_runtime
            from forcebench.registry import get_task_manifest, load_task

            self.task_runtime = load_task(self.task, ASSET_DIR)
            cfg = ForceBenchEnvCfg()
            cfg.seed = seed
            cfg.scene_profile = get_task_manifest(self.task).scene_profile
            configure_runtime(
                cfg, device=self.device, physics_rate_hz=60, solver_iterations=64, num_envs=1, env_spacing=6.0
            )
            cfg.sim.render_interval = cfg.decimation * self.render_interval
            cfg.num_rerenders_on_reset = 1
            self.env = Simulator(cfg=cfg, task_runtime=self.task_runtime, main_image_size=224, wrist_image_size=224)
            self.zero = torch.zeros((1, 7), dtype=torch.float32, device=self.env.device)
        env = self.env
        env.set_episode_seeds([seed])
        env.reset(seed=seed)
        env.restore_fixed_arm_pose(env.robot.data.joint_pos.torch[0, :7].clone())
        env.reset_cameras()
        for _ in range(3):
            env.sim.render()
        env.update_cameras()
        arm = getattr(self.task_runtime, "arm_after_franka_pregrasp", None)
        if callable(arm):
            arm(env, env.force_sensor_world[0].detach().clone(), 0)

    def observe(self, *, images: bool) -> dict[str, np.ndarray]:
        env = self.env
        result = {
            "state": env.policy_state[0].detach().cpu().numpy(),
            "wrench": env.force_sensor_joint_raw[0].detach().cpu().numpy(),
        }
        if images:
            env.update_cameras()
            result["main_image"] = env.table_rgb[0, ..., :3].detach().cpu().numpy()
            result["wrist_image"] = env.wrist_rgb[0, ..., :3].detach().cpu().numpy()
        return result

    def step(self, action: np.ndarray) -> None:
        self.env.set_cartesian_rpy_target(action[None, :6], (action[6:7] + 1.0) * 0.5)
        self.env.step(self.zero)

    def success(self) -> bool:
        return bool(self.task_runtime.evaluate_final_state_for(self.env, 0)["success"])

    def close(self) -> None:
        try:
            if self.env is not None:
                self.env.close()
        finally:
            self.app.close()


def _worker() -> None:
    simulator = None

    def handle(command, args):
        nonlocal simulator
        if command == "open":
            simulator = _Simulator(*args)
            return None
        if command == "observe":
            return pack_arrays(simulator.observe(images=args[0]))
        if command == "step":
            return simulator.step(unpack_array(args[0]))
        if command in ("reset", "success"):
            return getattr(simulator, command)(*args)
        raise ValueError(f"unknown worker command {command!r}")

    try:
        serve(handle)
    finally:
        if simulator is not None:
            simulator.close()


if __name__ == "__main__":
    _worker()
