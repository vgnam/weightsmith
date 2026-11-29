"""Run policies and probes against the same 15 Hz observation and action interface."""

from __future__ import annotations

import base64
import time
import zlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

ACTION_SPACE = "world_tcp_xyz_rpy_gripper_open_minus1_plus1"
WRENCH_FRAME = "panda_hand_joint_parent_on_child_fx_fy_fz_tx_ty_tz"
CONTROL_HZ = 15
Observation = dict[str, np.ndarray]
Policy = Callable[[Observation, list[dict]], np.ndarray]


class Environment(Protocol):
    def reset(self, seed: int) -> None: ...
    def observe(self, *, images: bool) -> Observation: ...
    def step(self, action: np.ndarray) -> None: ...
    def success(self) -> bool: ...
    def close(self) -> None: ...


class Model(Protocol):
    identity: str
    total_parameters: int
    weights: Mapping[str, np.ndarray]

    def policy(self, weights: Mapping[str, np.ndarray], instruction: str, seed: int) -> Policy: ...
    def close(self) -> None: ...


@dataclass
class InteractionBudget:
    limit: int | None
    episodes: int = 0
    steps: int = 0

    def fits(self, steps: int) -> bool:
        return self.limit is None or self.steps + steps <= self.limit

    def begin(self, max_steps: int) -> None:
        if not self.fits(max_steps):
            raise InteractionBudgetExhausted
        self.episodes += 1

    def step(self, env: Environment, action: np.ndarray) -> None:
        self.steps += 1  # an attempted step may consume simulator interaction even if it raises
        env.step(action)


class InteractionBudgetExhausted(RuntimeError):
    """Insufficient budget to start an episode."""


def _obs(env: Environment, images: bool) -> Observation:
    original = env.observe(images=images)
    observation = {key: np.array(original[key], dtype=np.float32, copy=True) for key in ("state", "wrench")}
    for key, shape in (("state", (7,)), ("wrench", (6,))):
        if observation[key].shape != shape or not np.isfinite(observation[key]).all():
            raise ValueError(f"invalid {key} observation")
    if images:
        for key in ("main_image", "wrist_image"):
            image = np.asarray(original[key])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{key} must be an HxWx3 uint8 RGB array")
            observation[key] = image.copy()
    return observation


def public_observation(observation: Observation) -> dict:
    result = {key: observation[key].tolist() for key in ("state", "wrench")}
    for key in ("main_image", "wrist_image"):
        if key in observation:
            image = observation[key]
            result[key] = {
                "shape": list(image.shape),
                "rgb8_zlib_base64": base64.b64encode(zlib.compress(image.tobytes())).decode("ascii"),
            }
    return result


def _actions(value: object, max_chunk: int | None) -> np.ndarray:
    actions = np.asarray(value, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions):
        raise ValueError("expected a nonempty chunk of absolute 7D actions")
    if max_chunk is not None and len(actions) > max_chunk:
        raise ValueError(f"expected at most {max_chunk} actions")
    if not np.isfinite(actions).all():
        raise ValueError("actions must be finite")
    return actions


def _canonical(action: np.ndarray, state: np.ndarray) -> np.ndarray:
    # Match the ForceBench evaluator's Cartesian workspace and shortest-path RPY convention.
    result = action.copy()
    result[:3] = np.clip(result[:3], [0.30, -0.35, -0.01], [0.80, 0.35, 0.55])
    result[3:6] = state[3:6] + (result[3:6] - state[3:6] + np.pi) % (2 * np.pi) - np.pi
    result[6] = np.clip(result[6], -1.0, 1.0)
    return result


@dataclass
class Rollouts:
    env: Environment
    budget: InteractionBudget
    horizon: int
    execute_chunk: int
    settle: int
    max_force: float
    max_torque: float

    def exceeded(self, wrench: np.ndarray) -> bool:
        return bool(np.linalg.norm(wrench[:3]) > self.max_force or np.linalg.norm(wrench[3:]) > self.max_torque)

    def run(self, seed: int, policy: Policy, *, evidence: bool = False, reference: bool = False) -> dict:
        self.budget.begin(self.horizon + self.settle)
        self.env.reset(seed)
        queue: deque[np.ndarray] = deque()
        history: list[dict] = []
        keyframes = []
        activations = []
        capture = getattr(policy, "activations", None) if evidence else None
        violations = 0
        inference = []
        stopped_by_force = False
        for tick in range(self.horizon):
            obs = _obs(self.env, images=not queue)
            if reference and self.exceeded(obs["wrench"]):
                violations += 1
                stopped_by_force = True
                break
            if not queue:
                started = time.perf_counter()
                chunk = _actions(policy(obs, history[-32:]), self.execute_chunk if reference else None)
                inference.append(time.perf_counter() - started)
                queue.extend(chunk[: self.execute_chunk])
                if evidence and not keyframes:
                    keyframes.append({"tick": tick, **public_observation(obs)})
                if capture is not None and len(activations) < 4:
                    values = capture(obs)
                    if values:
                        activations.append({"tick": tick, "tensors": values})
            action = _canonical(queue.popleft(), obs["state"])
            self.budget.step(self.env, action)
            violations += self.exceeded(obs["wrench"])
            history.append(
                {
                    "tick": tick,
                    "state": obs["state"].tolist(),
                    "wrench": obs["wrench"].tolist(),
                    "action": action.tolist(),
                }
            )
        if not stopped_by_force:
            obs = _obs(self.env, images=False)
            hold = _canonical(obs["state"], obs["state"])
            for _ in range(self.settle):
                violations += self.exceeded(obs["wrench"])
                self.budget.step(self.env, hold)
                obs = _obs(self.env, images=False)
            violations += self.exceeded(obs["wrench"])
        result = {
            "steps": len(history),
            "force_violations": violations,
            "mean_inference_s": float(np.mean(inference)) if inference else None,
            "success": not stopped_by_force and bool(self.env.success()),
        }
        if evidence:
            result["trajectory"] = history
            result["keyframes"] = keyframes
            if activations:
                result["activations"] = activations
        return result

    def probe(self, seed: int, primitive: str, approach: Sequence, delta: np.ndarray, steps: int) -> dict:
        self.budget.begin(len(approach) + steps)
        self.env.reset(seed)
        trace = []
        for tick in range(len(approach) + steps):
            obs = _obs(self.env, images=False)
            if self.exceeded(obs["wrench"]):
                break
            action = obs["state"].copy()
            if tick < len(approach):
                action = approach[tick]
            else:
                action[:6] += delta
            action = _canonical(action, obs["state"])
            self.budget.step(self.env, action)
            after = _obs(self.env, images=False)
            trace.append(
                {
                    "tick": tick,
                    "phase": "approach" if tick < len(approach) else primitive,
                    "state": obs["state"].tolist(),
                    "wrench": obs["wrench"].tolist(),
                    "action": action.tolist(),
                    "next_state": after["state"].tolist(),
                    "next_wrench": after["wrench"].tolist(),
                }
            )
            if self.exceeded(after["wrench"]):
                break
        return {"primitive": primitive, "steps_requested": steps, "trajectory": trace}
