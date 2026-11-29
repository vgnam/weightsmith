"""Adapt and freeze a WeightSmith edit, then evaluate it in a separate invocation."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from weightsmith import edits, stats
from weightsmith.physvla.agents import AgentCommand, PythonSandbox, SandboxFailure, TokenBudgetExhausted
from weightsmith.physvla.rollouts import (
    ACTION_SPACE,
    CONTROL_HZ,
    WRENCH_FRAME,
    InteractionBudget,
    InteractionBudgetExhausted,
    Rollouts,
    _actions,
    public_observation,
)

BASELINE_MODES = ("baseline", "forcevla")
MODES = (*BASELINE_MODES, "vanilla", "passive", "physics", "cap", "full")
PRIMITIVES = ("lift", "rotate", "press", "pull")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _seeds(value: object, label: str, *, required: bool = True) -> list[int]:
    if not isinstance(value, list) or (required and not value):
        raise ValueError(f"{label} must be a {'nonempty ' if required else ''}list of seeds")
    if any(type(seed) is not int or seed < 0 for seed in value) or len(value) != len(set(value)):
        raise ValueError(f"{label} must contain unique, nonnegative integer seeds")
    return value


def _disjoint(**splits: list[int]) -> None:
    assigned: dict[int, str] = {}
    for label, seeds in splits.items():
        for seed in seeds:
            if seed in assigned:
                raise ValueError(f"seed {seed} occurs in both {assigned[seed]} and {label}")
            assigned[seed] = label


def _positive(value: object, label: str, *, integer: bool = False, allow_zero: bool = False) -> None:
    types = (int,) if integer else (int, float)
    if type(value) not in types or not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"invalid {label}: {value!r}")


@dataclass
class Config:
    task: str
    instruction: str
    environment: dict
    model: dict
    adaptation: list[int]
    validation: list[int]
    retention_validation: list[int]
    interaction_budget: int
    patch_attempts: int
    token_budget: int
    max_force_n: float
    max_torque_nm: float
    max_changed_fraction: float
    max_abs_delta: float
    agent_command: list[str] | None = None
    mode: str = "full"
    horizon: int = 1500
    execute_chunk: int = 50
    settle: int = 8
    min_gain: float = 0.0
    max_retention_drop: float = 0.0
    max_force_violations: int = 0
    max_probes: int = 2
    max_probe_steps: int = 20
    probe_xyz_step_m: float = 0.005
    probe_rpy_step_rad: float = 0.03
    agent_timeout_s: float = 300.0
    python_timeout_s: float = 30.0
    sandbox_image: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task, str) or not self.task or not isinstance(self.instruction, str):
            raise ValueError("specify a task and instruction")
        if not self.instruction.strip() or self.mode not in MODES:
            raise ValueError(f"supply an instruction and choose a mode from {MODES}")
        for field in ("environment", "model"):
            spec = getattr(self, field)
            if not isinstance(spec, dict) or not isinstance(spec.get("factory"), str) or ":" not in spec["factory"]:
                raise ValueError(f"{field}.factory must be module:callable")
            if not isinstance(spec.get("options", {}), dict):
                raise ValueError(f"{field}.options must be an object")
        if self.sandbox_image is not None and (
            not isinstance(self.sandbox_image, str) or not self.sandbox_image or self.sandbox_image.startswith("-")
        ):
            raise ValueError("sandbox_image must be a local Docker image name")
        groups = self.development_splits()
        for label, values in groups.items():
            _seeds(values, label)
        _disjoint(**groups)
        for field in ("horizon", "execute_chunk", "interaction_budget", "max_probes", "max_probe_steps"):
            _positive(getattr(self, field), field, integer=True)
        for field in ("patch_attempts", "token_budget", "settle", "max_force_violations"):
            _positive(getattr(self, field), field, integer=True, allow_zero=True)
        for field in (
            "max_force_n",
            "max_torque_nm",
            "max_abs_delta",
            "agent_timeout_s",
            "python_timeout_s",
            "probe_xyz_step_m",
            "probe_rpy_step_rad",
        ):
            _positive(getattr(self, field), field)
        for field in ("min_gain", "max_retention_drop", "max_changed_fraction"):
            value = getattr(self, field)
            _positive(value, field, allow_zero=field != "max_changed_fraction")
            if value > 1:
                raise ValueError(f"{field} cannot exceed 1")
        if self.mode not in BASELINE_MODES:
            if (
                not isinstance(self.agent_command, list)
                or not self.agent_command
                or any(not isinstance(arg, str) or not arg for arg in self.agent_command)
            ):
                raise ValueError("set agent_command to an executable and arguments")
            if not self.token_budget or not self.patch_attempts:
                raise ValueError("adaptation requires positive token_budget and patch_attempts")
            needed = self.episode_cost * (len(self.validation) + len(self.retention_validation))
            if self.interaction_budget < needed:
                raise ValueError(f"interaction_budget must cover the {needed} baseline validation steps")

    @property
    def episode_cost(self) -> int:
        return self.horizon + self.settle

    def development_splits(self) -> dict[str, list[int]]:
        return {
            "adaptation": self.adaptation,
            "validation": self.validation,
            "retention_validation": self.retention_validation,
        }


def load_config(path: Path) -> Config:
    return Config(**read_json(path))


def _runtime(spec: dict, *, task: str):
    module, name = spec["factory"].split(":", 1)
    return getattr(importlib.import_module(module), name)(task=task, **spec.get("options", {}))


def _rollouts(config: Config, stack: ExitStack, budget: InteractionBudget) -> Rollouts:
    env = _runtime(config.environment, task=config.task)
    stack.callback(env.close)
    return Rollouts(
        env, budget, config.horizon, config.execute_chunk, config.settle, config.max_force_n, config.max_torque_nm
    )


def _weight_arrays(model) -> dict[str, np.ndarray]:
    weights = {key: np.array(value, dtype=np.float32, copy=True) for key, value in model.weights.items()}
    for name, values in weights.items():
        if not np.isfinite(values).all() or not np.array_equal(values, edits.bf16_round(values)):
            raise ValueError(f"{name} must hold finite, exact BF16 values for WeightSmith edits")
    if not isinstance(model.identity, str) or not model.identity or type(model.total_parameters) is not int:
        raise ValueError("model must report a checkpoint identity and parameter count")
    if model.total_parameters <= 0 or model.total_parameters < sum(x.size for x in weights.values()):
        raise ValueError("incorrect total_parameters for the selected tensors")
    return weights


def _manifest(model, weights: Mapping[str, np.ndarray]) -> dict:
    return {
        "checkpoint": model.identity,
        "total_parameters": model.total_parameters,
        "tensor_sha256": {name: edits.tensor_sha256(values) for name, values in sorted(weights.items())},
    }


def _arms(engine: Rollouts, config: Config, model, weights: Mapping[str, np.ndarray], seeds: list[int]) -> dict:
    return {str(seed): engine.run(seed, model.policy(weights, config.instruction, seed)) for seed in seeds}


def _success_rate(arm: dict) -> float:
    return sum(episode["success"] for episode in arm.values()) / len(arm)


def _accept(config: Config, candidate: dict, incumbent: dict, retention: dict, baseline_retention: dict) -> dict:
    gain = _success_rate(candidate) - _success_rate(incumbent)
    drop = _success_rate(baseline_retention) - _success_rate(retention)
    violations = sum(row["force_violations"] for arm in (candidate, retention) for row in arm.values())
    accepted = gain > 0 and gain + 1e-12 >= config.min_gain and drop <= config.max_retention_drop + 1e-12
    return {
        "accepted": accepted and violations <= config.max_force_violations,
        "gain": gain,
        "retention_drop": drop,
        "force_violations": violations,
    }


def _run_probes(config: Config, engine: Rollouts, seed: int, plans: object) -> list[dict]:
    if not isinstance(plans, list) or not 1 <= len(plans) <= config.max_probes:
        raise ValueError(f"probe agent must return 1..{config.max_probes} plans")
    results = []
    for plan in plans:
        steps = plan["steps"]
        primitive = plan["primitive"]
        if primitive not in PRIMITIVES or type(steps) is not int or not 1 <= steps <= config.max_probe_steps:
            raise ValueError("invalid probe primitive or step count")
        approach = plan.get("approach", [])
        if not isinstance(approach, list) or len(approach) + steps > config.horizon:
            raise ValueError("probe approach and measurement must fit the episode horizon")
        if approach:
            approach = _actions(approach, config.horizon - steps)
        delta = np.asarray(plan["delta"], dtype=np.float32)
        if (
            delta.shape != (6,)
            or not np.isfinite(delta).all()
            or not np.any(delta)
            or np.linalg.norm(delta[:3]) > config.probe_xyz_step_m + 1e-9
            or np.linalg.norm(delta[3:]) > config.probe_rpy_step_rad + 1e-9
            or (primitive == "rotate" and not np.any(delta[3:]))
            or (primitive != "rotate" and (np.any(delta[3:]) or not np.any(delta[:3])))
        ):
            raise ValueError("probe delta exceeds the translation/rotation limit or violates the primitive")
        results.append(engine.probe(seed, primitive, approach, delta, steps))
    return results


def _source(response: dict) -> str:
    source = response.get("source")
    if not isinstance(source, str) or not source.strip() or len(source) > 40_000:
        raise ValueError("agent must return nonempty Python source of at most 40000 characters")
    return source


def _guide(config: Config, engine: Rollouts, agent, sandbox, seed: int, context: dict, record: dict) -> None:
    physics = None
    if config.mode in ("physics", "full"):
        plan = agent(
            "probe",
            {
                **context,
                "primitives": PRIMITIVES,
                "max_probes": config.max_probes,
                "max_probe_steps": config.max_probe_steps,
                "probe_xyz_step_m": config.probe_xyz_step_m,
                "probe_rpy_step_rad": config.probe_rpy_step_rad,
            },
        )
        record["probe_plan"] = plan
        context["probes"] = _run_probes(config, engine, seed, plan["probes"])
        if not any(tick["phase"] == probe["primitive"] for probe in context["probes"] for tick in probe["trajectory"]):
            raise SandboxFailure("no probe reached its measurement phase")
    if config.mode in ("passive", "physics", "full"):
        physics = agent("physics", context)
        if not isinstance(physics.get("measurements"), list):
            raise ValueError("physics report must contain a measurements list")
        context["physics"] = physics
    if config.mode in ("cap", "full"):
        source = _source(agent("cap", context))
        record["cap_source"] = source

        # A policy sees measured inputs from its own rollout and only its previous executed actions.
        def policy(observation, history):
            tick = history[-1]["tick"] + 1 if history else 0
            request = {
                "observation": {"tick": tick, **public_observation(observation)},
                "history": history,
                "instruction": config.instruction,
                "physics": physics,
            }
            return sandbox.policy(source, request)

        reference = engine.run(seed, policy, evidence=True, reference=True)
        record["reference"] = reference
        if not reference["success"] or reference["force_violations"]:
            raise SandboxFailure("CaP reference failed the task or exceeded the wrench limits")
        context["cap"] = {"source": source, "reference": _observed(reference)}


def _observed(rollout: dict) -> dict:
    return {key: value for key, value in rollout.items() if key != "success"}


def _append(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")


def adapt(config: Config, out: Path) -> dict:
    """Freeze the last accepted candidate. Failed or rejected candidates never become incumbents."""
    audit = out / "audit.jsonl"
    budget = InteractionBudget(config.interaction_budget)
    config_id = _digest(asdict(config))
    agent = None
    sandbox = None
    baseline = config.mode in BASELINE_MODES
    if not baseline:
        agent = AgentCommand(config.agent_command, config.token_budget, config.agent_timeout_s)
        sandbox = PythonSandbox(config.python_timeout_s, image=config.sandbox_image)
        sandbox.check()
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        engine = None if baseline else _rollouts(config, stack, budget)
        model = _runtime(config.model, task=config.task)
        stack.callback(model.close)
        base = _weight_arrays(model)
        if not baseline and not base:
            raise ValueError("the model adapter did not export any editable tensors")
        identity = _manifest(model, base)
        _append(audit, {"stage": "start", "configuration": asdict(config), "model": identity})
        final = edits.Edit({}, {"base": identity})
        accepted = 0
        if engine is not None:
            incumbent = base
            validation = _arms(engine, config, model, incumbent, config.validation)
            retention = _arms(engine, config, model, incumbent, config.retention_validation)
            _append(audit, {"stage": "base", "validation": validation, "retention_validation": retention})
            for attempt in range(config.patch_attempts):
                seed = config.adaptation[attempt % len(config.adaptation)]
                record = {"stage": "attempt", "attempt": attempt + 1, "adaptation_seed": seed}
                try:
                    if not agent.remaining:
                        raise TokenBudgetExhausted
                    current = engine.run(seed, model.policy(incumbent, config.instruction, seed), evidence=True)
                    record["rollout_success"] = current["success"]
                    context = {
                        "task": config.task,
                        "instruction": config.instruction,
                        "action_space": ACTION_SPACE,
                        "wrench_frame": WRENCH_FRAME,
                        "control_hz": CONTROL_HZ,
                        "horizon": config.horizon,
                        "execute_chunk": config.execute_chunk,
                        "rollout": _observed(current),
                        "max_force_n": config.max_force_n,
                        "max_torque_nm": config.max_torque_nm,
                    }
                    record["context"] = context
                    _guide(config, engine, agent, sandbox, seed, context, record)
                    validation_cost = config.episode_cost * (len(config.validation) + len(config.retention_validation))
                    if not budget.fits(validation_cost):
                        raise InteractionBudgetExhausted
                    context["editable_tensors"] = {
                        name: {
                            "shape": list(values.shape),
                            "mean": float(values.mean(dtype=np.float64)),
                            "std": float(values.std(dtype=np.float64)),
                            "min": float(values.min()),
                            "max": float(values.max()),
                        }
                        for name, values in incumbent.items()
                    }
                    context["max_changed_fraction"] = config.max_changed_fraction
                    context["max_abs_delta"] = config.max_abs_delta
                    source = _source(agent("edit", context))
                    record["edit_source"] = source
                    proposed = sandbox.edit(source, context, incumbent)
                    if all(np.array_equal(proposed[name], incumbent[name]) for name in proposed):
                        raise SandboxFailure("candidate is unchanged from the incumbent")
                    updates = {name: arr for name, arr in proposed.items() if not np.array_equal(arr, base[name])}
                    patch = edits.from_arrays(base, updates, meta={"base": identity, "attempt": attempt + 1})
                    fraction = patch.changed_values / model.total_parameters
                    record["changed_fraction"] = fraction
                    if (
                        fraction == 0
                        or fraction > config.max_changed_fraction
                        or any(t.info["max_abs_delta"] > config.max_abs_delta for t in patch)
                    ):
                        raise SandboxFailure("candidate is unchanged or exceeds the cumulative weight limits")
                    candidate = patch.apply(base)
                    patch.save(out / f"attempt-{attempt + 1:03d}.safetensors")
                    candidate_validation = _arms(engine, config, model, candidate, config.validation)
                    candidate_retention = _arms(engine, config, model, candidate, config.retention_validation)
                    decision = _accept(config, candidate_validation, validation, candidate_retention, retention)
                    record.update(decision, validation=candidate_validation, retention_validation=candidate_retention)
                    if decision["accepted"]:
                        final, incumbent, validation = patch, candidate, candidate_validation
                        accepted += 1
                except (InteractionBudgetExhausted, TokenBudgetExhausted) as exc:
                    record["stopped"] = str(exc) or type(exc).__name__
                    break
                except (ValueError, KeyError, SandboxFailure) as exc:
                    record["rejected"] = str(exc)
                finally:
                    record["budget"] = {"steps": budget.steps, "episodes": budget.episodes, "tokens": agent.tokens}
                    _append(audit, record)
        frozen = final.save(out / "final.safetensors")
        result = {
            "mode": config.mode,
            "configuration_sha256": config_id,
            "model": identity,
            "edit_sha256": _file_digest(frozen),
            "accepted": accepted,
            "interaction_steps": budget.steps,
            "episodes": budget.episodes,
            "tokens": agent.tokens if agent else 0,
            "cost_usd": (agent.cost if agent.cost_reported else None) if agent else 0.0,
            "changed_fraction": final.changed_values / model.total_parameters,
        }
        with (out / "frozen.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        return result


def evaluate_frozen(config: Config, run: Path, seeds: dict, out: Path, *, candidate_only: bool = False) -> dict:
    """Evaluate frozen weights on held-out seeds, with an optional paired base arm."""
    if out.exists():
        raise FileExistsError(out)
    test = _seeds(seeds.get("test"), "test")
    retention = _seeds(seeds.get("retention", []), "retention", required=not candidate_only)
    _disjoint(**config.development_splits(), test=test, retention=retention)
    frozen = read_json(run / "frozen.json")
    path = run / "final.safetensors"
    if frozen["configuration_sha256"] != _digest(asdict(config)) or frozen["edit_sha256"] != _file_digest(path):
        raise ValueError("configuration or edit differs from the frozen run")
    patch = edits.load(path)
    budget = InteractionBudget(None)
    results = {}
    with ExitStack() as stack:
        engine = _rollouts(config, stack, budget)
        model = _runtime(config.model, task=config.task)
        stack.callback(model.close)
        base = _weight_arrays(model)
        if frozen["model"] != _manifest(model, base):
            raise ValueError("held-out evaluation must use the same base checkpoint and editable tensors")
        candidate = patch.apply(base) if patch.tensors else base
        for label, group in (("test", test), ("retention", retention)):
            if not group:
                continue
            if candidate_only:
                episodes = _arms(engine, config, model, candidate, group)
                results[label] = {
                    "per_arm": {"cand": episodes},
                    "successes": sum(row["success"] for row in episodes.values()),
                    "success_rate": _success_rate(episodes),
                }
                continue
            arms: dict[str, dict] = {"base": {}, "cand": {}}
            # Match the order balancing in heldout.py while avoiding a model reload per seed.
            pivot = (len(group) + 1) // 2
            for name, weights, slots in (
                ("base", base, group[:pivot]),
                ("cand", candidate, group),
                ("base", base, group[pivot:]),
            ):
                arms[name].update(_arms(engine, config, model, weights, slots))
            pairing = stats.compare(arms["base"], arms["cand"])
            results[label] = {"per_arm": arms, "paired": pairing.to_dict()}
    report = {"frozen": frozen, "evaluation_steps": budget.steps, **results}
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report
