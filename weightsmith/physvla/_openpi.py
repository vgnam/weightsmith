"""Shared checkpoint editing and worker transport for JAX/OpenPI policies."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

from weightsmith.physvla._process import WorkerProcess, pack_array, pack_arrays, serve, unpack_array, unpack_arrays
from weightsmith.physvla.experiment import _file_digest


class OpenPIWorker:
    def __init__(self, module, label, python, timeout_s, cuda_visible_devices, args):
        env = dict(os.environ)
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        self.worker = WorkerProcess(module, python, label, timeout_s, env=env)
        self.active = None
        try:
            self.identity, self.total_parameters, weights = self.worker.call("open", *args)
            self.weights = unpack_arrays(weights)
        except BaseException:
            self.close()
            raise

    def policy(self, weights, instruction, seed):
        if weights is not self.active:
            changed = {name: value for name, value in weights.items() if not np.array_equal(value, self.weights[name])}
            self.worker.call("set_weights", pack_arrays(changed))
            self.active = weights
        self.worker.call("seed", seed)

        def infer(observation, _history):
            return unpack_array(self.worker.call("infer", pack_arrays(observation), instruction))

        infer.activations = lambda obs: self.worker.call("activations", pack_arrays(obs))
        return infer

    def close(self) -> None:
        self.worker.close()


class CheckpointPolicy:
    def __init__(self, checkpoint: Path, norm_file: Path, editable: str, identity_prefix: str):
        import jax
        import jax.numpy as jnp
        from flax.traverse_util import flatten_dict
        from openpi.models import model
        from openpi.shared.normalize import deserialize_json

        params_dir = checkpoint / "params"
        payload = sorted(path for path in params_dir.rglob("*") if path.is_file())
        if not payload:
            raise ValueError(f"empty OpenPI checkpoint {params_dir}")
        self.norm = deserialize_json(norm_file.read_text(encoding="utf-8"))
        if set(self.norm) != {"state", "actions"} or any(
            any(v.shape != (32,) or not np.isfinite(v).all() for v in (stat.mean, stat.std)) or np.any(stat.std < 0)
            for stat in self.norm.values()
        ):
            raise ValueError("expected checkpoint normalization for 32D OpenPI state and actions")

        identity = hashlib.sha256()
        for path in payload:
            identity.update(str(path.relative_to(checkpoint)).encode() + b"\0")
            identity.update(_file_digest(path).encode())
        identity.update(_file_digest(norm_file).encode())
        self.identity = f"{identity_prefix}:sha256:{identity.hexdigest()}"
        self.params = flatten_dict(model.restore_params(params_dir, restore_type=np.ndarray, dtype=jnp.bfloat16))
        self.total_parameters = sum(int(v.size) for v in self.params.values())
        pattern = re.compile(editable)
        self.paths = {"/".join(map(str, path)): path for path in self.params}
        self.weights = {
            name: np.asarray(self.params[path], dtype=np.float32)
            for name, path in self.paths.items()
            if pattern.search(name)
        }
        if not self.weights:
            raise ValueError(f"no checkpoint tensors match editable expression {editable!r}")
        self.key = jax.random.key

    def configure_policy(self, config, data) -> None:
        from flax.traverse_util import unflatten_dict
        from openpi import transforms
        from openpi.policies.policy import Policy

        self.normalize = transforms.Normalize(self.norm, use_quantiles=data.use_quantile_norm)
        inputs = [*data.data_transforms.inputs, self.normalize, *data.model_transforms.inputs]
        outputs = [
            *data.model_transforms.outputs,
            transforms.Unnormalize(self.norm, use_quantiles=data.use_quantile_norm),
            *data.data_transforms.outputs,
        ]

        def load(flat_params):
            net = config.load(unflatten_dict(flat_params))
            return Policy(net, transforms=inputs, output_transforms=outputs)

        self.load = load

    def set_weights(self, changed: dict[str, np.ndarray]) -> None:
        params = dict(self.params)
        for name, value in changed.items():
            if name not in self.weights or value.shape != self.weights[name].shape or not np.isfinite(value).all():
                raise ValueError(f"invalid OpenPI tensor update {name}")
            path = self.paths[name]
            params[path] = value.astype(params[path].dtype)
        self.active_params = params
        self.policy = None
        self.policy = self.load(params)

    def seed(self, seed: int) -> None:
        self.policy._rng = self.key(seed % (2**32))

    def _policy_input(self, observation: dict, instruction: str) -> dict:
        return {
            "state": observation["state"],
            "image": observation["main_image"],
            "wrist_image": observation["wrist_image"],
            "prompt": instruction,
        }

    def infer(self, observation: dict, instruction: str) -> np.ndarray:
        result = self.policy.infer(self._policy_input(observation, instruction))
        return np.asarray(result["actions"], dtype=np.float32)

    def activations(self, observation: dict) -> dict:
        return {}


def serve_openpi(factory) -> None:
    model = None

    def handle(command, args):
        nonlocal model
        if command == "open":
            model = factory(*args)
            return model.identity, model.total_parameters, pack_arrays(model.weights)
        if command == "seed":
            return model.seed(*args)
        if command == "infer":
            return pack_array(model.infer(unpack_arrays(args[0]), args[1]))
        if command in ("set_weights", "activations"):
            return getattr(model, command)(unpack_arrays(args[0]))
        raise ValueError(f"unknown worker command {command!r}")

    serve(handle)
