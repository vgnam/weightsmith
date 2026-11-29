"""JSON agent bridge and the WeightSmith Python editing sandbox."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from weightsmith.lab.sandbox import PRELUDE

STAGES = {
    "probe": (
        "Choose bounded lift, rotate, press or pull probes using only the adaptation observations. "
        "Return probes as a list of objects with primitive, approach (list of absolute 7D actions), "
        "delta (six TCP xyz/rpy increments per step), and steps. A rotate probe needs a nonzero angular "
        "increment and may translate to follow a pivot. Lift, press and pull need a nonzero translation "
        "and zero angular increment. Both increment norms must satisfy their limits. "
        "Each probe starts from the same reset."
    ),
    "physics": (
        "Report physical properties inferred from the observed traces. Return measurements (a list with units, "
        "evidence and confidence when available), observed_failures and behavior. Cite trace and tick indices. "
        "Use the empty measurements list if the evidence is insufficient."
    ),
    "cap": (
        "Return source defining Python policy(observation, history, instruction, physics). The function returns "
        "one absolute 7D action or a list of at most execute_chunk such actions. It receives observed state, "
        "wrench, RGB payloads and tick. History contains only executed state, wrench and action. "
        "It is called in a fresh sandbox at each replan. Wrench is in the joint frame; TCP is in the world frame."
    ),
    "edit": (
        "Return source for WeightSmith's NumPy editing sandbox. Read context.json for this round's evidence. "
        "Use NAMES, load(name), stats(name), save(name, bf16(array)) and saved(). "
        "The workspace begins with the incumbent weights. Make a gradient-free edit. "
        "Inspect the names for force projections, force MoE or the action expert where available."
    ),
}


class AgentCommand:
    """Call a configured agent process once per stage and account for its reported API usage."""

    def __init__(self, command: list[str], token_budget: int, timeout: float):
        self.command = command
        self.remaining = token_budget
        self.timeout = timeout
        self.tokens = 0
        self.cost = 0.0
        self.cost_reported = True

    def __call__(self, stage: str, context: dict) -> dict:
        if self.remaining == 0:
            raise TokenBudgetExhausted
        request = {
            "stage": stage,
            "instructions": STAGES[stage],
            "context": context,
            "remaining_tokens": self.remaining,
        }
        proc = subprocess.run(
            self.command,
            input=json.dumps(request, allow_nan=False),
            encoding="utf-8",
            capture_output=True,
            timeout=self.timeout,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(f"{stage} agent failed ({proc.returncode}): {proc.stderr[-1500:]}")
        response = json.loads(proc.stdout)
        if not isinstance(response, dict) or not isinstance(response.get("result"), dict):
            raise RuntimeError(f"{stage} agent must return an object with a result object")
        tokens = response.get("tokens")
        if type(tokens) is not int or tokens < 0:
            raise RuntimeError(f"{stage} agent reported invalid token usage")
        self.tokens += tokens
        self.remaining -= tokens
        cost = response.get("cost_usd")
        if cost is None:
            self.cost_reported = False
        elif type(cost) not in (int, float) or not np.isfinite(cost) or cost < 0:
            raise RuntimeError(f"{stage} agent reported invalid cost_usd")
        else:
            self.cost += cost
        if self.remaining < 0:
            raise TokenBudgetExhausted(f"{stage} agent exceeded the remaining token budget")
        return response["result"]


class TokenBudgetExhausted(RuntimeError):
    """No more agent calls can be made."""


class SandboxFailure(RuntimeError):
    """The generated program failed inside the sandbox."""


CAP_DRIVER = """
with open("/work/request.json", encoding="utf-8") as f:
    request = json.load(f)
with open("/work/output/actions.json", "w", encoding="utf-8") as f:
    json.dump(np.asarray(policy(**request), dtype=np.float32).tolist(), f, allow_nan=False)
"""


class PythonSandbox:
    """Expose only the program, its declared inputs, and a private writable output directory."""

    def __init__(self, timeout: float, *, image: str | None = None):
        self.driver = "docker" if image else "bwrap"
        if sys.platform != "linux" or shutil.which(self.driver) is None:
            raise RuntimeError(f"generated PhysVLA Python requires Linux with {self.driver}")
        self.timeout = timeout
        self.image = image

    def check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="physvla-sandbox-") as tmp:
            root = Path(tmp).resolve()
            (root / "output").mkdir()
            try:
                self._run("import numpy", "", root, (), "output")
            except SandboxFailure as exc:
                raise RuntimeError(f"PhysVLA sandbox startup failed: {exc}") from exc

    def _bwrap_command(self, directory: Path, readonly: tuple[str, ...], output: str) -> list[str]:
        # This mirrors owsp py's CPU-only mount layout. The host repo, credentials and simulator
        # are outside this filesystem, and the child gets a fresh network namespace.
        command = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/work",
        ]
        for name in readonly:
            command += ["--ro-bind", str(directory / name), f"/work/{name}"]
        command += [
            "--bind",
            str(directory / output),
            f"/work/{output}",
            "--chdir",
            "/work",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "/usr/bin/python3",
            "-I",
            "/work/program.py",
        ]
        return command

    def _docker_command(self, directory: Path, readonly: tuple[str, ...], output: str, container: str) -> list[str]:
        command = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--name",
            container,
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--pids-limit",
            "128",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,noexec",
            "--env",
            "HOME=/tmp",
            "--env",
            "OPENBLAS_NUM_THREADS=1",
            "--workdir",
            "/work",
        ]
        for name in readonly:
            command += ["--volume", f"{directory / name}:/work/{name}:ro"]
        return command + [
            "--volume",
            f"{directory / output}:/work/{output}:rw",
            "--entrypoint",
            "python3",
            self.image,
            "-I",
            "/work/program.py",
        ]

    def _run(self, prelude: str, source: str, directory: Path, readonly: tuple[str, ...], output: str) -> None:
        (directory / "program.py").write_text(prelude + "\n" + source, encoding="utf-8")
        readonly = ("program.py", *readonly)
        container = f"weightsmith-physvla-{uuid.uuid4().hex}" if self.image else None
        if container:
            command = self._docker_command(directory, readonly, output, container)
        else:
            command = self._bwrap_command(directory, readonly, output)
        # Discard output from model-written code. Consume only the bounded, expected artifacts.
        try:
            proc = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            if container:
                subprocess.run(
                    ["docker", "rm", "-f", container],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    check=False,
                )
            raise SandboxFailure("generated Python timed out") from exc
        if proc.returncode:
            raise SandboxFailure(f"generated Python or {self.driver} exited with status {proc.returncode}")

    def policy(self, source: str, request: dict) -> list:
        with tempfile.TemporaryDirectory(prefix="physvla-cap-") as tmp:
            root = Path(tmp).resolve()
            (root / "output").mkdir()
            (root / "request.json").write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
            self._run("import json\nimport numpy as np", source + "\n" + CAP_DRIVER, root, ("request.json",), "output")
            path = root / "output" / "actions.json"
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 100_000:
                raise SandboxFailure("CaP did not write a valid action artifact")
            return json.loads(path.read_text(encoding="utf-8"))

    def edit(self, source: str, context: dict, current: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        with tempfile.TemporaryDirectory(prefix="physvla-wsp-") as tmp:
            root = Path(tmp).resolve()
            (root / "base").mkdir()
            (root / "edits").mkdir()
            manifest = {}
            for index, (name, values) in enumerate(sorted(current.items())):
                filename = f"tensor-{index}.npy"
                np.save(root / "base" / filename, values, allow_pickle=False)
                manifest[name] = {"file": filename, "writable": True}
            (root / "workspace.json").write_text(json.dumps({"tensors": manifest}), encoding="utf-8")
            (root / "context.json").write_text(json.dumps(context, allow_nan=False), encoding="utf-8")
            self._run(PRELUDE, source, root, ("base", "workspace.json", "context.json"), "edits")
            files = {entry["file"]: name for name, entry in manifest.items()}
            edited = dict(current)
            for path in (root / "edits").iterdir():
                name = files.get(path.name)
                if name is None or path.is_symlink() or not path.is_file():
                    raise SandboxFailure(f"unexpected edit artifact {path.name!r}")
                base = current[name]
                if path.stat().st_size > base.nbytes + 4096:
                    raise SandboxFailure(f"oversized edit artifact for {name}")
                values = np.load(path, allow_pickle=False, mmap_mode="r")
                if values.shape != base.shape or values.dtype != base.dtype:
                    raise SandboxFailure(f"unexpected shape or dtype for {name}")
                edited[name] = values.copy()
                del values
            return edited
