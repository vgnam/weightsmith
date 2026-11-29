"""Local IPC for the separate Isaac Sim and ForceVLA runtimes."""

from __future__ import annotations

import os
import pickle
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping

import numpy as np

ArrayPayload = tuple[str, tuple[int, ...], bytes]


def pack_array(value: np.ndarray) -> ArrayPayload:
    # The simulator can use NumPy 2 while the archived model uses NumPy 1.
    return value.dtype.str, value.shape, value.tobytes()


def unpack_array(payload: ArrayPayload) -> np.ndarray:
    dtype, shape, data = payload
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def pack_arrays(values: Mapping[str, np.ndarray]) -> dict[str, ArrayPayload]:
    return {name: pack_array(value) for name, value in values.items()}


def unpack_arrays(values: Mapping[str, ArrayPayload]) -> dict[str, np.ndarray]:
    return {name: unpack_array(value) for name, value in values.items()}


class WorkerProcess:
    def __init__(self, module: str, python: str, label: str, timeout: float, *, env: dict | None = None):
        self.label = label
        self.timeout = timeout
        self.child = subprocess.Popen(
            [python, "-u", "-m", module], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.responses: queue.Queue = queue.Queue()
        threading.Thread(target=self._receive, daemon=True).start()

    def _receive(self) -> None:
        try:
            while True:
                self.responses.put(pickle.load(self.child.stdout))
        except (EOFError, OSError, pickle.UnpicklingError) as exc:
            self.responses.put((False, f"{self.label} worker closed its response stream: {exc}"))

    def call(self, command: str, *args):
        pickle.dump((command, args), self.child.stdin, protocol=5)
        self.child.stdin.flush()
        try:
            ok, response = self.responses.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise RuntimeError(f"{self.label} worker timed out during {command}") from exc
        if not ok:
            raise RuntimeError(f"{self.label} {command}: {response}")
        return response

    def close(self) -> None:
        try:
            self.child.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self.child.stdout.close()


def serve(handle: Callable[[str, tuple], object]) -> None:
    # Kit and JAX can write directly to fd 1. Keep a private descriptor for local replies.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        while True:
            try:
                command, args = pickle.load(sys.stdin.buffer)
            except EOFError:
                return
            try:
                response = True, handle(command, args)
            except Exception as exc:
                response = False, f"{type(exc).__name__}: {exc}"
            pickle.dump(response, reply, protocol=5)
            reply.flush()
