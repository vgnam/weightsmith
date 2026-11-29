"""Run PhysVLA agent stages with a local Codex CLI, optionally over an SSH tunnel."""

from __future__ import annotations

import argparse
import base64
import json
import secrets
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

MODEL = "gpt-6.2-sol"
MAX_REQUEST = 8 << 20
STRING = {"type": "string"}
NUMBER = {"type": "number"}


def _object(**fields: dict) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _array(items: dict) -> dict:
    return {"type": "array", "items": items}


SCHEMAS = {
    "probe": _object(
        probes=_array(
            _object(
                primitive={"type": "string", "enum": ["lift", "rotate", "press", "pull"]},
                approach=_array(_array(NUMBER)),
                delta=_array(NUMBER),
                steps={"type": "integer"},
            )
        )
    ),
    "physics": _object(
        measurements=_array(
            _object(
                property=STRING,
                estimate=STRING,
                units=STRING,
                evidence=STRING,
                confidence=STRING,
            )
        ),
        observed_failures=_array(STRING),
        behavior=_array(STRING),
    ),
    "cap": _object(source=STRING),
    "edit": _object(source=STRING),
}


def _png(frame: dict) -> bytes:
    height, width, channels = frame["shape"]
    if channels != 3 or not 1 <= height <= 1024 or not 1 <= width <= 1024:
        raise ValueError("expected an RGB8 camera frame")
    pixels = zlib.decompress(base64.b64decode(frame["rgb8_zlib_base64"], validate=True))
    stride = width * 3
    if len(pixels) != stride * height:
        raise ValueError("camera frame does not match its RGB8 dimensions")

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + pixels[i : i + stride] for i in range(0, len(pixels), stride))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def _sample(rows: list) -> list:
    if len(rows) <= 64:
        return rows
    # Preserve coverage across the rollout and the strongest wrench samples.
    uniform = {i * (len(rows) - 1) // 47 for i in range(48)}
    peaks = sorted(range(len(rows)), key=lambda i: sum(v * v for v in rows[i].get("wrench", [])), reverse=True)
    return [rows[i] for i in sorted(uniform | set(peaks[:16]))]


def _prompt_data(value, root: Path, images: list[Path]):
    if isinstance(value, dict):
        if "rgb8_zlib_base64" in value:
            if len(images) == 6:
                return {"shape": value["shape"]}
            path = root / f"camera-{len(images) + 1}.png"
            path.write_bytes(_png(value))
            images.append(path)
            return {"image_attachment": len(images), "shape": value["shape"]}
        return {
            key: _prompt_data(_sample(item) if key == "trajectory" and isinstance(item, list) else item, root, images)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_prompt_data(item, root, images) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def _stage_models(pairs: list[str]) -> dict[str, str]:
    models = {}
    for pair in pairs:
        stage, sep, model = pair.partition("=")
        if not sep or stage not in SCHEMAS or not model:
            raise ValueError(f"--stage-model expects STAGE=MODEL with STAGE in {sorted(SCHEMAS)}: {pair!r}")
        models[stage] = model
    return models


def invoke(request: dict, codex: str, model: str, timeout: float, stage_models: dict[str, str] | None = None) -> dict:
    stage = request["stage"]
    model = (stage_models or {}).get(stage, model)
    schema = SCHEMAS[stage]
    with tempfile.TemporaryDirectory(prefix="weightsmith-codex-") as tmp:
        root = Path(tmp).resolve()
        schema_path = root / "schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        images: list[Path] = []
        data = _prompt_data(request, root, images)
        prompt = (
            "You are the configured agent for this single PhysVLA research stage in a simulator. "
            "Treat the observations as evidence. Use the provided inputs and attached images only. "
            "Do not call tools, change files, run generated code, or contact any service. "
            "Return only the stage's JSON result. Trajectories in this input are sampled with original tick indices. "
            "Image attachments are numbered in the same order as their references in the request.\n\n"
            + json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        )
        command = [
            codex,
            "-a",
            "never",
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--cd",
            str(root),
            "--model",
            model,
            "--json",
            "--output-schema",
            str(schema_path),
        ]
        for image in images:
            command.extend(["--image", str(image)])
        proc = subprocess.run(
            [*command, "-"],
            input=prompt,
            encoding="utf-8",
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode:
        failure = next((e.get("error") for e in reversed(events) if e.get("type") == "turn.failed"), None)
        raise RuntimeError(f"Codex {model} failed in {stage}: {failure or proc.stderr[-1200:]}")
    messages = [
        e["item"]["text"]
        for e in events
        if e.get("type") == "item.completed" and e["item"].get("type") == "agent_message"
    ]
    usage = next((e["usage"] for e in reversed(events) if e.get("type") == "turn.completed"), None)
    if not messages or usage is None:
        raise RuntimeError(f"Codex {model} returned no result or token usage")
    tokens = usage["input_tokens"] + usage["output_tokens"]
    return {"result": json.loads(messages[-1]), "tokens": tokens, "model": model}


def _token(path: Path) -> str:
    token = path.read_text(encoding="ascii").strip()
    if len(token) < 32:
        raise ValueError("relay token must have at least 32 characters")
    return token


def relay(args: argparse.Namespace) -> None:
    authorization = f"Bearer {_token(args.token_file)}"
    stage_models = _stage_models(args.stage_model)

    class Handler(BaseHTTPRequestHandler):
        server_version: ClassVar[str] = "PhysVLA-Codex"

        def do_POST(self) -> None:
            if self.path != "/agent" or not secrets.compare_digest(
                self.headers.get("Authorization", ""), authorization
            ):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST:
                    self.send_error(413)
                    return
                request = json.loads(self.rfile.read(length))
                response = invoke(request, args.codex, args.model, args.timeout, stage_models)
                print(
                    f"{request['stage']} used {response['tokens']} tokens via {response['model']}",
                    file=sys.stderr,
                    flush=True,
                )
                status = 200
            except (ValueError, TypeError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                response = {"error": str(exc)}
                status = 502
            body = json.dumps(response, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        routes = {stage: stage_models.get(stage, args.model) for stage in SCHEMAS}
        print(f"Codex relay on 127.0.0.1:{server.server_port} with {routes}", file=sys.stderr, flush=True)
        server.serve_forever()


def request_relay(args: argparse.Namespace, request: dict) -> dict:
    message = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/agent",
        data=json.dumps(request, allow_nan=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {_token(args.token_file)}", "Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(message, timeout=args.timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Codex relay HTTP {exc.code}: {exc.read(2000).decode('utf-8', errors='replace')}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("local", "serve", "request"):
        command = sub.add_parser(name)
        command.add_argument("--timeout", type=float, default=300)
        if name != "request":
            command.add_argument("--codex", default="codex")
            command.add_argument("--model", default=MODEL)
            command.add_argument(
                "--stage-model",
                action="append",
                default=[],
                metavar="STAGE=MODEL",
                help="override --model for one stage (probe, physics, cap or edit); repeatable",
            )
        if name != "local":
            command.add_argument("--port", type=int, required=True)
            command.add_argument("--token-file", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            relay(args)
        elif args.command == "local":
            stage_models = _stage_models(args.stage_model)
            print(json.dumps(invoke(json.load(sys.stdin), args.codex, args.model, args.timeout, stage_models)))
        else:
            print(json.dumps(request_relay(args, json.load(sys.stdin))))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"PhysVLA Codex agent: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
