#!/usr/bin/env python
"""End-to-end check of the repository copy of gigaam_server.py.

Starts the worker exactly as the DSH plugin does (JSON config on the command
line, token in DSH_SPEECH_TOKEN), waits for the {"port": N} line, sends a WAV
over loopback and prints the recognition result. It also checks that a request
without a token is rejected with HTTP 401.

Usage:
    python test/e2e-worker.py <recording.wav>

Environment:
    GIGAAM_TEST_PYTHON   interpreter of the venv created by setup.ps1/setup.sh
                         (default: <DSH_HOME>/speech-to-text/gigaam-v4-venv)
    GIGAAM_TEST_MODEL    model directory (default: <DSH_HOME>/speech-to-text/gigaam-v4-rnnt)
    GIGAAM_TEST_CACHE    HF/transformers cache (default: <DSH_HOME>/speech-to-text/hf-cache)
    GIGAAM_TEST_WORK     temporary directory (default: <cache>/tmp)
    GIGAAM_TEST_DEVICE   cuda | cpu (default: cuda)
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DSH_HOME = os.environ.get("DSH_HOME") or os.path.join(os.path.expanduser("~"), ".dsh")
SPEECH_DIR = os.path.join(DSH_HOME, "speech-to-text")
DEFAULT_VENV = os.path.join(SPEECH_DIR, "gigaam-v4-venv")
MODEL = os.environ.get("GIGAAM_TEST_MODEL") or os.path.join(SPEECH_DIR, "gigaam-v4-rnnt")
CACHE = os.environ.get("GIGAAM_TEST_CACHE") or os.path.join(SPEECH_DIR, "hf-cache")
WORK = os.environ.get("GIGAAM_TEST_WORK") or os.path.join(CACHE, "tmp")
TOKEN = "verify-token-0123456789"


def venv_python(venv: str) -> str:
    if os.name == "nt":
        return os.path.join(venv, "Scripts", "python.exe")
    return os.path.join(venv, "bin", "python3")


def resolve_python() -> str:
    configured = os.environ.get("GIGAAM_TEST_PYTHON")
    if configured:
        return configured
    candidate = venv_python(DEFAULT_VENV)
    if os.path.isfile(candidate):
        return candidate
    raise SystemExit("set GIGAAM_TEST_PYTHON to the venv python (run setup.ps1/setup.sh first)")


def start_worker(python: str, language: str = "ru") -> tuple[subprocess.Popen, int]:
    config = json.dumps(
        {
            "modelPath": MODEL,
            "hfCache": CACHE,
            "workDir": WORK,
            "device": os.environ.get("GIGAAM_TEST_DEVICE", "cuda"),
            "fp16Encoder": True,
            "defaultLanguage": language,
        },
        ensure_ascii=False,
    )
    env = dict(os.environ, DSH_SPEECH_TOKEN=TOKEN)
    proc = subprocess.Popen(
        [python, os.path.join(REPO, "gigaam_server.py"), config],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    result: dict[str, object] = {}
    stderr_parts: list[str] = []

    def read_stdout() -> None:
        line = proc.stdout.readline() if proc.stdout is not None else ""
        result["line"] = line

    def read_stderr() -> None:
        if proc.stderr is None:
            return
        for chunk in proc.stderr:
            stderr_parts.append(chunk)

    reader = threading.Thread(target=read_stdout, daemon=True)
    reader.start()
    stderr_reader = threading.Thread(target=read_stderr, daemon=True)
    stderr_reader.start()
    reader.join(timeout=240)
    line = str(result.get("line") or "").strip()
    try:
        port = int(json.loads(line)["port"])
    except Exception:
        stderr_reader.join(timeout=5)
        stderr = "".join(stderr_parts)[-2000:]
        raise SystemExit(f"worker did not report a port; stdout={line!r} stderr={stderr!r}")
    return proc, port


def transcribe(port: int, wav_path: str, token: str | None = TOKEN) -> tuple[int, dict]:
    with open(wav_path, "rb") as handle:
        body = handle.read()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    headers = {"Content-Type": "audio/wav", "Connection": "close"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    connection.request("POST", "/transcribe?language=ru", body=body, headers=headers)
    response = connection.getresponse()
    payload = json.loads(response.read().decode("utf-8"))
    connection.close()
    return response.status, payload


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python test/e2e-worker.py <recording.wav>")
    wav_path = sys.argv[1]
    if not os.path.isfile(wav_path):
        raise SystemExit(f"wav not found: {wav_path}")
    if not os.path.isfile(os.path.join(MODEL, "model.safetensors")):
        raise SystemExit(f"model not found in {MODEL} (run setup.ps1/setup.sh or --download)")
    python = resolve_python()

    print(f"worker python : {python}")
    print(f"model         : {MODEL}")
    started = time.time()
    proc, port = start_worker(python)
    print(f"worker ready  : port={port} in {time.time() - started:.1f} s")

    try:
        status, _ = transcribe(port, wav_path, token=None)
        print(f"no-token request -> HTTP {status} (expected 401)")
        unauthorized_ok = status == 401

        status, payload = transcribe(port, wav_path)
        print(f"transcribe    -> HTTP {status}")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        text = str(payload.get("text", ""))
        ok = status == 200 and len(text) > 0 and unauthorized_ok
        print("RESULT:", "OK" if ok else "FAILED")
        return 0 if ok else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
