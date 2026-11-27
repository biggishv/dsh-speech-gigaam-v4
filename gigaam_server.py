#!/usr/bin/env python
"""Local GigaAM-v4 (RNN-T, transformers) speech recognition worker for DSH.

Started by the `dsh-speech-gigaam-v4` host plugin:

    python gigaam_server.py '<json-config>'

Config keys: modelPath, hfCache, workDir, device, fp16Encoder, defaultLanguage.
The loopback request token arrives in the DSH_SPEECH_TOKEN environment variable.

After the model is loaded the worker prints one line, {"port": N}, to stdout and
listens on 127.0.0.1. POST /transcribe?language=ru with a WAV body (16 kHz,
mono, PCM16) returns {"text", "audioSeconds", "inferenceSeconds"}.

Two maintenance modes are used by setup.ps1 / setup.sh and by the plugin itself:

    python gigaam_server.py --check
        Print a JSON report about the Python environment and exit non-zero when
        a required package is missing.

    python gigaam_server.py --download [modelPath] [hfCache]
        Download ai-sage/GigaAM-v4 (revision rnnt) into modelPath and prepare the
        transformers dynamic-module cache. Defaults to
        <DSH_HOME>/speech-to-text/gigaam-v4-rnnt.

Model: ai-sage/GigaAM-v4, revision rnnt (GigaAMDualASR). Text is taken from the
formatted e2e output (with punctuation); raw output is used when e2e is empty.
Implementation comments below are in Russian.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import site
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from typing import Any

import numpy as np

MAX_BODY_BYTES = 32 * 1024 * 1024
LONGFORM_SECONDS = 30
CHUNK_SECONDS = 25
CHUNK_OVERLAP_SECONDS = 1.0
MODEL_REPO = "ai-sage/GigaAM-v4"
MODEL_REVISION = "rnnt"


def sanitize_module_name(name: str) -> str:
    """Mirror transformers.dynamic_module_utils._sanitize_module_name."""
    new_name = name.replace(".", "_dot_").replace("-", "_hyphen_")
    if new_name and new_name[0].isdigit():
        new_name = f"_{new_name}"
    return new_name


def module_cache_directories(cache_home: str, model_path: "str | None") -> list[str]:
    """Directories transformers uses for a local `trust_remote_code` module.

    `HF_MODULES_CACHE` is `<cache_home>/modules` and the sub-directory is the
    sanitized basename of the model directory, so a model in
    `~/.dsh/speech-to-text/gigaam-v4-rnnt` maps to
    `<cache_home>/modules/transformers_modules/gigaam_hyphen_v4_hyphen_rnnt`.
    The legacy `model` directory is kept for caches written by older versions
    of this plugin.
    """
    modules = os.path.join(cache_home, "modules", "transformers_modules")
    directories = [os.path.join(modules, "model")]
    if model_path:
        directories.append(os.path.join(modules, sanitize_module_name(os.path.basename(os.path.abspath(model_path)))))
    return directories


def prepare_module_cache(cache_home: str, model_path: str | None) -> None:
    """Populate the transformers dynamic-module cache.

    transformers re-copies a local `trust_remote_code` module only when the
    cached copy is missing or differs (`filecmp.cmp`) and touches `__init__.py`
    files it creates; pre-populating all of them lets the worker run with an
    otherwise read-only HF_HOME — the case when DSH spawns the worker inside a
    write sandbox. Every write here is best effort.
    """
    modules_root = os.path.join(cache_home, "modules")
    directories = module_cache_directories(cache_home, model_path)
    for directory in (modules_root, os.path.join(modules_root, "transformers_modules"), *directories):
        init_path = os.path.join(directory, "__init__.py")
        if os.path.exists(init_path):
            continue
        try:
            os.makedirs(directory, exist_ok=True)
            with open(init_path, "wb"):
                pass
        except OSError:
            pass
    if not model_path:
        return
    source = os.path.join(model_path, "modeling_gigaam.py")
    try:
        with open(source, "rb") as handle:
            data = handle.read()
    except OSError:
        return
    for directory in directories:
        target = os.path.join(directory, "modeling_gigaam.py")
        try:
            with open(target, "rb") as handle:
                if handle.read() == data:
                    continue
        except OSError:
            pass
        try:
            os.makedirs(directory, exist_ok=True)
            with open(target, "wb") as handle:
                handle.write(data)
        except OSError:
            pass


def configure_cache(cache_dir: str | None = None, model_path: str | None = None) -> str:
    """Point HF_HOME and the transformers module cache at a stable directory.

    `cache_dir` (the plugin's `hfCache`) is used as-is; otherwise the cache
    lives next to the model. The worker may be write-sandboxed, so a read-only
    directory is acceptable as long as the module cache was populated earlier
    by `--download`, setup.ps1/setup.sh, or a previous writable run.

    Returns HF_HOME.
    """
    if cache_dir:
        cache_home = os.path.abspath(cache_dir)
    elif model_path:
        cache_home = os.path.join(os.path.dirname(os.path.abspath(model_path)), "hf-cache")
    else:
        cache_home = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf-cache")
    os.environ.setdefault("HF_HOME", cache_home)
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(cache_home, "hub"))
    os.environ.setdefault("XDG_CACHE_HOME", cache_home)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        os.makedirs(cache_home, exist_ok=True)
    except OSError:
        pass
    prepare_module_cache(cache_home, model_path)
    # transformers копирует trust_remote_code в <hf_home>/modules/transformers_modules/*;
    # чтобы `import modeling_gigaam` резолвился, кладём каталоги кэша модулей в sys.path.
    for extra in (os.path.join(cache_home, "modules"),
                  os.path.join(cache_home, "modules", "transformers_modules"),
                  *module_cache_directories(cache_home, model_path)):
        if os.path.isdir(extra) and extra not in sys.path:
            sys.path.insert(0, extra)
    return cache_home


# Кэш настраивается только в main() после чтения конфигурации плагина.
# Инициализация на импорте раньше безвозвратно фиксировала HF_HOME рядом со
# скриптом, а последующий вызов с hfCache уже не мог переопределить переменную.


def add_cuda_dll_dirs() -> None:
    """Подставляет DLL из пакетов nvidia-* в пути поиска (Windows + pip-колёса)."""
    candidates: list[str] = []
    try:
        candidates.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        candidates.append(site.getusersitepackages())
    except Exception:
        pass
    candidates.append(str(os.path.join(sys.prefix, "Lib", "site-packages")))

    dirs: list[str] = []
    for sp in dict.fromkeys(candidates):
        nvidia = os.path.join(sp, "nvidia")
        if not os.path.isdir(nvidia):
            continue
        for sub in os.listdir(nvidia):
            for name in ("bin", "lib"):
                d = os.path.join(nvidia, sub, name)
                if os.path.isdir(d):
                    dirs.append(d)
                    try:
                        os.add_dll_directory(d)
                    except OSError:
                        pass
    if dirs:
        os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])


def read_wav(data: bytes) -> np.ndarray:
    """Canonical WAV 16 kHz mono PCM16 -> float32 [-1, 1]."""
    if len(data) < 46 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    with wave.open(BytesIO(data), "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() != 16000:
            raise ValueError("expected WAV 16 kHz, mono, PCM16")
        frames = f.readframes(f.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        raise ValueError("empty WAV")
    return samples


def write_wav(samples: np.ndarray, path: str) -> None:
    """float32 [-1, 1] -> WAV 16 кГц mono PCM16 (для модели, которая читает файл)."""
    pcm = np.clip(samples, -1.0, 1.0) * 32767.0
    pcm = pcm.astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(pcm.tobytes())


def patch_load_audio(model: Any) -> None:
    """Заменяем model.load_audio на чтение WAV без ffmpeg. Патчим модуль, в
    котором реально живёт класс модели (transformers копирует trust_remote_code
    в свой кэш — патч по имени 'modeling_gigaam' из model/ не попадал бы в него)."""
    mod_name = getattr(type(model), "__module__", "modeling_gigaam")
    mod = sys.modules.get(mod_name)
    if mod is None:
        for name, candidate in list(sys.modules.items()):
            if name.endswith("modeling_gigaam") or "modeling_gigaam" in name:
                mod = candidate
                break
    if mod is None:
        return

    def our_load_audio(audio_path: str, sample_rate: int = 16000) -> Any:
        if not os.path.isfile(audio_path):
            raise ValueError(f"file not found: {audio_path}")
        with wave.open(audio_path, "rb") as f:
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() != sample_rate:
                raise ValueError(f"expected WAV {sample_rate} Hz, mono, PCM16")
            frames = f.readframes(f.getnframes())
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        import torch

        return torch.tensor(samples, dtype=torch.float32)

    if hasattr(mod, "load_audio"):
        mod.load_audio = our_load_audio


class Recognizer:
    def __init__(self, config: dict[str, Any]) -> None:
        add_cuda_dll_dirs()
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        shutil.which("ffmpeg")

        from transformers import AutoModel

        model_path = config["modelPath"]
        device = config.get("device", "cuda")
        fp16 = bool(config.get("fp16Encoder", True))

        # trust_remote_code: transformers копирует modeling_gigaam.py в свой кэш
        # модулей и импортирует по имени. Заранее кладём файл в кэш, держим все
        # возможные каталоги кэша в sys.path и заранее импортируем модуль
        # (иначе «No module named 'modeling_gigaam'»).
        cache_home = os.environ.get("HF_HOME") or os.path.join(os.path.dirname(model_path), "hf-cache")
        prepare_module_cache(cache_home, model_path)
        sys.path.insert(0, model_path)
        for extra in (cache_home, os.path.join(cache_home, "modules"),
                      os.path.join(cache_home, "modules", "transformers_modules"),
                      *module_cache_directories(cache_home, model_path),
                      os.path.join(os.path.dirname(model_path), "hf-cache", "modules"),
                      os.path.join(os.path.dirname(model_path), "hf-cache", "modules", "transformers_modules"),
                      os.path.dirname(model_path)):
            if os.path.isdir(extra) and extra not in sys.path:
                sys.path.insert(0, extra)
        try:
            import modeling_gigaam  # noqa: F401
        except Exception:
            pass

        kwargs: dict[str, Any] = dict(
            revision="rnnt",
            trust_remote_code=True,
            local_files_only=True,
        )
        if device == "cuda":
            kwargs["device"] = "cuda"
            kwargs["fp16_encoder"] = fp16
        else:
            kwargs["device"] = "cpu"
            kwargs["fp16_encoder"] = False

        # Первый прогон может упасть с ImportError, если кэш модулей был пуст до
        # копирования (из transformers' dynamic_module_utils) — повторяем после sys.path.
        try:
            self.model = AutoModel.from_pretrained(model_path, **kwargs).eval()
        except ImportError:
            for extra in (cache_home, os.path.join(cache_home, "modules"),
                          os.path.join(cache_home, "modules", "transformers_modules"),
                          *module_cache_directories(cache_home, model_path)):
                if os.path.isdir(extra) and extra not in sys.path:
                    sys.path.insert(0, extra)
            self.model = AutoModel.from_pretrained(model_path, **kwargs).eval()
        self.device = device
        self.default_language = config.get("defaultLanguage", "ru")
        self.lock = threading.Lock()

        if self.device == "cuda":
            try:
                self.model.to("cuda")
            except Exception:
                pass
        patch_load_audio(self.model)

    def transcribe_file(self, path: str, language: str) -> str:
        sig = getattr(self.model, "transcribe", None)
        if sig is None:
            raise RuntimeError("the model has no transcribe() method")
        try:
            import inspect

            params = inspect.signature(sig).parameters
            if "language" in params or "lang" in params:
                return self._call_transcribe(path, language=language)
        except (ValueError, TypeError):
            pass
        return self._call_transcribe(path)

    def _call_transcribe(self, path: str, **kwargs: Any) -> str:
        result = self.model.transcribe(path, **kwargs)
        text = ""
        if isinstance(result, dict):
            e2e = result.get("e2e")
            raw = result.get("raw")
            text = getattr(e2e, "text", "") if e2e is not None else ""
            if not text and raw is not None:
                text = getattr(raw, "text", "") or ""
        return text.strip() if isinstance(text, str) else ""

    def transcribe(self, audio: np.ndarray, language: str) -> dict[str, Any]:
        audio_seconds = float(audio.size) / 16000.0
        started = time.time()
        if audio_seconds < 0.6:
            return {"text": "", "audioSeconds": audio_seconds, "inferenceSeconds": 0.0}

        tmp = None
        try:
            import tempfile

            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.close()
            write_wav(audio, tmp.name)
            samples = audio
            if audio_seconds > LONGFORM_SECONDS:
                text = self._transcribe_long(tmp.name, samples, language)
            else:
                text = self.transcribe_file(tmp.name, language)
        finally:
            if tmp is not None and os.path.exists(tmp.name):
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass

        text = text.strip()
        if text == self.default_language:
            text = ""
        return {
            "text": text,
            "audioSeconds": audio_seconds,
            "inferenceSeconds": time.time() - started,
        }

    def _transcribe_long(self, path: str, audio: np.ndarray, language: str) -> str:
        longform = getattr(self.model, "transcribe_longform", None) or getattr(self.model, "transcribe_long_form", None)
        if longform is not None:
            try:
                return self._call_longform(longform, path, language)
            except Exception:
                pass
        total = audio.size
        chunk = int(CHUNK_SECONDS * 16000)
        overlap = int(CHUNK_OVERLAP_SECONDS * 16000)
        parts: list[str] = []
        pos = 0
        idx = 0
        while pos < total:
            end = min(pos + chunk, total)
            seg = audio[pos:end]
            seg_path = None
            try:
                import tempfile

                fd, seg_path = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                write_wav(seg, seg_path)
                with self.lock:
                    parts.append(self.transcribe_file(seg_path, language))
                idx += 1
            finally:
                if seg_path is not None and os.path.exists(seg_path):
                    try:
                        os.unlink(seg_path)
                    except OSError:
                        pass
            if end >= total:
                break
            pos = end - overlap
        return " ".join(p for p in parts if p).strip()

    def _call_longform(self, longform, path: str, language: str) -> str:
        try:
            import inspect

            params = inspect.signature(longform).parameters
            if "language" in params or "lang" in params:
                result = longform(path, language=language)
            else:
                result = longform(path)
        except (ValueError, TypeError):
            result = longform(path)
        text = ""
        if isinstance(result, dict):
            e2e = result.get("e2e")
            raw = result.get("raw")
            text = getattr(e2e, "text", "") if e2e is not None else ""
            if not text and raw is not None:
                text = getattr(raw, "text", "") or ""
        return text.strip() if isinstance(text, str) else ""


def make_handler(recognizer: Recognizer, token: str):
    import hmac
    from urllib.parse import parse_qs, urlparse

    expected = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _reply(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if status != 200:
                # Never keep the connection alive after an error reply: the
                # request body may be unread, and closing over it resets the
                # socket (the client would fail to read the response).
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _discard_body(self) -> None:
            """Drain the request body before an error reply.

            Closing a socket while the peer's data is still unread makes
            Windows reset the connection, and the reset can discard the error
            response the client is about to read.
            """
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            remaining = max(0, min(length, MAX_BODY_BYTES))
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/transcribe":
                self._discard_body()
                self._reply(404, {"error": "unknown endpoint"})
                return
            if not hmac.compare_digest(
                (self.headers.get("Authorization") or "").encode(), expected
            ):
                self._discard_body()
                self._reply(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._reply(413, {"error": "invalid body size"})
                return
            body = self.rfile.read(length)
            language = (
                parse_qs(parsed.query).get("language", [recognizer.default_language])[0]
                or recognizer.default_language
            )
            try:
                audio = read_wav(body)
            except ValueError as exc:
                self._reply(400, {"error": str(exc), "code": "invalid-input"})
                return
            try:
                with recognizer.lock:
                    self._reply(200, recognizer.transcribe(audio, language))
            except Exception as exc:  # noqa: BLE001
                self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def configure_tempdir(*candidates: "str | None") -> str:
    """Pick the first writable directory for temporary WAV files.

    DSH may spawn the worker inside a write sandbox where DSH_HOME and the
    system temp directory are not writable, so every candidate is probed and
    `tempfile.tempdir` is pinned to the winner."""
    errors: list[str] = []
    for cand in candidates:
        if not cand:
            continue
        try:
            os.makedirs(cand, exist_ok=True)
            probe = os.path.join(cand, ".gigaam_probe")
            with open(probe, "wb") as handle:
                handle.write(b"ok")
            os.unlink(probe)
            tempfile.tempdir = cand
            return cand
        except OSError as exc:
            errors.append(f"{cand}: {exc}")
    raise RuntimeError("no writable temporary directory for the worker: " + "; ".join(errors))


def check_environment() -> int:
    """Print a JSON report about the Python environment used by the worker."""
    import importlib

    report: dict[str, Any] = {
        "python": "%d.%d.%d" % sys.version_info[:3],
        "executable": sys.executable,
    }
    ok = True
    for module in (
        "numpy",
        "torch",
        "transformers",
        "huggingface_hub",
        "omegaconf",
        "sentencepiece",
        "soundfile",
        "safetensors",
    ):
        try:
            loaded = importlib.import_module(module)
            report[module] = getattr(loaded, "__version__", "installed")
        except Exception as exc:  # noqa: BLE001
            report[module] = f"missing ({type(exc).__name__}: {exc})"
            ok = False
    try:
        import torch

        report["cudaAvailable"] = bool(torch.cuda.is_available())
        if report["cudaAvailable"]:
            report["cudaDevice"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        report["cudaAvailable"] = False
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def default_model_dir() -> str:
    home = os.environ.get("DSH_HOME") or os.path.join(os.path.expanduser("~"), ".dsh")
    return os.path.join(home, "speech-to-text", "gigaam-v4-rnnt")


def download_model(model_path: str, hf_cache: str | None = None) -> None:
    """Download the model and prepare the module cache (needs network access)."""
    model_path = os.path.abspath(model_path)
    cache_home = (
        os.path.abspath(hf_cache)
        if hf_cache
        else os.path.join(os.path.dirname(model_path), "hf-cache")
    )
    os.makedirs(model_path, exist_ok=True)
    os.environ["HF_HOME"] = cache_home
    os.environ["HF_HUB_CACHE"] = os.path.join(cache_home, "hub")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "0"
    try:
        os.makedirs(cache_home, exist_ok=True)
    except OSError:
        pass

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=model_path,
    )
    prepare_module_cache(cache_home, model_path)
    total = 0
    for name in os.listdir(model_path):
        full = os.path.join(model_path, name)
        if os.path.isfile(full):
            total += os.path.getsize(full)
    print(f"model downloaded to {downloaded} ({total / 1024 / 1024:.0f} MB)")


def main() -> None:
    raw = json.loads(sys.argv[1])
    token = os.environ.pop("DSH_SPEECH_TOKEN", None) or ""
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    configure_cache(cache_dir=raw.get("hfCache"), model_path=raw.get("modelPath"))
    model_dir = raw.get("modelPath") or os.path.dirname(os.path.abspath(__file__))
    hf_cache = raw.get("hfCache")
    configure_tempdir(
        raw.get("workDir"),
        os.path.join(hf_cache, "tmp") if hf_cache else None,
        os.path.join(os.path.dirname(hf_cache), "tmp") if hf_cache else None,
        os.path.join(os.path.dirname(model_dir), "tmp"),
        model_dir,
        tempfile.gettempdir(),
        os.getcwd(),
    )
    if os.path.isdir(model_dir):
        os.chdir(model_dir)
    recognizer = Recognizer(raw)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(recognizer, token))
    server.daemon_threads = True
    sys.stdout.write(json.dumps({"port": server.server_address[1]}) + "\n")
    sys.stdout.flush()
    server.serve_forever()


if __name__ == "__main__":
    try:
        arguments = sys.argv[1:]
        if arguments and arguments[0] == "--check":
            sys.exit(check_environment())
        if arguments and arguments[0] == "--download":
            target = arguments[1] if len(arguments) > 1 else default_model_dir()
            cache = arguments[2] if len(arguments) > 2 else None
            download_model(target, cache)
            sys.exit(0)
        main()
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        sys.exit(1)