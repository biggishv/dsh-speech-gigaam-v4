> **Unofficial plugin.** dsh-speech-gigaam-v4 is a third-party bundle for the DeepSeek Harness 0.2.x developer preview. The DSH plugin API is still evolving, so compatibility may break with updates.

# dsh-speech-gigaam-v4

A local speech recognition provider for DSH's built-in voice input: GigaAM-v4 on your own GPU or CPU, with audio never leaving the machine.

## Why GigaAM-v4

GigaAM-v4 RNN-T (revision `rnnt`, 238M parameters, ru/en, MIT) is a strong fit for Russian dictation: on the model card it scores 5.99% WER against 16.01% for Whisper large-v3. The gap is even wider on far-field audio (3.62 vs 16.11), call-center recordings (6.71 vs 25.96) and IT terms (5.07 vs 9.63). English is at parity: 7.28 vs 7.70.

## Features

- Fully local: the model runs on your hardware; audio and recognized text stay on the machine.
- GigaAM-v4 RNN-T, ru/en, MIT; the worker returns text with punctuation.
- CUDA GPU or CPU; the fp16 encoder is used on GPU and forced off on CPU.
- The worker is unloaded after 10 minutes idle to free VRAM and started again on demand.
- Configurable startup, download and per-recognition timeouts.
- The model is downloaded once (~486 MB); after that the worker runs offline.
- The local HTTP endpoint listens on loopback only and requires a random Bearer token.
- Setup scripts for Windows (PowerShell) and macOS/Linux (bash), with `-Cpu` / `--cpu` for a CPU-only torch build.

## Requirements

- DSH 0.2.x with the official `@deepseek-ai/dsh-experimental-voice-input-bundle` enabled in the profile. It provides the `speechToText` service; without it the provider does not activate.
- Python 3.10–3.12 (tested on 3.12.14).
- About 3 GB of free disk space: the Python venv with CUDA torch (~2.5 GB) plus the model (486 MB + 5.4 MB VAD).
- A CUDA GPU is recommended but not required: `device: cpu` gives the same accuracy, just slower.
- Internet access on the first launch to download the model; after that no network access is needed.
- Windows, macOS or Linux.

## Install

1. **Prepare Python and the model.** From the package folder, run `setup.ps1` on Windows or `setup.sh` on macOS/Linux. The script creates a Python venv, installs the dependencies and downloads the model. For CPU-only torch, add `-Cpu` (`setup.ps1`) or `--cpu` (`setup.sh`).
2. **Add the bundle to DSH.** Open Plugins → Add plugin and select the package folder, or run `dsh plugin --profile desktop add link:<absolute path to the package folder>`. Make sure `@deepseek-ai/dsh-experimental-voice-input-bundle` is enabled in the same profile — it is the bundle that provides `speechToText`.
3. **Select the provider.** Open Settings → Voice input and choose "GigaAM-v4 RNN-T (local GPU)". The first dictation also loads the model and takes 10–20 s; later ones are fast.

To make the provider the default, set `defaultProvider: gigaam-v4` on the `speech-to-text` entry in the profile's `cordis.patch.yml`:

```yaml
speech-to-text:
  defaultProvider: gigaam-v4
```

## Configure

The provider reads these keys; the defaults are shown below.

| Key | Default | Meaning |
| --- | --- | --- |
| `providerId` | `gigaam-v4` | Provider id in the `speechToText` service. |
| `name` | `GigaAM-v4 RNN-T (local GPU)` | Name shown in the interface. |
| `pythonPath` | `""` | Python interpreter. Empty = auto-detect: `$GIGAAM_PYTHON` → venv `~/.dsh/speech-to-text/gigaam-v4-venv` → `python` from PATH. |
| `scriptPath` | `""` | Empty = `gigaam_server.py` from the package. |
| `modelPath` | `""` | Empty = `~/.dsh/speech-to-text/gigaam-v4-rnnt`. |
| `hfCache` | `""` | Empty = `~/.dsh/speech-to-text/hf-cache`; transformers writes its module cache and model temporary files here. |
| `workDir` | `""` | Directory for temporary WAV files. Empty = the worker picks the first writable location (next to `hfCache` / `modelPath` / the system temp directory). |
| `device` | `cuda` | `cuda` or `cpu`. |
| `fp16Encoder` | `true` | fp16 encoder on GPU; forced off on CPU. |
| `autoDownloadModel` | `true` | Download the model on first use if it is missing. |
| `downloadTimeoutMinutes` | `60` | Model download timeout. |
| `defaultLanguage` | `ru` | Default language (`ru`, `en`). |
| `languages` | `['auto', 'ru', 'en']` | Languages offered in the interface. |
| `idleTimeoutMs` | `600000` | Idle time before the worker is unloaded and VRAM released (10 min). |
| `startupTimeoutMs` | `300000` | Worker startup timeout (5 min). |
| `requestTimeoutMs` | `180000` | One recognition timeout (3 min). |
| `maxAudioBytes` | `33554432` | Maximum recording size (32 MB). |

## Troubleshooting

- **`python not found`.** Install Python 3.10–3.12 and make it available as `python` in PATH, or point `pythonPath` at the interpreter. The order is `pythonPath`, then `$GIGAAM_PYTHON`, then the venv created by setup, then PATH.
- **`ModuleNotFoundError`.** The venv is missing or incomplete: re-run `setup.ps1` / `setup.sh`, and check that `pythonPath` points at the venv interpreter rather than at a system Python.
- **`no writable temporary directory for the worker`.** The worker cannot write to `~/.dsh` or to the system temp directory — typical for a sandbox that only allows writes inside the working folder. Set `hfCache` and `workDir` to a writable folder inside the project and run `setup.ps1` / `setup.sh` once: it pre-populates the module cache, after which the worker only needs read access.
- **Slow first run.** The first dictation loads the model (10–20 s). After 10 minutes idle the worker is unloaded to free VRAM, so the next dictation loads the model again. Raise `idleTimeoutMs` if that gets in the way.
- **CPU mode.** Add `-Cpu` to `setup.ps1` or `--cpu` to `setup.sh`, then set `device: cpu`. Accuracy is the same, recognition is slower, and `fp16Encoder` is disabled.
- **The provider does not appear.** Check that this bundle is installed and enabled and that `@deepseek-ai/dsh-experimental-voice-input-bundle` is enabled too — without the `speechToText` service the provider never registers.
- **Cyrillic or spaces in paths.** Keep the package folder, the venv and the model cache on ASCII paths without spaces where possible. Otherwise set `pythonPath`, `scriptPath`, `modelPath`, `hfCache` and `workDir` explicitly, and quote the path in the `link:` argument.

## How it works

`index.js` registers the provider as a DSH Host plugin and starts the Python worker on demand. The Node side resolves the interpreter and paths (`lib/paths.js`); the worker (`gigaam_server.py`, transformers + torch) loads GigaAM-v4 and listens on `127.0.0.1` with a random Bearer token. DSH sends the recorded WAV to loopback and the worker returns text with punctuation.

Repository layout:

```
index.js            Host plugin: provider registration, worker lifecycle, audio handoff
lib/paths.js        Python interpreter and path resolution
gigaam_server.py    Python worker (transformers + torch); --check and --download modes
cordis.patch.yml    profile patch: registers the gigaam-v4 provider row
requirements*.txt   Python dependencies
setup.ps1/setup.sh  one-shot setup: venv, dependencies, model
locale/             catalog metadata (en, ru, zh)
docs/               DETAIL pages and preview.svg
```

The model is downloaded once from Hugging Face (~486 MB) on first use; afterwards the worker runs offline (`local_files_only=True`, `HF_HUB_OFFLINE=1`).

## Performance

Russian WER, according to the [model card](https://huggingface.co/ai-sage/GigaAM-v4):

| Metric | GigaAM-v4 RNN-T | Whisper large-v3 |
| --- | ---: | ---: |
| Overall WER, RU | 5.99% | 16.01% |
| Far-field | 3.62% | 16.11% |
| Call center | 6.71% | 25.96% |
| IT terms | 5.07% | 9.63% |
| English (parity) | 7.28% | 7.70% |

Latency, measured on an RTX 4070 with a warm model: recordings of 3–11 s (RU) are recognized in 0.28–0.42 s. A 12 s clip takes 0.22 s with GigaAM against 0.35 s with Whisper large-v3-turbo.

Footprint: `model.safetensors` is 486 MB plus a 5.4 MB VAD, and the torch CUDA dependencies take about 2.5 GB on disk. CPU mode works, but it is slower; accuracy is the same.

## Privacy

Everything stays local: audio is recorded on the machine, sent to a loopback HTTP endpoint and recognized there; audio and text never leave the computer. The only outbound traffic is the one-time model download from huggingface.co during setup, with telemetry disabled (`HF_HUB_DISABLE_TELEMETRY=1`). After that the worker runs with `local_files_only=True` and `HF_HUB_OFFLINE=1`, and no network access is used.

## Uninstall

```
dsh plugin --profile desktop remove dsh-speech-gigaam-v4
```

Alternatively, disable the bundle in Plugins. To reclaim disk space, delete `~/.dsh/speech-to-text/gigaam-v4-venv` and `~/.dsh/speech-to-text/gigaam-v4-rnnt` manually.

## Development

- `node test/test-paths.mjs` — path resolution checks; no dependencies beyond Node.
- `python gigaam_server.py --check` — JSON report about the Python runtime (versions, CUDA).
- `python test/e2e-worker.py <recording.wav>` — starts the worker the same way DSH does, checks the 401 path and transcribes the recording. Needs the venv and the model from `setup.ps1` / `setup.sh`; override locations with `GIGAAM_TEST_PYTHON`, `GIGAAM_TEST_MODEL`, `GIGAAM_TEST_CACHE`, `GIGAAM_TEST_WORK`, `GIGAAM_TEST_DEVICE`.
- The CI workflow (`.github/workflows/checks.yml`) runs the JavaScript/Python syntax checks, the path tests and validates the manifests, locales and SVG assets.

## License & credits

Plugin code (`dsh-speech-gigaam-v4` 1.0.0): MIT. Model [ai-sage/GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4): MIT. Uses `transformers`, `torch` and `huggingface_hub`. Thanks to SberDevices and ai-sage for GigaAM.

---

Russian version: [README.ru.md](README.ru.md).
