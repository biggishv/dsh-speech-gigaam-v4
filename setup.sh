#!/usr/bin/env bash
#
# Installs the local GigaAM-v4 speech-to-text runtime for the DeepSeek Harness plugin.
#
# Creates a Python virtual environment, installs PyTorch (CUDA 12.1 build by
# default on Linux; CPU build on macOS) and the runtime dependencies, verifies
# the Python worker with --check, and downloads the ai-sage/GigaAM-v4
# (revision rnnt) model.
#
# Nothing is written to the DSH profile, shell startup files, or system
# directories; root rights are not required. Running the script again is safe:
# an existing venv and an already downloaded model are reused.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CPU=0
FORCE=0
SKIP_MODEL=0
VENV_PATH=""
MODEL_PATH=""
PYTHON_BIN=""

usage() {
  cat <<'EOF'
Install the local GigaAM-v4 speech-to-text runtime for the DeepSeek Harness plugin.

Usage: ./setup.sh [options]

Options:
  --cpu           Install the CPU-only PyTorch build instead of CUDA 12.1.
  --venv PATH     Virtual environment location.
                  Default: $HOME/.dsh/speech-to-text/gigaam-v4-venv
  --model PATH    Model directory.
                  Default: $HOME/.dsh/speech-to-text/gigaam-v4-rnnt
  --skip-model    Do not download the model; only prepare the runtime.
  --force         Recreate the virtual environment (also allows an
                  unsupported Python version).
  --python BIN    Explicit Python interpreter used to create the venv.
  -h, --help      Show this help and exit.

Supported Python versions: 3.10, 3.11, 3.12.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cpu)
      CPU=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --skip-model)
      SKIP_MODEL=1
      shift
      ;;
    --venv)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "error: --venv requires a path" >&2
        exit 2
      fi
      VENV_PATH="$2"
      shift 2
      ;;
    --model)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "error: --model requires a path" >&2
        exit 2
      fi
      MODEL_PATH="$2"
      shift 2
      ;;
    --python)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        echo "error: --python requires an executable" >&2
        exit 2
      fi
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      echo "error: unknown option: $1" >&2
      echo "Run ./setup.sh --help for usage." >&2
      exit 2
      ;;
  esac
done

if [ "$#" -gt 0 ]; then
  echo "error: unexpected argument: $1" >&2
  exit 2
fi

# --- Target locations -------------------------------------------------------

if [ -z "$VENV_PATH" ] || [ -z "$MODEL_PATH" ]; then
  # Same rule as lib/paths.js: DSH_HOME wins over $HOME/.dsh.
  if [ -n "${DSH_HOME:-}" ]; then
    SPEECH_ROOT="$DSH_HOME/speech-to-text"
  elif [ -z "${HOME:-}" ]; then
    echo "error: neither DSH_HOME nor HOME is set. Pass --venv and --model explicitly." >&2
    exit 1
  else
    SPEECH_ROOT="$HOME/.dsh/speech-to-text"
  fi
fi
if [ -z "$VENV_PATH" ]; then
  VENV_PATH="$SPEECH_ROOT/gigaam-v4-venv"
fi
if [ -z "$MODEL_PATH" ]; then
  MODEL_PATH="$SPEECH_ROOT/gigaam-v4-rnnt"
fi

# --- Platform defaults ------------------------------------------------------

UNAME_S="$(uname -s)"
if [ "$CPU" -eq 0 ] && [ "$UNAME_S" = "Darwin" ]; then
  echo "macOS has no CUDA support; using the CPU PyTorch build."
  CPU=1
fi

echo "Runtime location: $VENV_PATH"
echo "Model location:   $MODEL_PATH"

# --- Python discovery -------------------------------------------------------

python_version() {
  "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null
}

if [ -n "$PYTHON_BIN" ]; then
  CANDIDATES=("$PYTHON_BIN")
else
  CANDIDATES=(python3.12 python3.11 python3.10 python3 python)
fi

FOUND_PYTHON=""
FOUND_VERSION=""
for candidate in "${CANDIDATES[@]}"; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if ver="$(python_version "$candidate")" && [ -n "$ver" ]; then
      FOUND_PYTHON="$candidate"
      FOUND_VERSION="$ver"
      break
    fi
  fi
done

if [ -z "$FOUND_PYTHON" ]; then
  if [ -n "$PYTHON_BIN" ]; then
    echo "error: cannot run the Python interpreter: $PYTHON_BIN" >&2
    echo "Pass a valid Python 3.10-3.12 executable with --python." >&2
  else
    echo "error: Python 3.10-3.12 not found (tried: python3.12, python3.11, python3.10, python3, python)." >&2
    echo "Install Python from https://www.python.org/downloads/ or pass --python <path>." >&2
  fi
  exit 1
fi

echo "Using Python $FOUND_VERSION: $FOUND_PYTHON"

case "$FOUND_VERSION" in
  3.10|3.11|3.12)
    ;;
  *)
    echo "warning: Python $FOUND_VERSION is outside the supported range 3.10-3.12; the pinned PyTorch 2.5.1 wheels are not guaranteed for it." >&2
    if [ "$FORCE" -ne 1 ]; then
      echo "error: unsupported Python version $FOUND_VERSION. Install Python 3.10-3.12, or pass --force to continue anyway." >&2
      exit 1
    fi
    ;;
esac

if [ "$CPU" -eq 0 ] && [ "$UNAME_S" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "note: nvidia-smi was not found; installing the CUDA build anyway (it also runs on CPU). Use --cpu for a smaller download."
fi

# --- Virtual environment ----------------------------------------------------

VENV_PYTHON="$VENV_PATH/bin/python"

if [ "$FORCE" -eq 1 ] && [ -d "$VENV_PATH" ]; then
  if [ -f "$VENV_PATH/pyvenv.cfg" ]; then
    echo "Recreating virtual environment: $VENV_PATH"
    rm -rf -- "$VENV_PATH"
  else
    echo "warning: $VENV_PATH exists but does not look like a virtual environment; leaving it in place." >&2
  fi
fi

if [ -x "$VENV_PYTHON" ]; then
  echo "Using existing virtual environment: $VENV_PATH"
else
  echo "Creating virtual environment: $VENV_PATH"
  if ! "$FOUND_PYTHON" -m venv "$VENV_PATH"; then
    echo "error: failed to create the virtual environment: $VENV_PATH" >&2
    exit 1
  fi
fi

if [ ! -x "$VENV_PYTHON" ]; then
  echo "error: the virtual environment does not contain a Python interpreter: $VENV_PYTHON" >&2
  exit 1
fi

# --- pip --------------------------------------------------------------------

echo "Checking pip in the virtual environment..."
if ! "$VENV_PYTHON" -m pip --version >/dev/null 2>&1; then
  echo "pip is missing from the virtual environment; bootstrapping it with ensurepip."
  if ! "$VENV_PYTHON" -m ensurepip --upgrade; then
    echo "error: failed to bootstrap pip in the virtual environment (ensurepip)." >&2
    exit 1
  fi
fi

echo "Upgrading pip..."
if ! "$VENV_PYTHON" -m pip install --upgrade --disable-pip-version-check pip >/dev/null; then
  echo "warning: could not upgrade pip (no network?); continuing with the bundled version." >&2
fi

# --- Dependencies -----------------------------------------------------------

if [ "$CPU" -eq 1 ]; then
  REQUIREMENTS="$SCRIPT_DIR/requirements-cpu.txt"
  TORCH_BUILD="CPU"
else
  REQUIREMENTS="$SCRIPT_DIR/requirements-cuda.txt"
  TORCH_BUILD="CUDA 12.1"
fi

if [ ! -f "$REQUIREMENTS" ]; then
  echo "error: requirements file not found: $REQUIREMENTS" >&2
  exit 1
fi

echo "Installing Python dependencies ($TORCH_BUILD PyTorch build)."
echo "This downloads a few gigabytes and can take several minutes..."
if ! "$VENV_PYTHON" -m pip install --disable-pip-version-check -r "$REQUIREMENTS"; then
  echo "error: dependency installation failed. Check the network connection or proxy settings, then re-run this script." >&2
  exit 1
fi

# --- Runtime check ----------------------------------------------------------

SERVER_SCRIPT="$SCRIPT_DIR/gigaam_server.py"
if [ ! -f "$SERVER_SCRIPT" ]; then
  echo "error: worker script not found: $SERVER_SCRIPT" >&2
  exit 1
fi

echo "Verifying the runtime (gigaam_server.py --check)..."
if ! "$VENV_PYTHON" "$SERVER_SCRIPT" --check; then
  echo "error: runtime check failed. Fix the error printed above (a missing NVIDIA driver or a broken package install is the usual cause), then re-run this script." >&2
  exit 1
fi
echo "Runtime check passed."

# --- Model ------------------------------------------------------------------

MODEL_FILE="$MODEL_PATH/model.safetensors"
MODEL_STATUS="$MODEL_PATH"

if [ "$SKIP_MODEL" -eq 1 ]; then
  MODEL_STATUS="skipped (--skip-model)"
  echo "Skipping the model download (--skip-model)."
elif [ -f "$MODEL_FILE" ]; then
  echo "Model already present, skipping: $MODEL_PATH"
else
  echo "Downloading ai-sage/GigaAM-v4 (revision rnnt) to $MODEL_PATH ..."
  if ! "$VENV_PYTHON" "$SERVER_SCRIPT" --download "$MODEL_PATH"; then
    echo "error: model download failed. Check the network connection or proxy settings, then re-run this script." >&2
    exit 1
  fi
  if [ ! -f "$MODEL_FILE" ]; then
    echo "error: the download finished but $MODEL_FILE was not found. Check the model folder and re-run this script." >&2
    exit 1
  fi
fi

# --- Summary ----------------------------------------------------------------

if [ -t 1 ]; then
  GREEN=$'\033[32m'
  CYAN=$'\033[36m'
  YELLOW=$'\033[33m'
  RESET=$'\033[0m'
else
  GREEN=""
  CYAN=""
  YELLOW=""
  RESET=""
fi

printf '\n%sGigaAM-v4 local speech-to-text runtime is ready.%s\n\n' "$GREEN" "$RESET"
printf '  venv   : %s\n' "$VENV_PATH"
printf '  model  : %s\n' "$MODEL_STATUS"
printf '  python : %s (%s)\n' "$FOUND_PYTHON" "$FOUND_VERSION"
printf '\n%sNext steps:%s\n' "$CYAN" "$RESET"
printf '  1. Install this plugin bundle into DeepSeek Harness, for example:\n'
printf '       dsh plugin --profile desktop add link:<absolute-path-to-this-folder>\n'
printf '     (or install the published npm package once it is available).\n'
printf '  2. Enable the official bundle @deepseek-ai/dsh-experimental-voice-input-bundle in DSH.\n'
printf '  3. Open Settings -> Voice input and select the "GigaAM-v4 RNN-T (local GPU)" provider.\n'
printf '\n%sNote:%s if DSH sandboxes file access, set hfCache and workDir in the provider settings\n' "$YELLOW" "$RESET"
printf '      to a folder inside your project (for example <project>/.dsh-gigaam).\n'
