#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  Inkling 2 Mini (BF16/FP16-equivalent) installer for llama.cpp
#  Tested on: Ubuntu / Debian-based Linux distributions
# running on mac pro/ mac mini with 64gb ram / dell alienware r12
# ============================================================

# ---------- Configuration ----------
MODEL_REPO="ggml-org/Inkling-2-Mini-GGUF"
MODEL_FILE="Inkling-2-Mini-BF16.gguf"
MMPROJ_FILE="mmproj-Inkling-2-Mini-F16.gguf"   # vision projector (optional)
MODEL_DIR="${HOME}/models/inkling-2-mini"
LLAMA_DIR="${HOME}/llama.cpp"
VISION=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --vision)
            VISION=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--vision]"
            exit 1
            ;;
    esac
done

# ---------- Helper functions ----------
log() { echo -e "\033[1;34m[INFO]\033[0m $*"; }
err() { echo -e "\033[1;31m[ERROR]\033[0m $*" >&2; }

# ---------- 1. Install system dependencies ----------
log "Installing system dependencies (git, cmake, build tools, wget)..."
if command -v apt-get &>/dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq git cmake build-essential wget curl
elif command -v dnf &>/dev/null; then
    sudo dnf install -y git cmake gcc-c++ make wget curl
elif command -v pacman &>/dev/null; then
    sudo pacman -S --noconfirm git cmake base-devel wget curl
else
    err "Unsupported package manager. Please install git, cmake, build-essential, wget, curl manually."
    exit 1
fi

# ---------- 2. Clone and build llama.cpp ----------
if [[ ! -d "${LLAMA_DIR}" ]]; then
    log "Cloning llama.cpp into ${LLAMA_DIR}..."
    git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
else
    log "llama.cpp already exists at ${LLAMA_DIR}, pulling latest..."
    git -C "${LLAMA_DIR}" pull --ff-only
fi

log "Building llama.cpp (this may take a few minutes)..."
cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${LLAMA_DIR}/build" -j"$(nproc)"

# ---------- 3. Create model directory ----------
mkdir -p "${MODEL_DIR}"

# ---------- 4. Download the BF16 model ----------
MODEL_URL="https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}"
MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"

if [[ -f "${MODEL_PATH}" ]]; then
    log "Model file already exists: ${MODEL_PATH}"
else
    log "Downloading ${MODEL_FILE} (~52 GB) from Hugging Face..."
    wget --progress=bar:force:noscroll -O "${MODEL_PATH}" "${MODEL_URL}"
fi

# ---------- 5. Optionally download vision projector ----------
MMPROJ_PATH=""
if [[ "${VISION}" == true ]]; then
    MMPROJ_URL="https://huggingface.co/${MODEL_REPO}/resolve/main/${MMPROJ_FILE}"
    MMPROJ_PATH="${MODEL_DIR}/${MMPROJ_FILE}"
    if [[ -f "${MMPROJ_PATH}" ]]; then
        log "Vision projector already exists: ${MMPROJ_PATH}"
    else
        log "Downloading vision projector ${MMPROJ_FILE} (~640 MB)..."
        wget --progress=bar:force:noscroll -O "${MMPROJ_PATH}" "${MMPROJ_URL}"
    fi
fi

# ---------- 6. Verify build ----------
LLAMA_CLI="${LLAMA_DIR}/build/bin/llama-cli"
if [[ ! -x "${LLAMA_CLI}" ]]; then
    err "llama-cli not found. Build may have failed."
    exit 1
fi
log "llama.cpp built successfully: ${LLAMA_CLI}"

# ---------- 7. Print run instructions ----------
cat <<EOF

============================================================
  Installation complete!
============================================================
Model location : ${MODEL_PATH}
llama.cpp path : ${LLAMA_DIR}

Basic inference (text only):
  ${LLAMA_CLI} -m "${MODEL_PATH}" -p "Hello, how are you?" -n 256

Interactive chat:
  ${LLAMA_CLI} -m "${MODEL_PATH}" -i -p "You are a helpful assistant."

EOF

if [[ "${VISION}" == true ]]; then
    cat <<EOF
Multimodal inference (text + image):
  ${LLAMA_CLI} -m "${MODEL_PATH}" \\
    --mmproj "${MMPROJ_PATH}" \\
    --image /path/to/image.jpg \\
    -p "Describe this image." -n 256

EOF
fi

cat <<EOF
Notes:
- The BF16 model is large (~52 GB). Ensure you have enough RAM/VRAM.
- For GPU acceleration, add "-ngl 99" (NVIDIA) or build with CUDA/ROCm support.
- For server mode, use:
    ${LLAMA_DIR}/build/bin/llama-server -m "${MODEL_PATH}" --host 0.0.0.0 --port 8080
============================================================
EOF
