#!/bin/bash

# ==============================================================================
# llm.asm Setup & Run Script
# Based on the unofficial setup guide for Alexey Fateev's llm.asm
#  chmod +x setup_and_run_llm_asm.sh
#   ./setup_and_run_llm_asm.sh
# ==============================================================================

# Colors for terminal output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

REPO_URL="https://github.com/alesha-pro/llm.asm.git"
REPO_DIR="llm.asm"
MODEL_DIR="models/qwen3-0.6b-bf16"
CONVERTED_MODEL="models/qwen3-0.6b-q8_0.asmbin"

echo -e "${CYAN}=========================================================${NC}"
echo -e "${CYAN}       llm.asm (24KB AI OS) Setup & Run Script           ${NC}"
echo -e "${CYAN}=========================================================${NC}"

# --- 1. Pre-flight Checks (Section 01) ---
echo -e "\n${YELLOW}[1/6] Checking system prerequisites...${NC}"

# Check CPU features (AVX2, FMA, F16C)
CPU_FEATURES=$(grep -o -w 'avx2\|fma\|f16c' /proc/cpuinfo | sort -u | tr '\n' ' ')
if [[ ! "$CPU_FEATURES" == *"avx2"* ]] || [[ ! "$CPU_FEATURES" == *"fma"* ]] || [[ ! "$CPU_FEATURES" == *"f16c"* ]]; then
    echo -e "${RED}Error: Your CPU lacks AVX2, FMA, or F16C support.${NC}"
    echo -e "${RED}This project requires an Intel Core 4th gen (Haswell, 2013) or newer, or AMD Excavator/Ryzen.${NC}"
    exit 1
fi
echo -e "${GREEN}✓ CPU features (AVX2, FMA, F16C) supported.${NC}"

# Check Disk Space (Need ~3GB)
AVAILABLE_DISK=$(df -P . | awk 'NR==2 {print $4}')
REQUIRED_DISK=3145728 # 3GB in KB
if [ "$AVAILABLE_DISK" -lt "$REQUIRED_DISK" ]; then
    echo -e "${RED}Error: Not enough disk space. You need at least 3 GB free.${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Disk space (>= 3GB) available.${NC}"

# Check RAM (Need ~2GB)
AVAILABLE_RAM=$(free -m | awk 'NR==2 {print $2}')
if [ "$AVAILABLE_RAM" -lt 2048 ]; then
    echo -e "${YELLOW}⚠ Warning: You have less than 2GB of total RAM. The AI OS requires 2GB to run properly.${NC}"
else
    echo -e "${GREEN}✓ RAM (>= 2GB) available.${NC}"
fi

# --- 2. Install Dependencies (Section 02.1 & Way 2/3 requirements) ---
echo -e "\n${YELLOW}[2/6] Installing system dependencies...${NC}"
sudo apt update
sudo apt install -y git make nasm binutils python3-venv \
    qemu-system-x86 grub-pc-bin grub-efi-amd64-bin grub-common mtools xorriso

# --- 3. Clone Repository (Section 02.2) ---
echo -e "\n${YELLOW}[3/6] Cloning llm.asm repository...${NC}"
if [ ! -d "$REPO_DIR" ]; then
    git clone "$REPO_URL"
else
    echo "Repository already exists. Skipping clone."
fi
cd "$REPO_DIR"

# --- 4. Setup Python & Download Model (Section 02.3) ---
echo -e "\n${YELLOW}[4/6] Setting up Python environment and downloading Qwen3-0.6B...${NC}"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip
pip install numpy huggingface_hub

if [ ! -d "$MODEL_DIR" ]; then
    hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json --local-dir "$MODEL_DIR"
else
    echo "Model already downloaded. Skipping."
fi

# --- 5. Convert Model & Build (Section 02.4 & 02.5) ---
echo -e "\n${YELLOW}[5/6] Converting model and building binaries...${NC}"
if [ ! -f "$CONVERTED_MODEL" ]; then
    python3 scripts/export_weights.py --model-dir "$MODEL_DIR" \
      --out "$CONVERTED_MODEL" --scale-dtype fp16
else
    echo "Converted model already exists. Skipping."
fi

make inference os
echo -e "${GREEN}✓ Build complete!${NC}"

# --- 6. Interactive Run Menu ---
show_menu() {
    echo -e "\n${CYAN}=========================================================${NC}"
    echo -e "${CYAN}              Choose how to run llm.asm                  ${NC}"
    echo -e "${CYAN}=========================================================${NC}"
    echo "1) Way 1: Run 14 KB app on Linux (Easiest, Chat mode)"
    echo "2) Way 2: Boot 24 KB OS in QEMU VM (Terminal mode, No underlying OS)"
    echo "3) Way 3: Build Bootable ISO (For VM hosts like Proxmox)"
    echo "4) Exit"
    echo -e "${CYAN}---------------------------------------------------------${NC}"
    read -p "Enter choice [1-4]: " choice
}

while true; do
    show_menu
    case $choice in
        1)
            echo -e "\n${GREEN}Starting Way 1: Linux App (Chat)...${NC}"
            echo -e "${YELLOW}Type /quit or press Ctrl-D to exit.${NC}"
            ./build/asm-llm -m "$CONVERTED_MODEL" --chat -t $(nproc)
            ;;
        2)
            echo -e "\n${GREEN}Starting Way 2: QEMU VM Boot...${NC}"
            KVM_FLAG=""
            if [ -e /dev/kvm ]; then
                KVM_FLAG="-enable-kvm"
            else
                echo -e "${YELLOW}⚠ Warning: /dev/kvm not found. Running without KVM will be extremely slow (0.08 tok/s).${NC}"
                echo -e "${YELLOW}Please enable virtualization (VT-x/AMD-V) in BIOS for best performance.${NC}"
            fi
            echo -e "${YELLOW}Press Ctrl-A, then X to exit QEMU.${NC}"
            qemu-system-x86_64 $KVM_FLAG -cpu host -m 2G -smp $(nproc) \
              -kernel build/asm-llm-os.elf \
              -initrd "$CONVERTED_MODEL" \
              -nographic
            ;;
        3)
            echo -e "\n${GREEN}Building Way 3: Bootable ISO...${NC}"
            make os-iso MODEL="$CONVERTED_MODEL"
            echo -e "\n${GREEN}✓ ISO created at build/asm-llm-os.iso${NC}"
            echo -e "${YELLOW}You can test it in QEMU with:${NC}"
            echo "qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp \$(nproc) -cdrom build/asm-llm-os.iso -vga std -serial stdio"
            ;;
        4)
            echo "Exiting script. Goodbye!"
            break
            ;;
        *)
            echo -e "${RED}Invalid option. Please try again.${NC}"
            ;;
    esac
done
