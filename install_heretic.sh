#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo " Starting Heretic installation script..."

# 1. Check for Python 3.10+
if ! command -v python3 &> /dev/null; then
    echo " Python 3 is not installed. Please install Python 3.10 or higher."
    exit 1
fi

PYTHON_VERSION_CHECK=$(python3 -c "import sys; print(1) if sys.version_info >= (3, 10) else print(0)")
if [ "$PYTHON_VERSION_CHECK" -eq 0 ]; then
    echo " Python version must be 3.10 or higher."
    python3 --version
    exit 1
fi
echo "Python $(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")') detected."

# 2. Check for git
if ! command -v git &> /dev/null; then
    echo " Git is not installed. Please install git."
    exit 1
fi
echo "Git detected."

# 3. Setup installation directory
INSTALL_DIR="${HERETIC_INSTALL_DIR:-$HOME/heretic}"
echo "📂 Installing Heretic to: $INSTALL_DIR"

if [ -d "$INSTALL_DIR" ]; then
    echo " Directory $INSTALL_DIR already exists."
    read -p "Do you want to remove it and reinstall? (y/N): " OVERWRITE
    if [[ "$OVERWRITE" != "y" && "$OVERWRITE" != "Y" ]]; then
        echo " Installation aborted."
        exit 1
    fi
    rm -rf "$INSTALL_DIR"
fi

# 4. Clone the repository
echo "Cloning Heretic repository from GitHub..."
git clone https://github.com/p-e-w/heretic.git "$INSTALL_DIR"
cd "$INSTALL_DIR"

# 5. Create and activate a virtual environment
echo " Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# 6. Upgrade pip
echo " Upgrading pip..."
pip install --upgrade pip

# 7. Check for PyTorch (Required by Heretic)
echo "🔍 Checking for PyTorch..."
if ! python3 -c "import torch; print(torch.__version__)" &> /dev/null; then
    echo " PyTorch is not installed."
    echo "Heretic requires PyTorch 2.6+ installed as appropriate for your hardware."
    echo " Visit https://pytorch.org/get-started/locally/ for CUDA/ROCm/MPS installation instructions."
    echo ""
    read -p "Do you want to install the CPU-only version of PyTorch now? (y/N): " INSTALL_TORCH
    if [[ "$INSTALL_TORCH" == "y" || "$INSTALL_TORCH" == "Y" ]]; then
        echo " Installing CPU-only PyTorch..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    else
        echo " Skipping PyTorch installation. Please install it manually to use Heretic."
    fi
else
    echo " PyTorch $(python3 -c 'import torch; print(torch.__version__)') detected."
fi

# 8. Install Heretic from the cloned repository
echo "Installing Heretic and its dependencies..."
pip install -e .

# 9. Verify installation
echo " Verifying installation..."
heretic --help

echo ""
echo " Installation complete!"
echo "============================================================"
echo "To use Heretic, activate the virtual environment by running:"
echo "  source $INSTALL_DIR/venv/bin/activate"
echo ""
echo "Then run Heretic with a model, for example:"
echo "  heretic Qwen/Qwen3-4B-Instruct-2507"
echo ""
echo "For more information, visit: https://github.com/p-e-w/heretic"
echo "============================================================"


#  installation steps 
#   chmod +x install_heretic.sh
#      ./install_heretic.sh


# post installation steps 
#source ~/heretic/venv/bin/activate
#heretic <your-model-name>

