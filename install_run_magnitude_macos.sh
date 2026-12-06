#!/bin/bash

# ==============================================================================
# Magnitude Local Setup Script for macOS
# Repo: https://github.com/magnitudedev/magnitude
# ==============================================================================

set -e # Exit immediately if a command exits with a non-zero status

echo " Starting Magnitude setup for macOS..."

# 1. OS Check
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo " Error: This script is designed for macOS only."
    exit 1
fi
echo " macOS detected."

# 2. Installation
if command -v magnitude &> /dev/null; then
    echo " Magnitude CLI is already installed. Checking for updates..."
    magnitude update check || true
else
    echo " Downloading and installing Magnitude CLI..."
    # The official installer automatically detects Apple Silicon vs Intel
    curl -fsSL https://magnitude.dev/install.sh | sh
    echo " Magnitude CLI installed successfully."
fi

# 3. PATH Configuration
MAG_BIN="$HOME/.magnitude/bin"
if [[ ":$PATH:" != *":$MAG_BIN:"* ]]; then
    echo " Adding Magnitude to your shell PATH..."
    if [[ -n "$ZSH_VERSION" ]] || [[ -f "$HOME/.zshrc" ]]; then
        echo 'export PATH="$HOME/.magnitude/bin:$PATH"' >> "$HOME/.zshrc"
        export PATH="$MAG_BIN:$PATH"
        echo " Updated ~/.zshrc"
    elif [[ -f "$HOME/.bash_profile" ]]; then
        echo 'export PATH="$HOME/.magnitude/bin:$PATH"' >> "$HOME/.bash_profile"
        export PATH="$MAG_BIN:$PATH"
        echo " Updated ~/.bash_profile"
    elif [[ -f "$HOME/.bashrc" ]]; then
        echo 'export PATH="$HOME/.magnitude/bin:$PATH"' >> "$HOME/.bashrc"
        export PATH="$MAG_BIN:$PATH"
        echo " Updated ~/.bashrc"
    else
        echo " Could not find a shell profile to update. Please add ~/.magnitude/bin to your PATH manually."
    fi
fi

# 4. Verification
if ! command -v magnitude &> /dev/null; then
    echo " Error: Magnitude not found in PATH."
    echo "Please open a new terminal or run: source ~/.zshrc (or ~/.bash_profile)"
    exit 1
fi

echo " Magnitude $(magnitude --version) is ready."

# 5. Interactive Model Setup
echo ""
echo "========================================================================"
echo " Analyzing your hardware to recommend the best local models..."
echo "========================================================================"
echo " Note: If this is your first time, Magnitude will profile your hardware."
magnitude models recommend

echo ""
read -p "Would you like to download a recommended model now? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    read -p "Enter the Model ID (e.g., qwen2.5-7b-instruct-q4_k_m): " MODEL_ID
    if [[ -n "$MODEL_ID" ]]; then
        echo " Downloading $MODEL_ID ... (this may take a few minutes depending on size)"
        magnitude models pull "$MODEL_ID"
        echo " Download complete!"
        echo " Loading model into memory..."
        magnitude models load "$MODEL_ID"
    else
        echo " No Model ID provided. Skipping download."
    fi
else
    echo " Skipping model download. You can do this later."
fi

echo ""
echo "========================================================================"
echo " Setup Complete!"
echo "========================================================================"
echo " To start the Magnitude inference service, run:"
echo "   magnitude serve"
echo ""
echo " To check service and model status, run:"
echo "   magnitude status"
echo ""
echo " For a graphical interface, you can install the Desktop App instead:"
echo "   curl -fsSL https://magnitude.dev/install.sh | sh -s -- --desktop"
echo ""
echo " Full Documentation: https://docs.magnitude.dev"
echo "========================================================================"
#    chmod +x install-magnitude.sh
#       ./install-magnitude.sh
#         magnitude serve
#      http://127.0.0.1:10100/models
