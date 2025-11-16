#!/bin/bash

# ViNT Training Setup and Execution Script
# This script sets up the environment, creates a test dataset, and trains the model

set -e  # Exit on error

echo "======================================"
echo "ViNT Training Setup Script"
echo "======================================"
echo ""

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check if virtual environment exists
if [ ! -d "vint_env" ]; then
    echo "Error: Virtual environment not found!"
    echo "Please run: python3 -m venv vint_env"
    exit 1
fi

# Activate virtual environment
echo "[1/6] Activating virtual environment..."
source vint_env/bin/activate

# Install vint_train package
echo ""
echo "[2/6] Installing vint_train package..."
pip install -e train/ > /dev/null 2>&1

# Check if test dataset exists
if [ ! -d "datasets/test_dataset" ]; then
    echo ""
    echo "[3/6] Creating synthetic test dataset..."
    python create_test_dataset.py --num_train 15 --num_test 5 --traj_length 25
else
    echo ""
    echo "[3/6] Test dataset already exists, skipping creation..."
fi

# Install additional dependencies if not already installed
echo ""
echo "[4/6] Installing additional dependencies..."
pip install --quiet \
    efficientnet-pytorch \
    warmup-scheduler \
    diffusers==0.11.1 \
    lmdb \
    vit-pytorch \
    positional-encodings \
    wandb 2>&1 | grep -v "WARNING: The directory"

# Install gradual warmup scheduler
if ! python -c "import warmup_scheduler" 2>/dev/null; then
    echo "Installing pytorch-gradual-warmup-lr..."
    pip install --quiet git+https://github.com/ildoonet/pytorch-gradual-warmup-lr.git
fi

# Check if diffusion_policy is installed (optional, needed for NoMaD)
echo ""
echo "[5/6] Checking diffusion_policy (needed for NoMaD models)..."
if [ ! -d "diffusion_policy" ]; then
    echo "diffusion_policy not found. To use NoMaD models, run:"
    echo "  git clone https://github.com/real-stanford/diffusion_policy.git"
    echo "  pip install -e diffusion_policy/"
    echo "Continuing without it (ViNT and GNM models will still work)..."
else
    if ! python -c "import diffusion_policy" 2>/dev/null; then
        echo "Installing diffusion_policy..."
        pip install -e diffusion_policy/ > /dev/null 2>&1
    fi
    echo "diffusion_policy is installed."
fi

# Start training
echo ""
echo "[6/6] Starting training..."
echo ""
echo "Training with config: train/config/vint_simple.yaml"
echo "Logs will be saved to: train/logs/vint-training/"
echo ""
echo "Press Ctrl+C to stop training"
echo "======================================"
echo ""

cd train
python train.py -c config/vint_simple.yaml

echo ""
echo "======================================"
echo "Training completed!"
echo ""
echo "To test your model in simulation, run:"
echo "  python simulate_navigation.py \\"
echo "    --model train/logs/vint-training/<run_name>/latest.pth \\"
echo "    --config train/config/vint_simple.yaml"
echo "======================================"
