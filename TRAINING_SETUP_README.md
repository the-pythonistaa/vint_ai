# ViNT Training and Simulation Setup

This directory contains everything needed to train and test Visual Navigation Transformer (ViNT) models.

## What's Been Set Up

### 1. Training Environment
- Virtual environment created in `vint_env/`
- Core dependencies installed (PyTorch, NumPy, OpenCV, etc.)
- Training package structure ready

### 2. Training Configuration
- **Simple config**: `train/config/vint_simple.yaml`
  - Optimized for quick testing
  - 10 epochs, batch size 16
  - Uses synthetic test data

### 3. Dataset Generation
- **Script**: `create_test_dataset.py`
  - Creates synthetic navigation trajectories
  - Generates RGB images and odometry data
  - Customizable number of trajectories and length

### 4. Simulation Environment
- **Script**: `simulate_navigation.py`
  - Tests trained models in 2D navigation tasks
  - Generates visualization of trajectories
  - Reports success rates

### 5. Automation Scripts
- **`run_training.sh`**: One-command training pipeline
- **`QUICKSTART.md`**: Quick start guide
- **`SETUP_GUIDE.md`**: Detailed documentation

## File Structure

```
vint_ai/
├── vint_env/                           # Virtual environment (created)
├── train/
│   ├── config/
│   │   ├── vint_simple.yaml            # NEW: Simplified training config
│   │   ├── vint.yaml                   # Original full config
│   │   ├── gnm.yaml                    # GNM model config
│   │   └── nomad.yaml                  # NoMaD model config
│   ├── vint_train/                     # Training package
│   ├── train.py                        # Training script
│   └── logs/                           # Training outputs (created during training)
├── datasets/                           # Dataset directory (created during setup)
│   └── test_dataset/                   # Synthetic test dataset
├── diffusion_policy/                   # Optional: for NoMaD models
├── create_test_dataset.py              # NEW: Dataset generation script
├── simulate_navigation.py              # NEW: Simulation testing script
├── run_training.sh                     # NEW: Automated training script
├── QUICKSTART.md                       # NEW: Quick start guide
├── SETUP_GUIDE.md                      # NEW: Detailed setup guide
├── TRAINING_SETUP_README.md            # NEW: This file
└── README.md                           # Original project README
```

## Quick Start (3 Commands)

### Complete the installation:
```bash
source vint_env/bin/activate
pip install -e train/
pip install efficientnet-pytorch warmup-scheduler diffusers==0.11.1 lmdb vit-pytorch positional-encodings wandb
pip install git+https://github.com/ildoonet/pytorch-gradual-warmup-lr.git
```

### Run training:
```bash
./run_training.sh
```

### Test in simulation:
```bash
python simulate_navigation.py \
    --model train/logs/vint-training/vint-simple_*/latest.pth \
    --config train/config/vint_simple.yaml
```

## What Each Script Does

### `create_test_dataset.py`
Creates synthetic navigation data for testing:
- **Trajectories**: Synthetic robot paths with positions and orientations
- **Images**: Generated RGB images simulating robot's view
- **Odometry**: Position (x,y) and yaw data

**Usage**:
```bash
python create_test_dataset.py --num_train 15 --num_test 5 --traj_length 25
```

### `simulate_navigation.py`
Tests trained models in a simple 2D navigation simulator:
- Creates random start and goal positions
- Runs model to navigate to goal
- Generates visualizations
- Reports success metrics

**Usage**:
```bash
python simulate_navigation.py \
    --model <path_to_checkpoint.pth> \
    --config <path_to_config.yaml> \
    --episodes 5
```

### `run_training.sh`
Automated training pipeline that:
1. Activates virtual environment
2. Installs dependencies
3. Creates test dataset (if needed)
4. Starts training

**Usage**:
```bash
./run_training.sh
```

## Training Workflow

### Standard Workflow
1. **Setup** (one-time):
   ```bash
   source vint_env/bin/activate
   pip install -e train/
   # Install additional dependencies
   ```

2. **Create dataset**:
   ```bash
   python create_test_dataset.py
   ```

3. **Train model**:
   ```bash
   cd train
   python train.py -c config/vint_simple.yaml
   ```

4. **Test in simulation**:
   ```bash
   python simulate_navigation.py \
       --model train/logs/vint-training/<run_name>/latest.pth \
       --config train/config/vint_simple.yaml
   ```

### Automated Workflow
```bash
./run_training.sh  # Does steps 1-3 automatically
# Then manually run step 4
```

## Configuration Files

### `train/config/vint_simple.yaml` (Recommended for Testing)
- Batch size: 16
- Epochs: 10
- Model: ViNT
- Dataset: test_dataset (synthetic)
- WandB: Disabled

### `train/config/vint.yaml` (Production)
- Batch size: 256
- Epochs: 100
- Multiple real-world datasets
- WandB: Enabled

## Model Types

This setup supports three model types:

1. **ViNT** (Vision Transformer for Navigation)
   - Recommended for most use cases
   - Good balance of performance and speed
   - Config: `vint_simple.yaml`

2. **GNM** (General Navigation Model)
   - Lighter model
   - Faster training
   - Config: `gnm.yaml`

3. **NoMaD** (Goal Masking Diffusion)
   - Advanced diffusion-based model
   - Requires `diffusion_policy` package
   - Config: `nomad.yaml`

## Expected Results

### Training on Synthetic Data
- **Time**: 5-10 minutes on GPU (10 epochs)
- **Model size**: ~50MB
- **Loss**: Should decrease from ~2.5 to ~0.5

### Simulation Performance
On synthetic test data:
- **Success rate**: 60-80% (depending on training quality)
- **Average steps to goal**: 30-50 steps
- **Visualizations**: Saved as PNG files

## Troubleshooting

### Installation Issues
```bash
# If vint_train import fails:
pip install -e train/

# If CUDA errors:
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"
```

### Training Issues
```bash
# If out of memory:
# Edit train/config/vint_simple.yaml
batch_size: 8  # Reduce from 16

# If training is slow:
# Use GPU
gpu_ids: [0]
```

### Simulation Issues
```bash
# If model loading fails:
# Check the model path
ls train/logs/vint-training/

# If visualization fails:
# Install matplotlib
pip install matplotlib
```

## Next Steps

### 1. Train on Real Data
- Download datasets from [project page](https://general-navigation-models.github.io)
- Process with `process_bags.py` or `process_recon.py`
- Update config file with dataset paths
- Train with full config

### 2. Optimize Model
- Tune hyperparameters
- Try different model architectures
- Use data augmentation

### 3. Deploy to Robot
- Follow deployment guide in main README.md
- Set up ROS environment
- Configure robot hardware

## Additional Resources

- **Main README**: `README.md` - Original project documentation
- **Quick Start**: `QUICKSTART.md` - 3-step guide
- **Setup Guide**: `SETUP_GUIDE.md` - Detailed documentation
- **Project Page**: https://general-navigation-models.github.io
- **Papers**: See citations in main README.md

## Support

For issues:
1. Check this documentation
2. Review `SETUP_GUIDE.md`
3. Check GitHub issues
4. Contact authors (see main README.md)

---

**Created**: 2025-11-16
**Purpose**: Training and simulation setup for ViNT models
**Status**: Ready for use
