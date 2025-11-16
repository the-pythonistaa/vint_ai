# ViNT Training and Simulation Setup Guide

This guide will help you set up the ViNT (Visual Navigation Transformer) project, train a model, and test it in simulation.

## Overview

This setup includes:
1. **Training Environment**: Virtual environment with all dependencies
2. **Synthetic Dataset**: Minimal dataset for quick testing
3. **Training Configuration**: Simplified config for fast iteration
4. **Simulation Environment**: Test your trained models

## Quick Start

### 1. Environment Setup

The virtual environment has been created. Activate it:

```bash
source vint_env/bin/activate
```

### 2. Install vint_train Package

```bash
pip install -e train/
```

### 3. Install Additional Dependencies

```bash
# Install warmup scheduler
pip install git+https://github.com/ildoonet/pytorch-gradual-warmup-lr.git

# Install efficientnet
pip install efficientnet-pytorch

# Install other utilities
pip install wandb lmdb vit-pytorch positional-encodings warmup-scheduler diffusers==0.11.1
```

### 4. Install Diffusion Policy (Required for NoMaD models)

```bash
# Clone and install diffusion_policy
git clone https://github.com/real-stanford/diffusion_policy.git
pip install -e diffusion_policy/
```

## Creating a Test Dataset

Generate a synthetic dataset for quick testing:

```bash
python create_test_dataset.py --num_train 10 --num_test 3 --traj_length 20
```

This creates:
- 10 training trajectories
- 3 test trajectories
- Each with 20 timesteps
- Synthetic images and odometry data

The dataset will be created in `datasets/test_dataset/`

## Training a Model

### Option 1: Quick Training (Recommended for Testing)

Use the simplified configuration:

```bash
cd train
python train.py -c config/vint_simple.yaml
```

This configuration:
- Uses smaller batch size (16)
- Trains for only 10 epochs
- Uses test_dataset (synthetic data)
- Disables wandb by default

### Option 2: Full Training

For production training with real datasets:

1. Download datasets (see README.md for links)
2. Process datasets using `process_bags.py` or `process_recon.py`
3. Update `config/vint.yaml` with dataset paths
4. Run training:

```bash
cd train
python train.py -c config/vint.yaml
```

### Training Configuration

Edit `train/config/vint_simple.yaml` to customize:
- `batch_size`: Batch size for training
- `epochs`: Number of training epochs
- `lr`: Learning rate
- `use_wandb`: Enable/disable Weights & Biases logging
- `gpu_ids`: GPU IDs to use

### Monitor Training

Training logs are saved to `train/logs/<project_name>/<run_name>/`

Files created:
- `latest.pth`: Latest model checkpoint
- `train.log`: Training logs
- Visualizations (if enabled)

## Testing the Model in Simulation

After training, test your model:

```bash
python simulate_navigation.py \
    --model train/logs/vint-training/<run_name>/latest.pth \
    --config train/config/vint_simple.yaml \
    --episodes 5 \
    --max_steps 100
```

### Simulation Parameters

- `--model`: Path to trained model checkpoint
- `--config`: Path to training config file
- `--episodes`: Number of test episodes
- `--max_steps`: Maximum steps per episode
- `--no_viz`: Disable visualization
- `--device`: Use 'cuda' for GPU or 'cpu' for CPU

### Simulation Output

The simulation will:
1. Create random navigation scenarios
2. Test the model's ability to reach goals
3. Generate trajectory visualizations (saved as PNG files)
4. Report success rate

Example output:
```
--- Episode 1/5 ---
Start: [0. 0.], Goal: [5.23 4.87]
  Step 0: Distance to goal = 7.12m
  Step 10: Distance to goal = 5.43m
  ...
✓ Goal reached in 42 steps!
Saved visualization to simulation_episode_1.png
```

## Directory Structure

```
vint_ai/
├── vint_env/                    # Virtual environment
├── train/
│   ├── config/
│   │   ├── vint_simple.yaml     # Simplified training config
│   │   └── vint.yaml            # Full training config
│   ├── logs/                    # Training logs and checkpoints
│   └── train.py                 # Training script
├── datasets/
│   └── test_dataset/            # Synthetic test dataset
├── create_test_dataset.py       # Dataset generation script
├── simulate_navigation.py       # Simulation script
└── SETUP_GUIDE.md              # This file
```

## Common Issues and Solutions

### Issue: CUDA out of memory

**Solution**: Reduce batch size in config file
```yaml
batch_size: 8  # or smaller
```

### Issue: Import errors

**Solution**: Make sure vint_train is installed
```bash
pip install -e train/
```

### Issue: No datasets found

**Solution**: Create synthetic dataset first
```bash
python create_test_dataset.py
```

### Issue: Model training is slow

**Solution**:
1. Use GPU if available: Set `gpu_ids: [0]` in config
2. Reduce number of workers: `num_workers: 4` or lower
3. Use smaller batch size

## Advanced Usage

### Using Pre-trained Models

Download pre-trained models from the [project page](https://drive.google.com/drive/folders/1a9yWR2iooXFAqjQHetz263--4_2FFggg?usp=sharing)

Place the `.pth` file in `deployment/model_weights/`

### Fine-tuning a Model

Add to your config file:
```yaml
load_run: <project_name>/<run_name>
```

The checkpoint should be at: `train/logs/<project_name>/<run_name>/latest.pth`

### Training Different Models

Edit the `model_type` in config:
- `vint`: ViNT model (recommended)
- `gnm`: GNM model
- `nomad`: NoMaD model (requires diffusion_policy)

### Real Robot Deployment

See the main README.md for deploying to real robots like LoCoBot.

## Performance Benchmarks

On the synthetic test dataset:
- Training time: ~10 minutes (10 epochs, GPU)
- Model size: ~50MB
- Inference time: ~50ms per prediction (GPU)

## Next Steps

1. **Train on real data**: Download and process real robot datasets
2. **Optimize hyperparameters**: Tune learning rate, batch size, etc.
3. **Deploy to robot**: Follow deployment guide in README.md
4. **Collect your own data**: Use the data collection scripts

## Resources

- [Project Page](https://general-navigation-models.github.io)
- [Paper: ViNT](https://arxiv.org/abs/2306.14846)
- [Paper: GNM](https://arxiv.org/abs/2210.03370)
- [GitHub Issues](https://github.com/robodhruv/visualnav-transformer/issues)

## Support

For issues or questions:
1. Check the main README.md
2. Review the GitHub issues
3. Contact the authors (see README.md)
