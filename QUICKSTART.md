# ViNT Quick Start Guide

Get started with training and testing in 3 simple steps!

## Step 1: Complete Installation

The basic environment is set up, but you need to install remaining dependencies:

```bash
# Activate the virtual environment
source vint_env/bin/activate

# Install the vint_train package
pip install -e train/

# Install additional dependencies
pip install efficientnet-pytorch warmup-scheduler diffusers==0.11.1 \
    lmdb vit-pytorch positional-encodings wandb

# Install gradual warmup scheduler
pip install git+https://github.com/ildoonet/pytorch-gradual-warmup-lr.git
```

## Step 2: Create Test Dataset and Train

Use the automated training script:

```bash
./run_training.sh
```

This will:
- Create a synthetic test dataset (15 train, 5 test trajectories)
- Install any missing dependencies
- Start training with the simplified config
- Save checkpoints to `train/logs/vint-training/`

**OR** do it manually:

```bash
# Create dataset
python create_test_dataset.py --num_train 15 --num_test 5

# Activate environment
source vint_env/bin/activate

# Train the model
cd train
python train.py -c config/vint_simple.yaml
```

## Step 3: Test in Simulation

After training completes, test your model:

```bash
source vint_env/bin/activate

python simulate_navigation.py \
    --model train/logs/vint-training/vint-simple_*/latest.pth \
    --config train/config/vint_simple.yaml \
    --episodes 5
```

Replace `vint-simple_*` with your actual run directory name (includes timestamp).

## Expected Training Time

- **With GPU**: ~5-10 minutes for 10 epochs on synthetic data
- **With CPU**: ~30-60 minutes for 10 epochs on synthetic data

## Monitoring Training

Training outputs:
```
Epoch 1/10
  Iteration 10: Loss = 2.345
  Iteration 20: Loss = 2.123
  ...
Epoch 1 completed. Train Loss: 2.105, Val Loss: 2.234
```

## Simulation Output

Successful simulation:
```
--- Episode 1/5 ---
Start: [0. 0.], Goal: [5.23 4.87]
✓ Goal reached in 42 steps!
Saved visualization to simulation_episode_1.png

Simulation Summary:
  Success Rate: 4/5 (80.0%)
```

## Troubleshooting

**Issue**: `ModuleNotFoundError: No module named 'vint_train'`
```bash
source vint_env/bin/activate
pip install -e train/
```

**Issue**: Training is too slow
- Edit `train/config/vint_simple.yaml`
- Reduce `batch_size` to 8
- Reduce `epochs` to 5

**Issue**: CUDA out of memory
- Reduce `batch_size` in config
- Or train on CPU (slower but works)

## Next Steps

1. ✓ Train on synthetic data (you're here!)
2. Download real datasets from [project page](https://general-navigation-models.github.io)
3. Process real data and train on it
4. Deploy to a real robot (see main README.md)

## Full Documentation

See `SETUP_GUIDE.md` for detailed documentation.
