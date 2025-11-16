#!/usr/bin/env python3
"""
Script to create a minimal synthetic dataset for testing ViNT training.
This generates fake trajectory data with synthetic images and odometry.
"""

import os
import numpy as np
import pickle
from PIL import Image, ImageDraw
import argparse


def create_trajectory(traj_dir, traj_length=20, image_size=(640, 480)):
    """
    Create a single trajectory with synthetic images and odometry data.

    Args:
        traj_dir: Directory to save the trajectory
        traj_length: Number of timesteps in the trajectory
        image_size: Size of the synthetic images (width, height)
    """
    os.makedirs(traj_dir, exist_ok=True)

    # Initialize position and yaw
    positions = []
    yaws = []

    # Start position
    x, y = 0.0, 0.0
    yaw = 0.0

    for t in range(traj_length):
        # Simple forward trajectory with slight turns
        x += 0.1 * np.cos(yaw) + np.random.randn() * 0.01
        y += 0.1 * np.sin(yaw) + np.random.randn() * 0.01
        yaw += np.random.randn() * 0.05

        positions.append([x, y])
        yaws.append(yaw)

        # Create synthetic image
        img = Image.new('RGB', image_size, color=(100 + t * 5, 150, 200))
        draw = ImageDraw.Draw(img)

        # Draw some shapes to simulate scene
        for _ in range(5):
            x1 = np.random.randint(0, image_size[0])
            y1 = np.random.randint(0, image_size[1])
            x2 = x1 + np.random.randint(50, 150)
            y2 = y1 + np.random.randint(50, 150)
            color = tuple(np.random.randint(0, 255, 3).tolist())
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Add trajectory indicator
        center_x = image_size[0] // 2 + int(t * 10)
        center_y = image_size[1] // 2
        draw.ellipse([center_x - 20, center_y - 20, center_x + 20, center_y + 20],
                     fill=(255, 0, 0))

        # Save image
        img.save(os.path.join(traj_dir, f"{t}.jpg"))

    # Create traj_data.pkl
    traj_data = {
        'position': np.array(positions),
        'yaw': np.array(yaws)
    }

    with open(os.path.join(traj_dir, 'traj_data.pkl'), 'wb') as f:
        pickle.dump(traj_data, f)

    print(f"Created trajectory: {traj_dir}")


def create_dataset(base_dir, num_train=10, num_test=3, traj_length=20):
    """
    Create a complete dataset with train/test splits.

    Args:
        base_dir: Base directory for the dataset
        num_train: Number of training trajectories
        num_test: Number of test trajectories
        traj_length: Number of timesteps per trajectory
    """
    dataset_dir = os.path.join(base_dir, 'test_dataset')
    os.makedirs(dataset_dir, exist_ok=True)

    # Create training trajectories
    train_names = []
    print(f"\nCreating {num_train} training trajectories...")
    for i in range(num_train):
        traj_name = f"train_traj_{i:03d}"
        traj_dir = os.path.join(dataset_dir, traj_name)
        create_trajectory(traj_dir, traj_length)
        train_names.append(traj_name)

    # Create test trajectories
    test_names = []
    print(f"\nCreating {num_test} test trajectories...")
    for i in range(num_test):
        traj_name = f"test_traj_{i:03d}"
        traj_dir = os.path.join(dataset_dir, traj_name)
        create_trajectory(traj_dir, traj_length)
        test_names.append(traj_name)

    # Create data splits
    splits_dir = os.path.join(base_dir, '../train/vint_train/data/data_splits/test_dataset')

    train_split_dir = os.path.join(splits_dir, 'train')
    os.makedirs(train_split_dir, exist_ok=True)
    with open(os.path.join(train_split_dir, 'traj_names.txt'), 'w') as f:
        f.write('\n'.join(train_names))

    test_split_dir = os.path.join(splits_dir, 'test')
    os.makedirs(test_split_dir, exist_ok=True)
    with open(os.path.join(test_split_dir, 'traj_names.txt'), 'w') as f:
        f.write('\n'.join(test_names))

    # Update data_config.yaml
    data_config_path = os.path.join(base_dir, '../train/vint_train/data/data_config.yaml')

    config_entry = f"\ntest_dataset:\n    metric_waypoints_distance: 0.1\n"

    # Append to data_config.yaml if it exists
    if os.path.exists(data_config_path):
        with open(data_config_path, 'r') as f:
            content = f.read()

        if 'test_dataset:' not in content:
            with open(data_config_path, 'a') as f:
                f.write(config_entry)
            print(f"\nAdded test_dataset config to {data_config_path}")

    print(f"\n✓ Dataset created successfully!")
    print(f"  - Dataset location: {dataset_dir}")
    print(f"  - Train trajectories: {num_train}")
    print(f"  - Test trajectories: {num_test}")
    print(f"  - Data splits created in: {splits_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create synthetic test dataset for ViNT')
    parser.add_argument('--num_train', type=int, default=10, help='Number of training trajectories')
    parser.add_argument('--num_test', type=int, default=3, help='Number of test trajectories')
    parser.add_argument('--traj_length', type=int, default=20, help='Length of each trajectory')

    args = parser.parse_args()

    # Get the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    datasets_dir = os.path.join(script_dir, 'datasets')

    create_dataset(datasets_dir, args.num_train, args.num_test, args.traj_length)
