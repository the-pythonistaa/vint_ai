#!/usr/bin/env python3
"""
Simple simulation script to test a trained ViNT model.
This creates a synthetic environment and tests the model's navigation capabilities.
"""

import os
import sys
import argparse
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from pathlib import Path

# Add train directory to path
sys.path.insert(0, str(Path(__file__).parent / 'train'))

from vint_train.models.vint.vint import ViNT
from vint_train.models.gnm.gnm import GNM
from torchvision import transforms


class SimpleNavigationSimulator:
    """
    A simple 2D navigation simulator for testing trained models.
    """

    def __init__(self, image_size=(640, 480), world_size=10.0):
        self.image_size = image_size
        self.world_size = world_size
        self.position = np.array([0.0, 0.0])
        self.yaw = 0.0
        self.goal_position = np.array([5.0, 5.0])
        self.trajectory = [self.position.copy()]

    def reset(self, start_pos=None, goal_pos=None):
        """Reset the simulation."""
        if start_pos is not None:
            self.position = np.array(start_pos)
        else:
            self.position = np.array([0.0, 0.0])

        if goal_pos is not None:
            self.goal_position = np.array(goal_pos)
        else:
            self.goal_position = np.array([
                np.random.uniform(3, self.world_size - 1),
                np.random.uniform(3, self.world_size - 1)
            ])

        self.yaw = 0.0
        self.trajectory = [self.position.copy()]

    def render_image(self):
        """Generate a synthetic RGB image from the current viewpoint."""
        img = Image.new('RGB', self.image_size, color=(135, 206, 235))  # Sky blue
        draw = ImageDraw.Draw(img)

        # Draw ground
        ground_y = self.image_size[1] // 2
        draw.rectangle([0, ground_y, self.image_size[0], self.image_size[1]],
                       fill=(34, 139, 34))

        # Draw obstacles/landmarks based on position
        num_obstacles = 5
        for i in range(num_obstacles):
            # Fixed random seed based on obstacle index for consistency
            np.random.seed(i + 42)
            obs_x = np.random.uniform(0, self.world_size)
            obs_y = np.random.uniform(0, self.world_size)

            # Calculate relative position to camera
            rel_x = obs_x - self.position[0]
            rel_y = obs_y - self.position[1]

            # Simple perspective projection
            angle_to_obs = np.arctan2(rel_y, rel_x) - self.yaw
            distance = np.sqrt(rel_x**2 + rel_y**2)

            if abs(angle_to_obs) < np.pi / 2 and distance > 0.5:
                # Project to image
                screen_x = int(self.image_size[0] / 2 +
                              (angle_to_obs / (np.pi / 2)) * self.image_size[0] / 2)
                size = max(10, int(100 / distance))
                screen_y = ground_y - size

                if 0 <= screen_x < self.image_size[0]:
                    draw.rectangle([screen_x - size // 2, screen_y,
                                    screen_x + size // 2, screen_y + size],
                                   fill=(139, 69, 19))

        # Draw goal indicator if close
        rel_goal_x = self.goal_position[0] - self.position[0]
        rel_goal_y = self.goal_position[1] - self.position[1]
        angle_to_goal = np.arctan2(rel_goal_y, rel_goal_x) - self.yaw
        dist_to_goal = np.sqrt(rel_goal_x**2 + rel_goal_y**2)

        if abs(angle_to_goal) < np.pi / 2 and dist_to_goal < 8:
            screen_x = int(self.image_size[0] / 2 +
                          (angle_to_goal / (np.pi / 2)) * self.image_size[0] / 2)
            size = max(20, int(150 / dist_to_goal))
            screen_y = ground_y - size

            if 0 <= screen_x < self.image_size[0]:
                draw.ellipse([screen_x - size // 2, screen_y,
                             screen_x + size // 2, screen_y + size],
                            fill=(255, 215, 0))  # Gold

        return np.array(img)

    def step(self, action):
        """
        Execute an action in the simulation.

        Args:
            action: [linear_vel, angular_vel] or waypoint [x, y]
        """
        dt = 0.1  # time step

        if len(action) == 2:
            # If action is a waypoint, convert to velocity commands
            rel_x = action[0] - self.position[0]
            rel_y = action[1] - self.position[1]

            target_yaw = np.arctan2(rel_y, rel_x)
            yaw_diff = np.arctan2(np.sin(target_yaw - self.yaw),
                                 np.cos(target_yaw - self.yaw))

            linear_vel = 0.5  # constant forward velocity
            angular_vel = yaw_diff * 2.0  # proportional control
        else:
            linear_vel, angular_vel = action[:2]

        # Update position and yaw
        self.yaw += angular_vel * dt
        self.yaw = np.arctan2(np.sin(self.yaw), np.cos(self.yaw))  # normalize

        self.position[0] += linear_vel * np.cos(self.yaw) * dt
        self.position[1] += linear_vel * np.sin(self.yaw) * dt

        self.trajectory.append(self.position.copy())

        # Check if goal reached
        dist_to_goal = np.linalg.norm(self.position - self.goal_position)
        done = dist_to_goal < 0.5

        return self.render_image(), dist_to_goal, done


def load_model(model_path, config_path, device='cpu'):
    """Load a trained ViNT or GNM model."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if config['model_type'] == 'vint':
        model = ViNT(
            context_size=config['context_size'],
            len_traj_pred=config['len_traj_pred'],
            learn_angle=config['learn_angle'],
            obs_encoder=config['obs_encoder'],
            obs_encoding_size=config['obs_encoding_size'],
            late_fusion=config.get('late_fusion', False),
            mha_num_attention_heads=config['mha_num_attention_heads'],
            mha_num_attention_layers=config['mha_num_attention_layers'],
            mha_ff_dim_factor=config['mha_ff_dim_factor'],
        )
    elif config['model_type'] == 'gnm':
        model = GNM(
            config['context_size'],
            config['len_traj_pred'],
            config['learn_angle'],
            config['obs_encoding_size'],
            config.get('goal_encoding_size', 512),
        )
    else:
        raise ValueError(f"Unsupported model type: {config['model_type']}")

    checkpoint = torch.load(model_path, map_location=device)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    return model, config


def run_simulation(model_path, config_path, num_episodes=5, max_steps=100,
                   visualize=True, device='cpu'):
    """
    Run navigation simulation with the trained model.

    Args:
        model_path: Path to the trained model checkpoint
        config_path: Path to the training config file
        num_episodes: Number of episodes to run
        max_steps: Maximum steps per episode
        visualize: Whether to show visualization
        device: Device to run model on
    """
    print(f"Loading model from {model_path}")
    model, config = load_model(model_path, config_path, device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(config['image_size'][::-1]),  # height, width
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    sim = SimpleNavigationSimulator()

    success_count = 0
    distances = []

    for episode in range(num_episodes):
        print(f"\n--- Episode {episode + 1}/{num_episodes} ---")
        sim.reset()

        print(f"Start: {sim.position}, Goal: {sim.goal_position}")

        obs_image = sim.render_image()
        goal_image = obs_image.copy()  # In real setup, this would be goal image

        episode_steps = 0
        episode_distance = []

        for step in range(max_steps):
            # Prepare observation
            obs_tensor = transform(Image.fromarray(obs_image)).unsqueeze(0).to(device)
            goal_tensor = transform(Image.fromarray(goal_image)).unsqueeze(0).to(device)

            # Prepare context (use same obs for all context frames in this simple version)
            context = obs_tensor.unsqueeze(1).repeat(1, config['context_size'], 1, 1, 1)

            # Get model prediction
            with torch.no_grad():
                output = model(context, goal_tensor)
                if isinstance(output, tuple):
                    action_pred = output[0]  # (batch, pred_len, action_dim)
                else:
                    action_pred = output

            # Take first predicted waypoint
            action = action_pred[0, 0].cpu().numpy()

            # Step simulation
            obs_image, dist_to_goal, done = sim.step(action[:2])
            episode_distance.append(dist_to_goal)
            episode_steps += 1

            if done:
                print(f"✓ Goal reached in {episode_steps} steps!")
                success_count += 1
                break

            if step % 10 == 0:
                print(f"  Step {step}: Distance to goal = {dist_to_goal:.2f}m")

        if not done:
            print(f"✗ Episode timed out. Final distance: {dist_to_goal:.2f}m")

        distances.append(episode_distance)

        # Visualize trajectory
        if visualize:
            plt.figure(figsize=(8, 8))
            trajectory = np.array(sim.trajectory)
            plt.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=2, label='Trajectory')
            plt.plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=10, label='Start')
            plt.plot(sim.goal_position[0], sim.goal_position[1], 'r*',
                    markersize=15, label='Goal')
            plt.xlim(-1, sim.world_size + 1)
            plt.ylim(-1, sim.world_size + 1)
            plt.grid(True)
            plt.legend()
            plt.title(f"Episode {episode + 1} - {'Success' if done else 'Failed'}")
            plt.xlabel('X (m)')
            plt.ylabel('Y (m)')
            plt.savefig(f'/home/user/vint_ai/simulation_episode_{episode + 1}.png')
            print(f"  Saved visualization to simulation_episode_{episode + 1}.png")
            plt.close()

    # Print summary
    print(f"\n{'=' * 50}")
    print(f"Simulation Summary:")
    print(f"  Success Rate: {success_count}/{num_episodes} ({100 * success_count / num_episodes:.1f}%)")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simulate navigation with trained ViNT model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model checkpoint (.pth file)')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to training config (.yaml file)')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes to run')
    parser.add_argument('--max_steps', type=int, default=100,
                       help='Maximum steps per episode')
    parser.add_argument('--no_viz', action='store_true',
                       help='Disable visualization')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to run on (cpu or cuda)')

    args = parser.parse_args()

    run_simulation(
        model_path=args.model,
        config_path=args.config,
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        visualize=not args.no_viz,
        device=args.device
    )
