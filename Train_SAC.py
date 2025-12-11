import argparse
import os
import random
import time
from collections import deque
from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb
from torch.distributions import Normal
from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation, ResizeObservation

# ==========================================
# 1. Neural Network Models (CNN + MLP)
# ==========================================

class CNNExtractor(nn.Module):
    def __init__(self, obs_shape, hidden_dim=256):
        super().__init__()
        # obs_shape is now (4, 96, 96)
        in_ch = obs_shape[0] 
        
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        with torch.no_grad():
            # Pass a dummy input with the correct shape to calculate flat size
            dummy = torch.zeros(1, *obs_shape) 
            n_flat = self.cnn(dummy).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(n_flat, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        # FrameStack output is already (B, C, H, W)
        # We only need to normalize pixel values
        return self.fc(self.cnn(x / 255.0))

class GaussianPolicy(nn.Module):
    def __init__(self, obs_shape, action_dim, hidden_dim=256, log_std_min=-20, log_std_max=2):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        self.feature_extractor = CNNExtractor(obs_shape, hidden_dim)
        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std_linear = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs):
        features = self.feature_extractor(obs)
        mean = self.mean_linear(features)
        log_std = self.log_std_linear(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs):
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        normal = Normal(mean, std)
        
        x_t = normal.rsample()  # Reparameterization trick
        action = torch.tanh(x_t)
        
        # Enforce action bound
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        return action, log_prob, torch.tanh(mean)

class SoftQNetwork(nn.Module):
    def __init__(self, obs_shape, action_dim, hidden_dim=256):
        super().__init__()
        self.feature_extractor = CNNExtractor(obs_shape, hidden_dim)
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, obs, action):
        features = self.feature_extractor(obs)
        x = torch.cat([features, action], dim=1)
        return self.q_head(x)

# ==========================================
# 2. Replay Buffer
# ==========================================

class ReplayBuffer:
    def __init__(self, capacity, obs_shape, action_dim, device):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.device = device
        
        # We store images as uint8 to save RAM (96x96x3 is heavy)
        self.observations = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_observations = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.terminals = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, terminal):
        self.observations[self.ptr] = obs
        self.next_observations[self.ptr] = next_obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.terminals[self.ptr] = terminal
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return {
            'observations': torch.FloatTensor(self.observations[ind]).to(self.device),
            'next_observations': torch.FloatTensor(self.next_observations[ind]).to(self.device),
            'actions': torch.FloatTensor(self.actions[ind]).to(self.device),
            'rewards': torch.FloatTensor(self.rewards[ind]).to(self.device),
            'terminals': torch.FloatTensor(self.terminals[ind]).to(self.device)
        }

# ==========================================
# 3. SAC Algorithm
# ==========================================

class SAC:
    def __init__(self, policy, qs, action_space, args, device):
        self.device = device
        self.policy = policy.to(self.device)
        self.qs = [q.to(self.device) for q in qs]
        self.target_qs = [deepcopy(q).to(self.device) for q in self.qs]
        
        for t_q in self.target_qs:
            for p in t_q.parameters():
                p.requires_grad = False

        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=args.policy_lr)
        self.q_optimizers = [optim.Adam(q.parameters(), lr=args.q_lr) for q in self.qs]

        self.gamma = args.gamma
        self.tau = args.tau
        self.alpha_lr = args.alpha_lr
        self.target_update_interval = args.target_update_interval
        self.automatic_entropy_tuning = args.auto_entropy

        if self.automatic_entropy_tuning:
            self.target_entropy = -np.prod(action_space.shape).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.alpha_lr)
        else:
            self.log_alpha = torch.tensor(np.log(args.alpha)).to(self.device)
            self.alpha_optimizer = None

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def update(self, batch, iteration):
        obs = batch['observations']
        next_obs = batch['next_observations']
        actions = batch['actions']
        rewards = batch['rewards']
        terminals = batch['terminals']

        # 1. Update Critic
        with torch.no_grad():
            next_actions, next_log_pi, _ = self.policy.sample(next_obs)
            target_q_values = [tq(next_obs, next_actions) for tq in self.target_qs]
            min_target_q = torch.min(torch.stack(target_q_values), dim=0).values
            next_q_value = min_target_q - self.alpha * next_log_pi
            q_target = rewards + (1 - terminals) * self.gamma * next_q_value

        q_metrics = {}
        for i, (q, q_opt) in enumerate(zip(self.qs, self.q_optimizers)):
            q_pred = q(obs, actions)
            q_loss = F.mse_loss(q_pred, q_target)
            
            q_opt.zero_grad()
            q_loss.backward()
            q_opt.step()
            q_metrics[f"loss/Q{i+1}"] = q_loss.item()
            q_metrics[f"val/Q{i+1}"] = q_pred.mean().item()

        # 2. Update Actor
        new_actions, log_pi, _ = self.policy.sample(obs)
        q_values_pi = [q(obs, new_actions) for q in self.qs]
        min_q_pi = torch.min(torch.stack(q_values_pi), dim=0).values
        policy_loss = ((self.alpha * log_pi) - min_q_pi).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # 3. Update Alpha
        alpha_loss = torch.tensor(0.0).to(self.device)
        if self.automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        # 4. Soft Update Targets
        if iteration % self.target_update_interval == 0:
            for q, target_q in zip(self.qs, self.target_qs):
                for param, target_param in zip(q.parameters(), target_q.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        metrics = {
            "loss/policy": policy_loss.item(),
            "loss/alpha": alpha_loss.item(),
            "val/alpha": self.alpha.item(),
            **q_metrics
        }
        return metrics

    def select_action(self, obs, evaluate=False):
        # Expects obs shape (H, W, C) numpy array
        obs = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if evaluate:
                _, _, action = self.policy.sample(obs)
            else:
                action, _, _ = self.policy.sample(obs)
        return action.cpu().numpy()[0]

    def save(self, filename):
        torch.save(self.policy.state_dict(), filename + "_policy.pth")
        torch.save(self.qs[0].state_dict(), filename + "_q1.pth")

# ==========================================
# 4. Main Training Loop
# ==========================================

def train(args):
    # WandB Setup
    wandb.init(project=args.project, config=vars(args))
    
    device = torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    # Env Setup
    env = gym.make("CarRacing-v3", continuous=True)
    env = GrayscaleObservation(env, keep_dim=False) 
    env = FrameStackObservation(env, 4)
    obs_shape = env.observation_space.shape # (96, 96, 3)
    action_dim = env.action_space.shape[0]
    
    # Initialize Agent
    policy = GaussianPolicy(obs_shape, action_dim, args.hidden_dim)
    qs = [SoftQNetwork(obs_shape, action_dim, args.hidden_dim) for _ in range(2)]
    
    agent = SAC(policy, qs, env.action_space, args, device)
    buffer = ReplayBuffer(args.buffer_size, obs_shape, action_dim, device)

    # Training Variables
    obs, _ = env.reset()
    total_steps = 0
    episode_reward = 0
    episode_steps = 0
    
    print("Starting training...")
    
    while total_steps < args.total_timesteps:
        if total_steps < args.start_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs, evaluate=False)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Add to buffer
        # IMPORTANT: Mask terminal if truncated (time limit) vs terminated (crashed/finished)
        mask = 0.0 if done and not truncated else 1.0 
        
        # Store mask as "terminal" flag (0 if done, 1 if not done for calculation purposes usually, 
        # but here we store 'terminal' boolean: 1 if done)
        # Standard SAC buffer usually stores 'done'. 
        buffer.add(obs, next_obs, action, reward, float(done))

        obs = next_obs
        episode_reward += reward
        episode_steps += 1
        total_steps += 1

        # Train
        if total_steps >= args.start_steps:
            batch = buffer.sample(args.batch_size)
            metrics = agent.update(batch, total_steps)
            
            if total_steps % args.log_interval == 0:
                wandb.log(metrics, step=total_steps)

        if done:
            wandb.log({"train/reward": episode_reward, "train/len": episode_steps}, step=total_steps)
            print(f"Step: {total_steps}, Reward: {episode_reward:.2f}")
            obs, _ = env.reset()
            episode_reward = 0
            episode_steps = 0

        # Evaluation
        if total_steps % args.eval_interval == 0:
            avg_reward = 0
            eval_env = gym.make("CarRacing-v3", continuous=True)
            eval_env = GrayscaleObservation(eval_env, keep_dim=False) 
            eval_env = FrameStackObservation(eval_env, 4)
            for _ in range(5):
                eval_obs, _ = eval_env.reset()
                eval_done = False
                while not eval_done:
                    eval_action = agent.select_action(eval_obs, evaluate=True)
                    eval_obs, r, term, trunc, _ = eval_env.step(eval_action)
                    avg_reward += r
                    eval_done = term or trunc
            avg_reward /= 5
            eval_env.close()
            wandb.log({"eval/avg_reward": avg_reward}, step=total_steps)
            print(f"Evaluation at step {total_steps}: {avg_reward:.2f}")
            
            # Save Checkpoint
            if args.save_model:
                agent.save(f"sac_carracing_{total_steps}")

    env.close()
    wandb.finish()

def str2bool(v):
    if isinstance(v, bool): return v
    if v is None: return False
    s = str(v).strip().lower()
    if s in ("yes", "true", "t", "y", "1"): return True
    if s in ("no", "false", "f", "n", "0"): return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAC for CarRacing-v3")
    
    # Training Args
    parser.add_argument('--project', type=str, default="sac-carracing", help='WandB project name')
    parser.add_argument('--cuda', action='store_true', default=True)
    parser.add_argument('--total_timesteps', type=int, default=1000000, help='Total training steps')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--buffer_size', type=int, default=1000000, help='Replay buffer size')
    parser.add_argument('--start_steps', type=int, default=10000, help='Steps before training starts')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--track', nargs='?', const=True, type=str2bool, default=False)
    
    # SAC Args
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--tau', type=float, default=0.02, help='Target network update rate')
    parser.add_argument('--alpha', type=float, default=0.2, help='Fixed entropy (if auto_entropy is False)')
    parser.add_argument('--auto_entropy', type=bool, default=True, help='Automatically tune entropy')
    parser.add_argument('--policy_lr', type=float, default=3e-4, help='Policy learning rate')
    parser.add_argument('--q_lr', type=float, default=3e-4, help='Q-network learning rate')
    parser.add_argument('--alpha_lr', type=float, default=3e-4, help='Entropy learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension for MLP')
    parser.add_argument('--target_update_interval', type=int, default=1, help='Interval for target updates')

    # Logging Args
    parser.add_argument('--log_interval', type=int, default=100, help='WandB logging interval')
    parser.add_argument('--eval_interval', type=int, default=20000, help='Evaluation interval')
    parser.add_argument('--save_model', action='store_true', default=True, help='Save model checkpoints')

    args = parser.parse_args()
    
    train(args)