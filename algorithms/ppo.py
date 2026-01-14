"""
Proximal Policy Optimization (PPO) Algorithm

Includes configurable network architectures:
- 'simple': Original 3-layer CNN (default, fast)
- 'nature': Nature DQN CNN with LayerNorm (more powerful)
- 'impala': IMPALA CNN with residual blocks (most powerful)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

# Import shared network architectures from SAC
from algorithms.sac import NatureCNN, ImpalaCNN


# =============================================================================
# NETWORK ARCHITECTURES
# =============================================================================

class SimpleCNN(nn.Module):
    """
    Simple 3-layer CNN (original PPO architecture)
    Fast to train, good baseline
    """
    def __init__(self, in_channels=4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, 3)
        self.conv2 = nn.Conv2d(32, 64, 3, 2)
        self.conv3 = nn.Conv2d(64, 64, 2, 1)

        # Output size for 84x84 input: 64 * 12 * 12 = 9216
        self.output_size = 9216

    def forward(self, state):
        x = state / 255.0  # Normalize
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)
        return x


class Critic(nn.Module):
    """Critic network with configurable encoder"""
    def __init__(self, encoder, hidden_dim=128):
        super().__init__()
        self.encoder = encoder
        self.flatten = nn.Flatten()
        self.l1 = nn.Linear(encoder.output_size, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = self.encoder(state)
        x = F.relu(self.l1(x))
        return self.l2(x)


class Actor(nn.Module):
    """Actor network with configurable encoder"""
    def __init__(self, encoder, action_dim, hidden_dim=128):
        super().__init__()
        self.encoder = encoder
        self.flatten = nn.Flatten()
        self.l1 = nn.Linear(encoder.output_size, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.encoder(state)
        x = F.relu(self.l1(x))
        return F.softmax(self.l2(x), dim=-1)


class PPOMemory:
    """Memory buffer for PPO trajectory storage"""
    def __init__(self):
        self.states = []
        self.actions = []
        self.probs = []
        self.values = []
        self.rewards = []
        self.terminateds = []

    def store(self, state, action, prob, value, reward, terminated):
        self.states.append(state)
        self.actions.append(action)
        self.probs.append(prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.terminateds.append(terminated)

    def clear_memory(self):
        self.states.clear()
        self.actions.clear()
        self.probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.terminateds.clear()

    def __len__(self):
        return len(self.states)


class PPOAgent:
    """
    PPO Agent with configurable network architecture

    Architecture options:
    - 'simple': 3-layer CNN (fast, good baseline)
    - 'nature': Nature DQN CNN with LayerNorm (more powerful)
    - 'impala': IMPALA CNN with residual blocks (most powerful, slower)
    """
    def __init__(
            self,
            state_dim,
            action_dim,
            clip=0.2,
            gamma=0.99,
            lam=0.94,
            K_epochs=4,
            architecture='simple',  # 'simple', 'nature', or 'impala'
            hidden_dim=128,
            actor_lr=2e-4,
            critic_lr=1e-3,
            clip_gradients=False,  # Disable gradient clipping by default
            device=None
    ):
        self.clip = clip
        self.gamma = gamma
        self.lam = lam
        self.K_epochs = K_epochs
        self.architecture = architecture
        self.clip_gradients = clip_gradients

        # Auto-detect GPU if device not specified
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        # Print device information
        print(f"Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        # Create encoders based on architecture choice
        if architecture == 'simple':
            print("Using Simple CNN (3 layers, fast)")
            actor_encoder = SimpleCNN(in_channels=state_dim)
            critic_encoder = SimpleCNN(in_channels=state_dim)
        elif architecture == 'nature':
            print("Using Nature CNN (DQN architecture with LayerNorm)")
            actor_encoder = NatureCNN(in_channels=state_dim)
            critic_encoder = NatureCNN(in_channels=state_dim)
        elif architecture == 'impala':
            print("Using IMPALA CNN (deep residual architecture)")
            actor_encoder = ImpalaCNN(in_channels=state_dim)
            critic_encoder = ImpalaCNN(in_channels=state_dim)
        else:
            raise ValueError(f"Unknown architecture: {architecture}. Choose 'simple', 'nature', or 'impala'")

        self.actor = Actor(actor_encoder, action_dim, hidden_dim).to(self.device)
        self.critic = Critic(critic_encoder, hidden_dim).to(self.device)

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=2.5e-4, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3, eps=1e-5)

        self.memory = PPOMemory()

    @torch.no_grad()
    def sample_action(self, state):
        """Sample action from current policy"""
        state_tens = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        probs = self.actor(state_tens)

        dist = Categorical(probs=probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        value = self.critic(state_tens)

        return action.item(), value.item(), log_prob.item()

    def compute_gae(self):
        """Compute Generalized Advantage Estimation"""
        # Bootstrap last value for GAE (from final obs of the epoch)
        with torch.no_grad():
            last_state = torch.tensor(self.memory.states[-1], dtype=torch.float32).unsqueeze(0).to(self.device)
            last_value = self.critic(last_state).item()

        # Compute GAE advantages and returns
        advantages = []
        gae = 0.0
        values_plus = self.memory.values + [last_value]
        for t in reversed(range(len(self.memory.rewards))):

            nonterminal = 0.0 if self.memory.terminateds[t] else 1.0

            td_error = self.memory.rewards[t] + self.gamma * values_plus[t+1] * nonterminal - self.memory.values[t]
            gae = td_error + self.gamma * self.lam * nonterminal * gae
            advantages.insert(0, gae)

        gae_returns = [adv + v for adv, v in zip(advantages, self.memory.values)]
        return advantages, gae_returns

    def update(self):
        """Update policy and value networks using PPO"""
        adv, returns = self.compute_gae()

        states = torch.tensor(np.array(self.memory.states), dtype=torch.float32).to(self.device)
        actions = torch.tensor(self.memory.actions, dtype=torch.long).to(self.device)
        old_probs = torch.tensor(self.memory.probs, dtype=torch.float32).to(self.device)
        returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
        adv =  torch.tensor(adv, dtype=torch.float32).to(self.device)

        # Normalize advantages
        adv_normalized = (adv - adv.mean()) / (adv.std() + 1e-4)

        for _ in range(self.K_epochs):
            vals = self.critic(states).squeeze(-1)
            probs = self.actor(states)
            dist = Categorical(probs)
            new_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_probs - old_probs)
            surr1 = ratio * adv_normalized
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_normalized

            actor_loss = (-torch.min(surr1, surr2)).mean() - 0.1 * entropy
            critic_loss = nn.MSELoss()(vals, returns)
            critic_loss = 0.1 * critic_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.clip_gradients:
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self.clip_gradients:
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
            self.critic_optimizer.step()

        self.memory.clear_memory()
        return actor_loss.item(), critic_loss.item()

    def save(self, filename: str):
        """Save model checkpoint"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'architecture': self.architecture
        }, filename)

    def load(self, filename: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
