"""
Double DQN (DDQN) Algorithm

Includes configurable network architectures:
- 'simple': Original 3-layer CNN (default, fast)
- 'nature': Nature DQN CNN with LayerNorm (more powerful)
- 'impala': IMPALA CNN with residual blocks (most powerful)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import copy
from collections import namedtuple, deque
from torch.optim import AdamW

# Import shared network architectures from SAC
from algorithms.sac import NatureCNN, ImpalaCNN


Transition = namedtuple(
    "Transition", ("state", "action", "reward", "next_state", "terminated")
)
Batch = namedtuple(
    "Batch", ("states", "actions", "rewards", "next_states", "terminateds")
)


# =============================================================================
# NETWORK ARCHITECTURES
# =============================================================================

class SimpleCNN(nn.Module):
    """
    Simple 3-layer CNN (original DDQN architecture)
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


class Q_net(nn.Module):
    """Q-Network with configurable encoder"""
    def __init__(self, encoder, action_dim, hidden_dim=128):
        super().__init__()
        self.encoder = encoder
        self.flatten = nn.Flatten()
        self.l1 = nn.Linear(encoder.output_size, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.encoder(state)
        x = F.relu(self.l1(x))
        return self.l2(x)


class ReplayMemory:
    """Experience replay buffer"""
    def __init__(self, capacity: int, batch_size: int, device='cpu'):
        self.batch_size = batch_size
        self.buffer = deque([], maxlen=capacity)
        self.device = device

    def add(self, *args):
        """Add the transition tuple in the memory"""
        self.buffer.append(Transition(*args))

    def sample(self) -> Batch:
        """Sample a batch of transitions"""
        sample = random.choices(self.buffer, k=self.batch_size)
        states, actions, rewards, next_states, terminateds = list(zip(*sample))

        # convert to tensors on the correct device
        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.array(actions), dtype=torch.int32, device=self.device)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        terminateds = torch.tensor(np.array(terminateds), dtype=torch.float32, device=self.device)

        return Batch(states, actions, rewards, next_states, terminateds)

    def __len__(self):
        return len(self.buffer)


class DDQNAgent:
    """
    Double DQN Agent with configurable network architecture

    Architecture options:
    - 'simple': 3-layer CNN (fast, good baseline)
    - 'nature': Nature DQN CNN with LayerNorm (more powerful)
    - 'impala': IMPALA CNN with residual blocks (most powerful, slower)
    """
    def __init__(
            self,
            state_dim,
            action_dim,
            batch_size=64,
            lr=1e-4,
            gamma=0.99,
            architecture='simple',  # 'simple', 'nature', or 'impala'
            hidden_dim=128,
            device=None
    ):
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.batch_size = batch_size
        self.learning_rate = lr
        self.gamma = gamma
        self.architecture = architecture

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

        # Create encoder based on architecture choice
        if architecture == 'simple':
            print("Using Simple CNN (3 layers, fast)")
            encoder = SimpleCNN(in_channels=state_dim)
        elif architecture == 'nature':
            print("Using Nature CNN (DQN architecture with LayerNorm)")
            encoder = NatureCNN(in_channels=state_dim)
        elif architecture == 'impala':
            print("Using IMPALA CNN (deep residual architecture)")
            encoder = ImpalaCNN(in_channels=state_dim)
        else:
            raise ValueError(f"Unknown architecture: {architecture}. Choose 'simple', 'nature', or 'impala'")

        self.Q_net = Q_net(encoder, action_dim, hidden_dim).to(self.device)
        self.Target_net = copy.deepcopy(self.Q_net).to(self.device)

        self.optimizer = AdamW(self.Q_net.parameters(), lr=lr)
        self.buffer = ReplayMemory(capacity=100_000, batch_size=batch_size, device=self.device)

    @torch.no_grad()
    def eps_decay(self, t, eps_min=0.05, tau=0.997):
        """Epsilon decay for exploration"""
        return max(eps_min, tau**t)

    @torch.no_grad()
    def action_selection(self, state, eps):
        """Select action using epsilon-greedy policy"""
        if random.random() < eps:
            return random.randint(0, self.action_dim - 1)
        else:
            # Convert state to appropriate tensor format
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_vals = self.Q_net(state_tensor)
            return torch.argmax(q_vals).item()

    @torch.no_grad()
    def soft_update(self, tau=0.001):
        """Polyak averaging for target network update"""
        for target, source in zip(self.Target_net.parameters(), self.Q_net.parameters()):
            target.data.copy_((1 - tau) * target.data + tau * source.data)

    def update_network(self):
        """Update Q-network using Double DQN"""
        if len(self.buffer) < self.batch_size:
            return None
        batch = self.buffer.sample()

        q_vals = self.Q_net(batch.states)
        q_vals = q_vals.gather(1, batch.actions.unsqueeze(-1)).squeeze(1)

        with torch.no_grad():
            # Double Q-learning: use Q_net to select action, Target_net to evaluate
            next_q_vals = self.Q_net(batch.next_states)
            next_action_star = next_q_vals.argmax(dim=1)
            next_tq_vals = self.Target_net(batch.next_states)
            next_tq_vals = next_tq_vals.gather(1, next_action_star.unsqueeze(-1)).squeeze(1)
            target_q_vals = batch.rewards + (self.gamma  * next_tq_vals * (1 - batch.terminateds))

        loss = nn.SmoothL1Loss()(q_vals, target_q_vals)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.Q_net.parameters(), max_norm=2.0)
        self.optimizer.step()
        return loss.item()

    def save(self, filename: str):
        """Save model checkpoint"""
        torch.save({
            'Q_net': self.Q_net.state_dict(),
            'Target_net': self.Target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'architecture': self.architecture
        }, filename)

    def load(self, filename: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device)
        self.Q_net.load_state_dict(checkpoint['Q_net'])
        self.Target_net.load_state_dict(checkpoint['Target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
