"""
Soft Actor-Critic (SAC) Algorithm for Discrete Action Spaces

Includes:
- IMPALA CNN and Nature CNN encoders
- Dueling Q-networks
- Improved policy network with LayerNorm
- Alpha lower bound to prevent entropy collapse
- Experience replay buffer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from collections import namedtuple, deque


Transition = namedtuple(
    "Transition", ("state", "action", "reward", "next_state", "terminated")
)
Batch = namedtuple(
    "Batch", ("states", "actions", "rewards", "next_states", "terminateds")
)


class ReplayMemory:
    """Experience replay buffer"""

    def __init__(self, capacity: int, batch_size: int, device='cpu'):
        self.batch_size = batch_size
        self.memory = deque([], maxlen=capacity)
        self.device = device

    def add(self, *args):
        self.memory.append(Transition(*args))

    def sample(self) -> Batch:
        sample = random.sample(self.memory, k=self.batch_size)
        states, actions, rewards, next_states, terminateds = list(zip(*sample))

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.array(actions), dtype=torch.long, device=self.device)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        terminateds = torch.tensor(np.array(terminateds), dtype=torch.float32, device=self.device)

        return Batch(states, actions, rewards, next_states, terminateds)

    def __len__(self):
        return len(self.memory)


# =============================================================================
# NETWORK ARCHITECTURES
# =============================================================================

class ResidualBlock(nn.Module):
    """Residual block used in IMPALA CNN"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        x = F.relu(x)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        return x + residual


class ImpalaCNN(nn.Module):
    """
    IMPALA-style CNN encoder - much more powerful than DQN CNN
    Used in IMPALA, R2D2, and many modern Atari agents

    Architecture:
    - 3 convolutional sequences, each with:
      - Conv2d + MaxPool2d + 2 Residual Blocks
    - Much deeper than DQN (15 conv layers vs 3)
    """

    def __init__(self, in_channels=4):
        super().__init__()

        # Sequence 1: 4 -> 16 channels
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1a = ResidualBlock(16)
        self.res1b = ResidualBlock(16)

        # Sequence 2: 16 -> 32 channels
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res2a = ResidualBlock(32)
        self.res2b = ResidualBlock(32)

        # Sequence 3: 32 -> 32 channels
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res3a = ResidualBlock(32)
        self.res3b = ResidualBlock(32)

        # Output size: 32 * 11 * 11 = 3872 (for 84x84 input)
        self.output_size = 32 * 11 * 11

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x / 255.0  # Normalize

        # Sequence 1
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.res1a(x)
        x = self.res1b(x)

        # Sequence 2
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.res2a(x)
        x = self.res2b(x)

        # Sequence 3
        x = self.conv3(x)
        x = self.pool3(x)
        x = self.res3a(x)
        x = self.res3b(x)

        x = F.relu(x)
        x = x.reshape(x.size(0), -1)
        return x


class NatureCNN(nn.Module):
    """
    Improved Nature DQN CNN with LayerNorm
    More stable training than vanilla DQN CNN
    """

    def __init__(self, in_channels=4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Output size: 64 * 7 * 7 = 3136
        self.output_size = 3136

        # LayerNorm for stability (applied after flattening)
        self.layer_norm = nn.LayerNorm(self.output_size)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)
        x = self.layer_norm(x)
        return x


class DuelingQNetwork(nn.Module):
    """
    Dueling Q-Network architecture

    Separates Q(s,a) into:
    - V(s): state value (how good is this state?)
    - A(s,a): advantage (how much better is action a than average?)

    Q(s,a) = V(s) + A(s,a) - mean(A(s,:))

    This helps the network learn which states are valuable
    regardless of action choice.
    """

    def __init__(self, encoder, num_actions=18, hidden_dim=512):
        super().__init__()
        self.encoder = encoder
        self.num_actions = num_actions

        encoder_output_size = encoder.output_size

        # Value stream
        self.value_fc1 = nn.Linear(encoder_output_size, hidden_dim)
        self.value_ln = nn.LayerNorm(hidden_dim)
        self.value_fc2 = nn.Linear(hidden_dim, 1)

        # Advantage stream
        self.adv_fc1 = nn.Linear(encoder_output_size, hidden_dim)
        self.adv_ln = nn.LayerNorm(hidden_dim)
        self.adv_fc2 = nn.Linear(hidden_dim, num_actions)

        self._initialize_weights()

    def _initialize_weights(self):
        # Initialize FC layers
        for fc in [self.value_fc1, self.adv_fc1]:
            nn.init.kaiming_normal_(fc.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(fc.bias, 0)

        # Small initialization for output layers
        for fc in [self.value_fc2, self.adv_fc2]:
            nn.init.uniform_(fc.weight, -3e-3, 3e-3)
            nn.init.constant_(fc.bias, 0)

    def forward(self, states):
        features = self.encoder(states)

        # Value stream
        v = F.relu(self.value_ln(self.value_fc1(features)))
        v = self.value_fc2(v)  # (batch, 1)

        # Advantage stream
        a = F.relu(self.adv_ln(self.adv_fc1(features)))
        a = self.adv_fc2(a)  # (batch, num_actions)

        # Combine: Q = V + A - mean(A)
        q = v + a - a.mean(dim=-1, keepdim=True)
        return q


class ImprovedPolicy(nn.Module):
    """
    Improved policy network with:
    - Deeper FC layers
    - LayerNorm for stability
    - Better initialization
    """

    def __init__(self, encoder, num_actions=18, hidden_dim=512):
        super().__init__()
        self.encoder = encoder

        encoder_output_size = encoder.output_size

        # Deeper FC head with LayerNorm
        self.fc1 = nn.Linear(encoder_output_size, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_actions)

        self._initialize_weights()

    def _initialize_weights(self):
        for fc in [self.fc1, self.fc2]:
            nn.init.kaiming_normal_(fc.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(fc.bias, 0)

        # Small init for output layer
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.constant_(self.fc3.bias, 0)

    def forward(self, states):
        features = self.encoder(states)

        x = F.relu(self.ln1(self.fc1(features)))
        x = F.relu(self.ln2(self.fc2(x)))
        logits = self.fc3(x)

        # Stable log_softmax
        log_action_probs = F.log_softmax(logits, dim=-1)
        action_probs = log_action_probs.exp()

        # Prevent log(0)
        z = (action_probs == 0.0).float() * 1e-8
        log_action_probs = torch.log(action_probs + z)

        return action_probs, log_action_probs

    def sample_action(self, states):
        action_probs, _ = self.forward(states)
        dist = torch.distributions.Categorical(action_probs)
        return dist.sample()

    def get_action_info(self, states):
        return self.forward(states)


class DiscreteSacAgent:
    """
    Discrete SAC with improved network architectures:
    - IMPALA CNN or Nature CNN with LayerNorm
    - Dueling Q-Networks
    - Deeper policy network
    - Alpha lower bound to prevent collapse
    - Optionally shared encoder (with stop_actor_grads)
    """

    def __init__(
            self,
            num_actions=18,
            lr=3e-4,
            gamma=0.99,
            buffer_size=100000,
            batch_size=64,
            tau_soft_update=0.005,
            target_entropy_scale=0.89,
            alpha_lr=1e-4,  # Slower alpha learning
            initial_alpha=0.2,
            alpha_min=0.01,  # NEW: Minimum alpha to prevent collapse
            hidden_dim=512,
            use_impala_cnn=False,  # Set True for deeper CNN
            share_encoder=False,  # Share encoder between actor/critic
            device='cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau_soft_update
        self.device = device
        self.alpha_min = alpha_min
        self.share_encoder = share_encoder

        # Target entropy
        self.target_entropy = target_entropy_scale * np.log(num_actions)

        # Alpha (temperature)
        self.log_alpha = torch.tensor(
            [np.log(initial_alpha)],
            requires_grad=True,
            device=device,
            dtype=torch.float32
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        # Create encoder(s)
        if use_impala_cnn:
            print("Using IMPALA CNN (deeper, more powerful)")
            if share_encoder:
                shared_encoder = ImpalaCNN(in_channels=4).to(device)
                policy_encoder = shared_encoder
                q1_encoder = shared_encoder
                q2_encoder = shared_encoder
            else:
                policy_encoder = ImpalaCNN(in_channels=4).to(device)
                q1_encoder = ImpalaCNN(in_channels=4).to(device)
                q2_encoder = ImpalaCNN(in_channels=4).to(device)
        else:
            print("Using Nature CNN with LayerNorm")
            if share_encoder:
                shared_encoder = NatureCNN(in_channels=4).to(device)
                policy_encoder = shared_encoder
                q1_encoder = shared_encoder
                q2_encoder = shared_encoder
            else:
                policy_encoder = NatureCNN(in_channels=4).to(device)
                q1_encoder = NatureCNN(in_channels=4).to(device)
                q2_encoder = NatureCNN(in_channels=4).to(device)

        # Networks
        self.pi = ImprovedPolicy(policy_encoder, num_actions, hidden_dim).to(device)
        self.q1 = DuelingQNetwork(q1_encoder, num_actions, hidden_dim).to(device)
        self.q2 = DuelingQNetwork(q2_encoder, num_actions, hidden_dim).to(device)

        # Target networks (always separate encoders for targets)
        if use_impala_cnn:
            q1_target_encoder = ImpalaCNN(in_channels=4).to(device)
            q2_target_encoder = ImpalaCNN(in_channels=4).to(device)
        else:
            q1_target_encoder = NatureCNN(in_channels=4).to(device)
            q2_target_encoder = NatureCNN(in_channels=4).to(device)

        self.q1_target = DuelingQNetwork(q1_target_encoder, num_actions, hidden_dim).to(device)
        self.q2_target = DuelingQNetwork(q2_target_encoder, num_actions, hidden_dim).to(device)

        # Initialize targets
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        # Optimizers
        self.optimizer_pi = torch.optim.Adam(self.pi.parameters(), lr=lr, eps=1e-4)
        self.optimizer_q = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=lr,
            eps=1e-4
        )

        # Replay memory
        self.memory = ReplayMemory(capacity=buffer_size, batch_size=batch_size, device=device)

        # Diagnostics
        self.diagnostics = {
            'q_loss': [], 'pi_loss': [], 'alpha': [],
            'entropy': [], 'q_values_mean': [], 'alpha_loss': []
        }

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def sample_action(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.pi.sample_action(state_tensor)
        return action.item()

    @torch.no_grad()
    def greedy_action(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action_probs, _ = self.pi.get_action_info(state_tensor)
        return torch.argmax(action_probs, dim=-1).item()

    def update(self):
        if len(self.memory) < self.batch_size:
            return None, None, None

        batch = self.memory.sample()
        states, actions, rewards, next_states, terminateds = batch

        alpha = self.log_alpha.exp()

        # ==================== Q-NETWORK UPDATE ====================
        with torch.no_grad():
            next_action_probs, next_log_action_probs = self.pi.get_action_info(next_states)
            next_q1_target = self.q1_target(next_states)
            next_q2_target = self.q2_target(next_states)
            next_q_target = torch.min(next_q1_target, next_q2_target)

            # V(s') = Σ_a π(a|s') * [Q(s',a) - α * log π(a|s')]
            next_v = (next_action_probs * (next_q_target - alpha * next_log_action_probs)).sum(dim=-1)
            q_target = rewards + self.gamma * (1 - terminateds) * next_v

        current_q1 = self.q1(states)
        current_q2 = self.q2(states)
        current_q1_taken = current_q1.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        current_q2_taken = current_q2.gather(1, actions.unsqueeze(-1)).squeeze(-1)

        q1_loss = F.mse_loss(current_q1_taken, q_target)
        q2_loss = F.mse_loss(current_q2_taken, q_target)
        q_loss = q1_loss + q2_loss

        self.optimizer_q.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q1.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.q2.parameters(), max_norm=1.0)
        self.optimizer_q.step()

        # ==================== POLICY UPDATE ====================
        action_probs, log_action_probs = self.pi.get_action_info(states)

        with torch.no_grad():
            q1_pi = self.q1(states)
            q2_pi = self.q2(states)
            min_q_pi = torch.min(q1_pi, q2_pi)

        inside_term = alpha.detach() * log_action_probs - min_q_pi
        policy_loss = (action_probs * inside_term).sum(dim=-1).mean()

        self.optimizer_pi.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.pi.parameters(), max_norm=1.0)
        self.optimizer_pi.step()

        # ==================== ALPHA UPDATE ====================
        with torch.no_grad():
            action_probs_alpha, log_action_probs_alpha = self.pi.get_action_info(states)

        alpha_loss = (action_probs_alpha *
                      (-self.log_alpha.exp() * (log_action_probs_alpha + self.target_entropy))).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # FIXED: Clamp alpha to prevent collapse
        with torch.no_grad():
            self.log_alpha.clamp_(min=np.log(self.alpha_min))

        # ==================== SOFT UPDATE ====================
        self._soft_update_targets()

        # ==================== DIAGNOSTICS ====================
        with torch.no_grad():
            entropy = -(action_probs * log_action_probs).sum(dim=-1).mean().item()

        self.diagnostics['q_loss'].append(q_loss.item() / 2)
        self.diagnostics['pi_loss'].append(policy_loss.item())
        self.diagnostics['alpha'].append(alpha.item())
        self.diagnostics['entropy'].append(entropy)
        self.diagnostics['q_values_mean'].append(min_q_pi.mean().item())
        self.diagnostics['alpha_loss'].append(alpha_loss.item())

        return q_loss.item() / 2, policy_loss.item(), alpha.item()

    @torch.no_grad()
    def _soft_update_targets(self):
        for target_param, param in zip(self.q1_target.parameters(), self.q1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for target_param, param in zip(self.q2_target.parameters(), self.q2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, filename: str):
        torch.save({
            'pi': self.pi.state_dict(),
            'q1': self.q1.state_dict(),
            'q2': self.q2.state_dict(),
            'q1_target': self.q1_target.state_dict(),
            'q2_target': self.q2_target.state_dict(),
            'log_alpha': self.log_alpha,
            'diagnostics': self.diagnostics
        }, filename)

    def load(self, filename: str):
        checkpoint = torch.load(filename, weights_only=False, map_location=self.device)
        self.pi.load_state_dict(checkpoint['pi'])
        self.q1.load_state_dict(checkpoint['q1'])
        self.q2.load_state_dict(checkpoint['q2'])
        self.q1_target.load_state_dict(checkpoint['q1_target'])
        self.q2_target.load_state_dict(checkpoint['q2_target'])
        self.log_alpha = checkpoint['log_alpha'].to(self.device)
        if 'diagnostics' in checkpoint:
            self.diagnostics = checkpoint['diagnostics']
