"""
Algorithms package for Riverraid RL training

Available algorithms:
- SAC (Soft Actor-Critic)
- DDQN (Double DQN)
- PPO (Proximal Policy Optimization)
"""

from .sac import DiscreteSacAgent
from .ddqn import DDQNAgent
from .ppo import PPOAgent

__all__ = ['DiscreteSacAgent', 'DDQNAgent', 'PPOAgent']
