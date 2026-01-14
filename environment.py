"""
Standardized Riverraid environment setup.
All algorithms use this single source of truth.
"""

import gymnasium as gym
import ale_py

# Register ALE environments
gym.register_envs(ale_py)


def create_env(env_name="ALE/Riverraid-v5", render_mode=None):
    """
    Create standardized Riverraid environment.

    Configuration:
    - Environment: ALE/Riverraid-v5 (newer version)
    - Preprocessing: AtariPreprocessing with standard settings
    - noop_max=30: Random episode starts (prevents overfitting)
    - frame_skip=4: Standard temporal resolution
    - screen_size=84: Standard DQN resolution
    - Action space: 18 actions (full Riverraid action space)
    - Frame stack: 4 frames

    Returns:
        gym.Env: Configured Riverraid environment

    Observation shape: (4, 84, 84)
    Action space: Discrete(18)
    """
    env = gym.make(env_name, render_mode=render_mode, frameskip=1)
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=False
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    return env


if __name__ == "__main__":
    # Quick test
    print("Testing environment creation...")
    env = create_env()
    print(f"✓ Environment created: ALE/Riverraid-v5")
    print(f"✓ Observation shape: {env.observation_space.shape}")
    print(f"✓ Action space: {env.action_space.n} actions")

    obs, info = env.reset()
    print(f"✓ Environment reset successful")

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"✓ Environment step successful")
    print(f"\nAll tests passed!")
    env.close()
