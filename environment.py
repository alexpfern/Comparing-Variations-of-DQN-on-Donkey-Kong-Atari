import numpy as np
import pandas as pd
import gymnasium as gym
import ale_py
gym.register_envs(ale_py)
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

def make_env(render_mode=None):
    env = gym.make("ALE/DonkeyKong-v5", frameskip=1, render_mode=render_mode)
    env = AtariPreprocessing(
        env,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False
    )
    env = FrameStackObservation(env, stack_size=4)
    return env