import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)

def make_env(render=False):
    env = gym.make("FetchPushDense-v4", render_mode="human" if render else None)
    return env

def get_env_info(env):
    obs_space = env.observation_space
    action_space = env.action_space
    obs_dim = obs_space["observation"].shape[0]
    action_dim = action_space.shape[0]
    goal_dim = obs_space["desired_goal"].shape[0]

    state_dim = obs_dim + goal_dim

    return state_dim, action_dim

def get_env_state(obs):
    observation = obs["observation"]
    goal = obs["desired_goal"]

    state = np.concatenate([observation, goal], axis=0)
    return state.astype(np.float32)

    
