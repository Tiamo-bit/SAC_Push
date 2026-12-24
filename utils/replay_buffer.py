import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity, state_dim, action_dim, device):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        ##这里为什么不使用if语句当满了的时候变为0呢？因为使用取模可以避免每次存入都进行判断
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self,batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)
        states = torch.as_tensor(
            self.states[indices],
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            self.actions[indices],
            dtype=torch.float32,
            device=self.device
        )
        rewards = torch.as_tensor(
            self.rewards[indices],
            dtype=torch.float32,
            device=self.device
        )
        next_states = torch.as_tensor(
            self.next_states[indices],
            dtype=torch.float32,
            device=self.device
        )
        dones = torch.as_tensor(
            self.dones[indices],
            dtype=torch.float32,
            device=self.device
        )
        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        return self.size