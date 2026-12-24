import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.fc1(state)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        mean = self.mean(x)
        log_std = self.log_std(x)
        ## 这里使用torch.clamp来限制log_std的范围，防止数值过大或过小导致训练不稳定，和下面的tahn原理和功能不一样（clamp是将超出部分直接截断）
        log_std = torch.clamp(log_std, min=-20, max=2)

        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = torch.exp(log_std)
        normal = Normal(mean, std)
        u = normal.rsample()

        action = torch.tanh(u)
        mean_action = torch.tanh(mean)
        ##log_prob的计算是为了计算动作的对数概率密度，通过对正态分布进行采样，然后通过tanh函数将其映射到动作空间。log_prob的计算公式为：
        log_prob = normal.log_prob(u) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob, mean_action
