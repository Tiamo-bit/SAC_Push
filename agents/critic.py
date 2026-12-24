import torch
import torch.nn as nn
import torch.nn.functional as F

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        self.q1_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q1_value = nn.Linear(hidden_dim, 1)
        self.q2_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q2_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q2_value = nn.Linear(hidden_dim, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        q1 = self.q1_fc1(x)
        q1 = F.relu(q1)
        q1 = self.q1_fc2(q1)
        q1 = F.relu(q1)
        q1 = self.q1_value(q1)

        q2 = self.q2_fc1(x)
        q2 = F.relu(q2)
        q2 = self.q2_fc2(q2)
        q2 = F.relu(q2)
        q2 = self.q2_value(q2)

        return q1, q2
