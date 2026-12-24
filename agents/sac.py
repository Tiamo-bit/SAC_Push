import torch
import torch.nn.functional as F
import numpy as np
import copy

from torch.optim import Adam
from agents.actor import Actor
from agents.critic import Critic

class SAC:
    def __init__(self,state_dim, action_dim, config):
        self.config = config
        self.device = config.device
        self.gamma = config.gamma
        self.tau = config.tau
        self.batch_size = config.batch_size

        self.actor = Actor(state_dim, 
                           action_dim, 
                           config.hidden_dim).to(self.device)
        self.critic = Critic(state_dim,
                             action_dim, 
                            config.hidden_dim).to(self.device)

        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.critic_target.requires_grad_(False)

        self.actor_optimizer = Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=config.critic_lr)

        self.automatic_entropy_tuning = config.automatic_entropy_tuning
        if self.automatic_entropy_tuning:
            self.target_entropy = -np.prod(action_dim).item()
            self.log_alpha = torch.tensor(
                np.log(config.initial_alpha), 
                dtype=torch.float32,
                requires_grad=True, 
                device=self.device
            )
            self.alpha_optimizer = Adam([self.log_alpha], 
                                        lr=config.alpha_lr)
            
            self.alpha = self.log_alpha.exp()
            self.alpha = self.alpha.detach()

        else:
            self.alpha = torch.tensor(
                config.initial_alpha,
                dtype=torch.float32,
                device=self.device
            )


    def select_action(self, state, evaluate=False):
        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        )
        state = state.unsqueeze(0)

        with torch.no_grad():
            action, _, mean_action = self.actor.sample(state)
            if evaluate:
                action =  mean_action
            else:
                action = action
        action = action.squeeze(0)

        return action.cpu().numpy()

    def update_critic(self,batch):
        states, actions, rewards, next_states, dones = batch

        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            next_q1, next_q2 = self.critic_target(next_states, next_actions)
            min_next_q = torch.min(next_q1, next_q2)
            next_value = min_next_q - self.alpha * next_log_probs
            target_q = rewards + (1 - dones) * self.gamma * next_value

        current_q1, current_q2 = self.critic(states, actions)
        q1_Loss = F.mse_loss(current_q1, target_q)
        q2_Loss = F.mse_loss(current_q2, target_q)
        critic_loss = q1_Loss + q2_Loss
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        return critic_loss.item()

    def update_actor_and_alpha(self, states):
        self.critic.requires_grad_(False)
        actions, log_probs, _ = self.actor.sample(states)
        q1, q2 = self.critic(states, actions)
        min_q = torch.min(q1, q2)

        actor_loss = (self.alpha * log_probs - min_q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)
        if self.automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            self.alpha = self.log_alpha.exp().detach()

        return (actor_loss.item(),
                alpha_loss.item() if self.automatic_entropy_tuning else 0.0,
                self.alpha.item()
        )

    def soft_update(self):
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def update(self, replay_buffer):
        batch = replay_buffer.sample(self.batch_size)
        critic_loss = self.update_critic(batch)
        states= batch[0]
        actor_loss, alpha_loss, alpha = self.update_actor_and_alpha(states)
        self.soft_update()
        return {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "alpha_loss": alpha_loss,
            "alpha": alpha
        }
    def save(self, path, step):
        checkpoint = {}
        checkpoint['step'] = step
        checkpoint['actor'] = self.actor.state_dict()
        checkpoint['critic'] = self.critic.state_dict()
        checkpoint['critic_target'] = self.critic_target.state_dict()
        checkpoint['actor_optimizer'] = self.actor_optimizer.state_dict()
        checkpoint['critic_optimizer'] = self.critic_optimizer.state_dict()
        checkpoint['automatic_entropy_tuning'] = self.automatic_entropy_tuning
        checkpoint['alpha'] = self.alpha
        if self.automatic_entropy_tuning:
            checkpoint['log_alpha'] = self.log_alpha.detach()
            checkpoint['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        torch.save(checkpoint, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        if self.automatic_entropy_tuning != checkpoint['automatic_entropy_tuning']:
            raise ValueError("自动温度调节配置与保存的模型不一致")
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        if self.automatic_entropy_tuning:
            with torch.no_grad():
                self.log_alpha.copy_(checkpoint['log_alpha'])
                self.alpha = self.log_alpha.exp()
                self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
        else:
            self.alpha = checkpoint['alpha']

        return checkpoint['step']




            


