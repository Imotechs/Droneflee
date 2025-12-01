
import torch.nn as nn
import torch.optim as optim
import torch
from torch.distributions.normal import Normal

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes=(256, 256)):
        super().__init__()

        def mlp(in_dim, hidden_sizes, out_dim):
            layers = []
            last_dim = in_dim
            for h in hidden_sizes:
                layers.append(nn.Linear(last_dim, h))
                layers.append(nn.ReLU())
                last_dim = h
            layers.append(nn.Linear(last_dim, out_dim))
            return nn.Sequential(*layers)

        self.actor_mean = mlp(obs_dim, hidden_sizes, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))    # learnable std
        self.critic = mlp(obs_dim, hidden_sizes, 1)

    def actor_dist(self, obs):
        mean = self.actor_mean(obs)
        std = torch.exp(self.log_std)
        return Normal(mean, std)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

