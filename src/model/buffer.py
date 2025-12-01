
import numpy as np
import torch

class RolloutBuffer:
    def __init__(self, n_steps, obs_dim, act_dim, device="cpu"):
        self.n_steps = n_steps
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        self.reset()

    def reset(self):
        self.observations = np.zeros((self.n_steps, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.n_steps, self.act_dim), dtype=np.float32)
        self.raw_actions = np.zeros((self.n_steps, self.act_dim), dtype=np.float32)
        self.log_probs = np.zeros((self.n_steps,), dtype=np.float32)
        self.rewards = np.zeros((self.n_steps,), dtype=np.float32)
        self.dones = np.zeros((self.n_steps,), dtype=np.float32)
        self.values = np.zeros((self.n_steps,), dtype=np.float32)
        self.ptr = 0

    def add(self, obs, action, raw_action, log_prob, reward, done, value):
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.raw_actions[self.ptr] = raw_action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_returns_and_advantages(self, last_value, gamma, gae_lambda):
        adv = np.zeros_like(self.rewards)
        last_gae = 0

        for t in reversed(range(self.n_steps)):
            nonterminal = 1 - self.dones[t]
            next_value = last_value if t == self.n_steps - 1 else self.values[t + 1]

            delta = self.rewards[t] + gamma * next_value * nonterminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
            adv[t] = last_gae

        returns = adv + self.values

        # normalize advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        self.advantages = adv.astype(np.float32)
        self.returns = returns.astype(np.float32)

    def get_torch_batches(self, batch_size, device):
        idxs = np.arange(self.n_steps)
        np.random.shuffle(idxs)

        for start in range(0, self.n_steps, batch_size):
            end = start + batch_size
            b = idxs[start:end]

            yield (
                torch.as_tensor(self.observations[b], device=device),
                torch.as_tensor(self.actions[b], device=device),
                torch.as_tensor(self.raw_actions[b], device=device),
                torch.as_tensor(self.log_probs[b], device=device),
                torch.as_tensor(self.returns[b], device=device),
                torch.as_tensor(self.advantages[b], device=device),
            )


