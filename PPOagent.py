import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import config as cfg

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(cfg.INPUT_DIMS, cfg.HIDDEN_1)
        self.fc2 = nn.Linear(cfg.HIDDEN_1, cfg.HIDDEN_2)
        self.fc3 = nn.Linear(cfg.HIDDEN_2, 1)
        
        # Orthogonal initialization for training stability
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)
        
        # Trainable log standard deviation for exploration
        self.log_std = nn.Parameter(torch.ones(1) * np.log(cfg.SIGMA_INIT))

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        mu = torch.tanh(self.fc3(x)) # Output centered action
        std = torch.exp(torch.clamp(self.log_std, min=-3.0, max=0.5))
        return mu, std

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.INPUT_DIMS, cfg.HIDDEN_1), nn.LayerNorm(cfg.HIDDEN_1), nn.ReLU(),
            nn.Linear(cfg.HIDDEN_1, cfg.HIDDEN_2), nn.LayerNorm(cfg.HIDDEN_2), nn.ReLU(),
            nn.Linear(cfg.HIDDEN_2, 1))
        
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

    def forward(self, x):
        return self.net(x)

class PPOAgent:
    def __init__(self):
        self.actor  = Actor().to(cfg.DEVICE)
        self.critic = Critic().to(cfg.DEVICE)
        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=cfg.LR_ACTOR)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.LR_CRITIC)
        
        self.actor_scheduler  = optim.lr_scheduler.ExponentialLR(self.actor_opt,  gamma=cfg.LR_DECAY_RATE)
        self.critic_scheduler = optim.lr_scheduler.ExponentialLR(self.critic_opt, gamma=cfg.LR_DECAY_RATE)
        
        self.current_std = cfg.SIGMA_INIT
        self._clear_buffer()
        self._traj_start = 0

    def select_action(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).to(cfg.DEVICE)
        with torch.no_grad():
            mu, std = self.actor(obs_t)
            value = self.critic(obs_t).item()
            if deterministic:
                action, log_prob = mu, 0.0
            else:
                dist = Normal(mu, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(-1).item()
        return action.cpu().numpy().flatten(), log_prob, value

    def start_trajectory(self):
        self._traj_start = len(self.buf_reward)

    def store_transition(self, obs, action, reward, value, log_prob, done):
        self.buf_obs.append(obs)
        self.buf_action.append(action)
        self.buf_reward.append(reward)
        self.buf_value.append(value)
        self.buf_logprob.append(log_prob)
        self.buf_done.append(float(done))

    def finish_trajectory(self, last_value):
        path = slice(self._traj_start, None)
        rewards = self.buf_reward[path]
        values = self.buf_value[path] + [last_value]
        dones = self.buf_done[path]
        
        # Generalized Advantage Estimation (GAE)
        gae, advantages = 0.0, []
        for t in reversed(range(len(rewards))):
            nd = 1.0 - dones[t]
            delta = rewards[t] + cfg.GAMMA * values[t+1] * nd - values[t]
            gae = delta + cfg.GAMMA * cfg.GAE_LAMBDA * nd * gae
            advantages.insert(0, gae)
        self.buf_advantage.extend(advantages)

        # Monte Carlo Returns
        mc_ret = 0.0 if dones[-1] else last_value
        mc_returns = []
        for t in reversed(range(len(rewards))):
            mc_ret = rewards[t] + cfg.GAMMA * mc_ret * (1.0 - dones[t])
            mc_returns.insert(0, mc_ret)
        self.buf_mc_return.extend(mc_returns)

    def _clear_buffer(self):
        self.buf_obs, self.buf_action, self.buf_reward = [], [], []
        self.buf_value, self.buf_logprob, self.buf_done = [], [], []
        self.buf_advantage, self.buf_mc_return = [], []
        self._traj_start = 0

    def learn(self):
        n = len(self.buf_obs)
        if n < cfg.MIN_BUFFER_SIZE:
            return 0.0, 0.0

        # Convert buffers to tensors
        states     = torch.as_tensor(np.array(self.buf_obs), dtype=torch.float32).to(cfg.DEVICE)
        actions    = torch.as_tensor(np.array(self.buf_action), dtype=torch.float32).to(cfg.DEVICE)
        old_logps  = torch.as_tensor(np.array(self.buf_logprob), dtype=torch.float32).to(cfg.DEVICE)
        advantages = torch.as_tensor(np.array(self.buf_advantage), dtype=torch.float32).to(cfg.DEVICE)
        old_values = torch.as_tensor(np.array(self.buf_value), dtype=torch.float32).to(cfg.DEVICE)
        returns    = advantages + old_values

        # Calculate Explained Variance
        mc_returns_np = np.array(self.buf_mc_return, dtype=np.float32)
        old_vals_np = old_values.cpu().numpy()
        var_mc = np.var(mc_returns_np)
        ev = 1.0 - np.var(mc_returns_np - old_vals_np) / (var_mc + 1e-8) if var_mc > 1e-8 else 0.0

        # Advantage Normalization
        adv_raw = np.array(self.buf_advantage)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        indices = np.arange(n)
        all_c, all_a, all_e = [], [], []

        for epoch in range(cfg.PPO_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, n, cfg.MINI_BATCH_SIZE):
                mb = indices[start:start+cfg.MINI_BATCH_SIZE]
                
                # Actor Optimization
                mu, std = self.actor(states[mb])
                dist = Normal(mu, std)
                new_logps = dist.log_prob(actions[mb]).sum(-1).squeeze()
                entropy = dist.entropy().mean()
                
                ratio = torch.exp(new_logps - old_logps[mb])
                surr1 = ratio * advantages[mb]
                surr2 = torch.clamp(ratio, 1-cfg.EPS_CLIP, 1+cfg.EPS_CLIP) * advantages[mb]
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic Optimization with Clipping
                value_pred = self.critic(states[mb]).squeeze()
                value_clipped = old_values[mb] + torch.clamp(value_pred - old_values[mb], -cfg.EPS_CLIP_VALUE, cfg.EPS_CLIP_VALUE)
                
                critic_loss1 = nn.functional.smooth_l1_loss(value_pred, returns[mb])
                critic_loss2 = nn.functional.smooth_l1_loss(value_clipped, returns[mb])
                critic_loss = torch.max(critic_loss1, critic_loss2)

                # Backprop
                self.actor_opt.zero_grad()
                (actor_loss - cfg.ENTROPY_COEF * entropy).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.MAX_GRAD_NORM)
                self.actor_opt.step()

                self.critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.MAX_GRAD_NORM)
                self.critic_opt.step()

                all_c.append(critic_loss.item())
                all_a.append(actor_loss.item())
                all_e.append(entropy.item())

        # Update schedulers and noise
        self.actor_scheduler.step()
        self.critic_scheduler.step()
        self.current_std = max(cfg.SIGMA_MIN, self.current_std * cfg.SIGMA_DECAY)
        with torch.no_grad():
            self.actor.log_std.fill_(np.log(self.current_std))
            
        self._clear_buffer()
        return (np.mean(all_c), np.mean(all_a), ev, np.mean(all_e), float(adv_raw.mean()), float(adv_raw.std()))

    def save(self, path):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'critic_opt': self.critic_opt.state_dict(),
            'actor_sched': self.actor_scheduler.state_dict(),
            'critic_sched': self.critic_scheduler.state_dict(),
            'current_std': self.current_std,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=cfg.DEVICE, weights_only=False)
        self.actor.load_state_dict(ckpt['actor_state_dict'])
        self.critic.load_state_dict(ckpt['critic_state_dict'])
        self.actor_opt.load_state_dict(ckpt['actor_opt'])
        self.critic_opt.load_state_dict(ckpt['critic_opt'])
        self.actor_scheduler.load_state_dict(ckpt['actor_sched'])
        self.critic_scheduler.load_state_dict(ckpt['critic_sched'])
        self.current_std = ckpt['current_std']