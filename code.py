import copy
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def to_tensor(x, device):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().to(device)
    return torch.tensor(x, dtype=torch.float32, device=device)


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(tau * sp.data + (1.0 - tau) * tp.data)

class ReplayBuffer:
    def __init__(self, capacity: int, n_agents: int):
        self.capacity = capacity
        self.n_agents = n_agents
        self.memory = []
        self.idx = 0

    def push(self, obs, actions, rewards, next_obs, dones):
        data = (tuple(obs), tuple(actions), tuple(rewards), tuple(next_obs), tuple(dones if isinstance(dones, (list, tuple)) else [dones]*self.n_agents))
        if len(self.memory) < self.capacity:
            self.memory.append(data)
        else:
            self.memory[self.idx] = data
        self.idx = (self.idx + 1) % self.capacity

    def sample(self, batch_size: int):
        batch = random.sample(self.memory, batch_size)
        obs_b, act_b, rew_b, next_obs_b, done_b = zip(*batch)
        return list(obs_b), list(act_b), list(rew_b), list(next_obs_b), list(done_b)

    def __len__(self):
        return len(self.memory)
    
class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=(128, 128), out_act=None):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)
        self.out_act = out_act

    def forward(self, x):
        y = self.net(x)
        if self.out_act is not None:
            y = self.out_act(y)
        return y


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(128, 128)):
        super().__init__()
        self.policy = MLP(obs_dim, act_dim, hidden, out_act=nn.Tanh())

    def forward(self, obs):
        return self.policy(obs)


class Critic(nn.Module):
    def __init__(self, total_obs_dim, total_act_dim, hidden=(256, 256)):
        super().__init__()
        self.q = MLP(total_obs_dim + total_act_dim, 1, hidden, out_act=None)

    def forward(self, obs_cat, act_cat):
        z = torch.cat([obs_cat, act_cat], dim=-1)
        return self.q(z)

class OUNoise:
    def __init__(self, size, mu=0.0, theta=0.15, sigma=0.2):
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.size = size
        self.state = np.ones(self.size) * self.mu

    def reset(self):
        self.state = np.ones(self.size) * self.mu

    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(*self.state.shape)
        self.state = self.state + dx
        return self.state

@dataclass
class AgentConfig:
    obs_dim: int
    act_dim: int
    actor_lr: float = 1e-3
    critic_lr: float = 2e-3
    gamma: float = 0.99
    tau: float = 0.01
    hidden_actor: Tuple[int, int] = (128, 128)
    hidden_critic: Tuple[int, int] = (256, 256)
    noise_sigma: float = 0.2


class Agent:
    def __init__(self, cfg: AgentConfig, total_obs_dim: int, total_act_dim: int, device="cpu"):
        self.cfg = cfg
        self.device = device

        self.actor = Actor(cfg.obs_dim, cfg.act_dim, cfg.hidden_actor).to(device)
        self.actor_target = copy.deepcopy(self.actor).to(device)

        self.critic = Critic(total_obs_dim, total_act_dim, cfg.hidden_critic).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.noise = OUNoise(cfg.act_dim, sigma=cfg.noise_sigma)

    def act(self, obs_np: np.ndarray, explore=True):
        obs_t = to_tensor(obs_np, self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(obs_t).cpu().numpy()[0]
        if explore:
            a = a + self.noise.sample()
        return np.clip(a, -1.0, 1.0)

    def reset_noise(self):
        self.noise.reset()

    def update(self, batch, agents, agent_idx):
        obs_b, act_b, rew_b, next_obs_b, done_b = batch
        B = len(obs_b)

        # Build tensors
        obs_list = [np.stack([obs_b[b][agent_idx] for b in range(B)], axis=0) for agent_idx in range(len(agents))]
        next_obs_list = [np.stack([next_obs_b[b][agent_idx] for b in range(B)], axis=0) for agent_idx in range(len(agents))]
        act_list = [np.stack([act_b[b][agent_idx] for b in range(B)], axis=0) for agent_idx in range(len(agents))]
        rew = np.stack([rew_b[b][agent_idx] for b in range(B)], axis=0).astype(np.float32)
        done = np.stack([done_b[b][agent_idx] for b in range(B)], axis=0).astype(np.float32)

        obs_cat = to_tensor(np.concatenate(obs_list, axis=-1), self.device)
        next_obs_cat = to_tensor(np.concatenate(next_obs_list, axis=-1), self.device)
        act_cat = to_tensor(np.concatenate(act_list, axis=-1), self.device)
        rew_t = to_tensor(rew, self.device).unsqueeze(-1)
        done_t = to_tensor(done, self.device).unsqueeze(-1)

        with torch.no_grad():
            next_acts = []
            for j, ag in enumerate(agents):
                next_acts.append(ag.actor_target(to_tensor(next_obs_list[j], self.device)))
            next_act_cat = torch.cat(next_acts, dim=-1)
            q_target = self.critic_target(next_obs_cat, next_act_cat)
            y = rew_t + (1.0 - done_t) * agents[agent_idx].cfg.gamma * q_target  

        # Critic update
        q = self.critic(obs_cat, act_cat)
        critic_loss = nn.MSELoss()(q, y.detach())
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        cur_acts = []
        for j, ag in enumerate(agents):
            if j == agent_idx:
                cur_acts.append(ag.actor(to_tensor(obs_list[j], self.device)))
            else:
                cur_acts.append(ag.actor(to_tensor(obs_list[j], self.device)).detach())
        cur_act_cat = torch.cat(cur_acts, dim=-1)
        actor_loss = -self.critic(obs_cat, cur_act_cat).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        soft_update(self.actor_target, self.actor, self.cfg.tau)
        soft_update(self.critic_target, self.critic, self.cfg.tau)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item())
        }

@dataclass
class ChDBConfig:
    population: int = 12
    iterations: int = 5
    chaotic_r: float = 3.9    
    update_every_episodes: int = 20
    perturb_scale: float = 0.05 
    rollout_steps: int = 200      
    gamma: float = 0.99

def logistic_map_sequence(seed: float, r: float, length: int) -> np.ndarray:
    x = seed
    seq = []
    for _ in range(length):
        x = r * x * (1.0 - x)
        seq.append(x)
    return np.array(seq, dtype=np.float32)


def perturb_params_with_chaos(model: nn.Module, chaos_vec: np.ndarray, scale: float):
    new_model = copy.deepcopy(model)
    flat_noise = (chaos_vec - 0.5) * 2.0  
    all_params = []
    for p in new_model.parameters():
        all_params.append(p.data.view(-1))
    total = sum(p.numel() for p in new_model.parameters())
    # tile/trim noise
    tile = math.ceil(total / len(flat_noise))
    noise_full = np.tile(flat_noise, tile)[:total]
    idx = 0
    with torch.no_grad():
        for p in new_model.parameters():
            n = p.numel()
            chunk = torch.from_numpy(noise_full[idx:idx+n]).float().to(p.device).view_as(p)
            p.data = p.data * (1.0 + scale * chunk)
            idx += n
    return new_model


def evaluate_policies(env, actors: List[Actor], rollout_steps: int, device="cpu") -> float:
    obs = env.reset()
    total_return = 0.0
    disc = 1.0
    gamma = 0.99
    for _ in range(rollout_steps):
        with torch.no_grad():
            actions = []
            for i, actor in enumerate(actors):
                o = to_tensor(obs[i], device).unsqueeze(0)
                a = actor(o).cpu().numpy()[0]
                actions.append(np.clip(a, -1.0, 1.0))
        next_obs, rewards, dones, _ = env.step(actions)
        total_return += disc * float(np.mean(rewards))  
        disc *= gamma
        obs = next_obs
        if any(dones):
            obs = env.reset()
            disc = 1.0
    return total_return


def chdb_optimize(env, agents: List[Agent], cfg: ChDBConfig, device="cpu"):
    base_actors = [copy.deepcopy(a.actor).to(device) for a in agents]
    base_score = evaluate_policies(env, base_actors, cfg.rollout_steps, device=device)

    best_actors = base_actors
    best_score = base_score

    for _ in range(cfg.iterations):
        for k in range(cfg.population):
            seed = np.random.rand()
            chaos = logistic_map_sequence(seed, cfg.chaotic_r, 1024)  
            cand_actors = []
            for a in base_actors:
                cand = perturb_params_with_chaos(a, chaos, scale=cfg.perturb_scale)
                cand_actors.append(cand)
            score = evaluate_policies(env, cand_actors, cfg.rollout_steps, device=device)
            if score > best_score:
                best_score = score
                best_actors = cand_actors

        base_actors = [copy.deepcopy(a).to(device) for a in best_actors]

    for ag, ba in zip(agents, best_actors):
        ag.actor.load_state_dict(ba.state_dict())
        ag.actor_target.load_state_dict(ba.state_dict())

@dataclass
class TrainConfig:
    episodes: int = 500
    steps_per_episode: int = 400
    batch_size: int = 256
    buffer_size: int = 100_000
    warmup_steps: int = 10_000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class MADRLTrainer:
    def __init__(self, env, agent_cfgs: List[AgentConfig], chdb_cfg: ChDBConfig, train_cfg: TrainConfig):
        self.env = env
        self.n_agents = len(agent_cfgs)
        self.device = train_cfg.device

        obs_dims = [cfg.obs_dim for cfg in agent_cfgs]
        act_dims = [cfg.act_dim for cfg in agent_cfgs]
        total_obs_dim = sum(obs_dims)
        total_act_dim = sum(act_dims)

        self.agents = [Agent(cfg, total_obs_dim, total_act_dim, device=self.device) for cfg in agent_cfgs]

        self.buffer = ReplayBuffer(train_cfg.buffer_size, n_agents=self.n_agents)

        self.chdb_cfg = chdb_cfg
        self.train_cfg = train_cfg

        self.global_step = 0

    def select_actions(self, obs_list, explore=True):
        actions = []
        for i, ag in enumerate(self.agents):
            a = ag.act(obs_list[i], explore=explore)
            actions.append(a)
        return actions

    def step_env(self, actions):
        return self.env.step(actions)

    def train(self):
        for ep in range(1, self.train_cfg.episodes + 1):
            obs = self.env.reset()
            for ag in self.agents:
                ag.reset_noise()

            ep_rewards = np.zeros(self.n_agents, dtype=np.float32)

            for t in range(self.train_cfg.steps_per_episode):
                self.global_step += 1
                actions = self.select_actions(obs, explore=True)
                next_obs, rewards, dones, info = self.step_env(actions)

                self.buffer.push(obs, actions, rewards, next_obs, dones)

                ep_rewards += np.array(rewards, dtype=np.float32)
                obs = next_obs

                if len(self.buffer) >= self.train_cfg.warmup_steps:
                    batch = self.prepare_batch(self.train_cfg.batch_size)
                    for i, ag in enumerate(self.agents):
                        _ = ag.update(batch, self.agents, i)

                if any(dones):
                    obs = self.env.reset()
                    for ag in self.agents:
                        ag.reset_noise()

            if ep % self.chdb_cfg.update_every_episodes == 0:
                chdb_optimize(self.env, self.agents, self.chdb_cfg, device=self.device)

            avg_r = float(np.mean(ep_rewards))
            print(f"[Episode {ep:04d}] avg_reward={avg_r:.3f} | buffer={len(self.buffer)} | step={self.global_step}")

        return [ag.actor for ag in self.agents]

    def prepare_batch(self, batch_size: int):
        batch = self.buffer.sample(batch_size)
        return batch

class DummyUAVEnv:

    def __init__(self, n_agents: int, obs_dim: int, act_dim: int, episode_len: int = 400, seed: int = 0):
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.episode_len = episode_len
        self.t = 0
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.t = 0
        return [self.rng.standard_normal(self.obs_dim).astype(np.float32) for _ in range(self.n_agents)]

    def step(self, actions: List[np.ndarray]):
        self.t += 1
        next_obs = [self.rng.standard_normal(self.obs_dim).astype(np.float32) for _ in range(self.n_agents)]
        channel = self.rng.random(self.n_agents)
        energy_term = -np.mean([np.linalg.norm(a) for a in actions])  

        rewards = (channel + energy_term).astype(np.float32)
        done = [self.t >= self.episode_len] * self.n_agents
        info = {}
        return next_obs, rewards, done, info

if __name__ == "__main__":
    N_AGENTS = 3
    OBS_DIM = 12   
    ACT_DIM = 2   
    env = DummyUAVEnv(N_AGENTS, OBS_DIM, ACT_DIM, episode_len=300)

    agent_cfgs = [
        AgentConfig(obs_dim=OBS_DIM, act_dim=ACT_DIM, actor_lr=1e-3, critic_lr=2e-3, gamma=0.99, tau=0.01, noise_sigma=0.2)
        for _ in range(N_AGENTS)
    ]

    chdb_cfg = ChDBConfig(
        population=10,
        iterations=3,
        chaotic_r=3.9,
        update_every_episodes=20,
        perturb_scale=0.05,
        rollout_steps=150,
        gamma=0.99
    )

    train_cfg = TrainConfig(
        episodes=20,           
        steps_per_episode=300,
        batch_size=256,
        buffer_size=200_000,
        warmup_steps=2_000,      
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    trainer = MADRLTrainer(env, agent_cfgs, chdb_cfg, train_cfg)
    trained_actors = trainer.train()

    print("Training finished.")