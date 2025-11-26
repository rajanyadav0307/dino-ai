# ai/pg_trainer.py
import time
import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception:
    torch = None
    nn = None
    optim = None

from game.env import DinoEnv

if torch is not None:
    class PolicyNet(nn.Module):
        def __init__(self, input_size=7, hidden=(64,64), output_size=3):
            super().__init__()
            layers = []
            prev = input_size
            for h in hidden:
                layers.append(nn.Linear(prev, h)); layers.append(nn.ReLU()); prev = h
            layers.append(nn.Linear(prev, output_size))
            self.net = nn.Sequential(*layers)
        def forward(self, x):
            logits = self.net(x)
            probs = torch.softmax(logits, dim=-1)
            return probs

class PGTrainer:
    def __init__(self, env_ctor=DinoEnv, device='cpu', hidden=(64,64), gamma=0.99, lr=1e-3):
        if torch is None:
            raise RuntimeError("PyTorch not available. Install torch to use PGTrainer.")
        self.device = torch.device(device)
        self.env_ctor = env_ctor
        self.gamma = gamma
        self.lr = lr
        self.policy = PolicyNet(input_size=7, hidden=hidden, output_size=3).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)

    def compute_returns(self, rewards, gamma):
        R = 0.0; returns = []
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)
        returns = np.array(returns, dtype=np.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        return returns

    def train(self, episodes=400, max_steps=2000):
        # synchronous training (existing)
        scores = []; start=time.time()
        for ep in range(1, episodes+1):
            env = self.env_ctor(); log_probs=[]; rewards=[]; done=False
            prev_score = 0.0; steps=0
            while not done and steps < max_steps:
                state = env._get_state()
                s_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                probs = self.policy(s_t)
                m = torch.distributions.Categorical(probs)
                action_idx = m.sample()
                log_prob = m.log_prob(action_idx)
                action_vec = np.zeros(3, dtype=np.float32); action_vec[int(action_idx.item())] = 1.0
                _, score, done = env.step(action_vec, 1.0/60.0)
                rewards.append(score - prev_score); prev_score = score
                log_probs.append(log_prob)
                steps += 1
            returns = self.compute_returns(rewards, self.gamma)
            returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
            log_probs_t = torch.stack(log_probs)
            loss = - (log_probs_t * returns_t).sum()
            self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
            scores.append(prev_score)
            if ep % 10 == 0:
                print(f"PG ep {ep}/{episodes} avg recent {np.mean(scores[-10:]):.1f}")
        return scores

    def train_with_callback(self, progress_callback, episodes=200, max_steps=2000, sleep=0.01):
        """
        Background-friendly training: call progress_callback(percent=..., history=..., status=..., extra=...)
        At the end, pass the trained policy back via extra {'policy': self.policy}
        """
        if torch is None:
            progress_callback(percent=1.0, history=[], status="no-torch", done=True)
            return
        scores = []
        for ep in range(1, episodes+1):
            env = self.env_ctor(); log_probs=[]; rewards=[]; done=False
            prev_score = 0.0; steps=0
            while not done and steps < max_steps:
                state = env._get_state()
                s_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                probs = self.policy(s_t)
                m = torch.distributions.Categorical(probs)
                action_idx = m.sample()
                log_prob = m.log_prob(action_idx)
                action_vec = np.zeros(3, dtype=np.float32); action_vec[int(action_idx.item())] = 1.0
                _, score, done = env.step(action_vec, 1.0/60.0)
                rewards.append(score - prev_score); prev_score = score
                log_probs.append(log_prob)
                steps += 1
            scores.append(prev_score)
            # update policy
            returns = self.compute_returns(rewards, self.gamma)
            if len(returns) > 0:
                returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
                log_probs_t = torch.stack(log_probs)
                loss = - (log_probs_t * returns_t).sum()
                self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()

            percent = float(ep / episodes)
            progress_callback(percent=percent, history=list(scores), status="running", extra={"episode": ep, "score": float(prev_score)})
            time.sleep(sleep)
        progress_callback(percent=1.0, history=list(scores), status="finished", done=True, extra={"policy": self.policy})
