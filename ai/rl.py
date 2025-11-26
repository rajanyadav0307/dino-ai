# ai/rl.py
import time, numpy as np
try:
    import torch, torch.nn as nn, torch.optim as optim
except Exception:
    torch = None

from game.env import DinoEnv

if torch is not None:
    class PolicyNet(nn.Module):
        def __init__(self, input_size=7, hidden=(32,32), output_size=3):
            super().__init__()
            layers=[]
            prev=input_size
            for h in hidden:
                layers.append(nn.Linear(prev,h)); layers.append(nn.ReLU()); prev=h
            layers.append(nn.Linear(prev, output_size))
            self.net = nn.Sequential(*layers)
        def forward(self,x):
            logits = self.net(x); probs = torch.softmax(logits, dim=-1); return probs

class PGTrainer:
    def __init__(self, env_ctor=DinoEnv, device='cpu', hidden=(32,32), gamma=0.99, lr=1e-3):
        if torch is None:
            raise RuntimeError("PyTorch required for PGTrainer")
        self.device = torch.device(device)
        self.env_ctor = env_ctor
        self.gamma = gamma
        self.lr = lr
        self.policy = PolicyNet(input_size=7, hidden=hidden, output_size=3).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)

    def compute_returns(self, rewards, gamma):
        R = 0.0; returns=[]
        for r in reversed(rewards):
            R = r + gamma*R; returns.insert(0,R)
        returns = np.array(returns, dtype=np.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        return returns

    def train_with_callback(self, progress_cb, episodes=200, max_steps=1200, fast_factor=1, sleep=0.01):
        """
        fast_factor > 1 simulates multiple env steps per policy step to accelerate training.
        """
        history=[]
        for ep in range(1, episodes+1):
            env = self.env_ctor()
            log_probs=[]; rewards=[]; done=False; steps=0; prev_score=0.0
            while not done and steps < max_steps:
                # step multiple times to speed episodes
                for _ in range(fast_factor):
                    state = env._get_state()
                s_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                probs = self.policy(s_t)
                m = torch.distributions.Categorical(probs)
                action_idx = m.sample(); log_prob = m.log_prob(action_idx)
                action_vec = np.zeros(3, dtype=np.float32); action_vec[int(action_idx.item())]=1.0
                _, score, done = env.step(action_vec, 1.0/60.0)
                rewards.append(score - prev_score); prev_score = score
                log_probs.append(log_prob)
                steps += 1
            history.append(prev_score)
            # update policy
            if len(rewards) > 0:
                returns = self.compute_returns(rewards, self.gamma)
                returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
                log_probs_t = torch.stack(log_probs)
                loss = - (log_probs_t * returns_t).sum()
                self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
            percent = float(ep / episodes)
            progress_cb(percent=percent, history=list(history), status="running", extra={"episode": ep, "score": float(prev_score)})
            time.sleep(sleep)
        progress_cb(percent=1.0, history=history, status="finished", done=True, extra={"policy": self.policy})
