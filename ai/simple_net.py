# ai/simple_net.py
import torch
import torch.nn as nn
import torch.optim as optim

class SimpleNet(nn.Module):
    """
    Simple feedforward network that supports threshold-mode for supervised learning.
    Input: [closest_obstacle, closest_ball, dino_vel]
    """
    def __init__(self, input_size=3, hidden_sizes=[32,32], output_size=1, lr=0.001):
        super(SimpleNet, self).__init__()
        layers = []
        last_size = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(last_size,h))
            layers.append(nn.ReLU())
            last_size = h
        layers.append(nn.Linear(last_size,output_size))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # threshold-mode for supervised learning
        self.train_threshold = False
        self.threshold = None

    def forward(self, x):
        return self.net(x)

    def predict(self, obs):
        if getattr(self, 'train_threshold', False):
            if self.threshold is None:
                return 0
            closest = obs.get('closest_obstacle', 1000.0)
            return 1 if closest <= self.threshold else 0
        x = torch.tensor([[obs.get('closest_obstacle',1000.0),
                           obs.get('closest_ball',1000.0),
                           obs.get('dino_vel',0.0)]], dtype=torch.float32, device=self.device)
        self.eval()
        with torch.no_grad():
            out = self.forward(x).item()
        return 1 if out >= 0.5 else 0
