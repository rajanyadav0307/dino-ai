class SimpleNet:
    """
    Very simple predictor: learns distance threshold for jump
    """
    def __init__(self):
        self.threshold = None
        self.dataset = []

    def train(self, data):
        """
        Train by memorizing the distance where action=1 occurs
        """
        self.dataset = data
        jumps = [d['closest_obstacle'] for d in data if d['action'] == 1]
        if jumps:
            self.threshold = min(jumps)
        else:
            # No jumps observed → never jump
            self.threshold = None

    def predict(self, obs):
        """
        Predict action (jump or no jump)
        """
        if self.threshold is None:
            return 0  # Never jump
        closest = obs['closest_obstacle']
        return 1 if closest <= self.threshold else 0
