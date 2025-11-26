# ai/simple_net.py
import numpy as np

class SimpleNet:
    """
    Tiny MLP for supervised learning (Step 1).
    Inputs: [closest_obstacle, closest_ball]
    Output: single sigmoid -> jump probability.
    Predict returns 1 (jump) if prob > 0.5 else 0.
    """

    def __init__(self, lr=0.01):
        # small network: 2 -> 8 -> 1
        self.lr = lr
        self.w1 = np.random.randn(2, 8) * 0.01
        self.b1 = np.zeros(8)
        self.w2 = np.random.randn(8, 1) * 0.01
        self.b2 = np.zeros(1)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def _sigmoid_deriv(self, s):
        return s * (1 - s)

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_deriv(self, x):
        return (x > 0).astype(float)

    def predict(self, obs):
        """
        obs: {'closest_obstacle': float, 'closest_ball': float}
        returns 1 or 0
        """
        x = np.array([obs['closest_obstacle'], obs['closest_ball']], dtype=float)
        h = self._relu(np.dot(x, self.w1) + self.b1)
        out = self._sigmoid(np.dot(h, self.w2) + self.b2)[0]
        return 1 if out > 0.5 else 0

    def predict_proba(self, obs):
        """Return raw probability (0..1)"""
        x = np.array([obs['closest_obstacle'], obs['closest_ball']], dtype=float)
        h = self._relu(np.dot(x, self.w1) + self.b1)
        out = self._sigmoid(np.dot(h, self.w2) + self.b2)[0]
        return float(out)

    def train(self, dataset, epochs=60):
        """
        dataset: list of dicts with keys:
            'closest_obstacle', 'closest_ball', 'action' (0 or 1)
        A simple SGD over dataset for given epochs using MSE on sigmoid output.
        """
        if not dataset:
            return

        X = np.array([[d['closest_obstacle'], d['closest_ball']] for d in dataset], dtype=float)
        Y = np.array([[d['action']] for d in dataset], dtype=float)

        # Normalize distances (simple scaling) to help training stability
        # We scale by a constant; distances in game are ~0..600 so divide by 600
        X = X / 600.0

        for epoch in range(epochs):
            # simple SGD: iterate over samples
            for x, y in zip(X, Y):
                # forward
                z1 = np.dot(x, self.w1) + self.b1
                h = self._relu(z1)                    # shape (8,)
                z2 = np.dot(h, self.w2) + self.b2     # shape (1,)
                out = self._sigmoid(z2)[0]            # scalar

                # loss = 0.5*(out - y)^2  -> derivative = (out - y)
                error = (out - y[0])

                # backprop
                d_out = error * self._sigmoid_deriv(out)   # scalar
                grad_w2 = np.outer(h, d_out)               # (8,1)
                grad_b2 = d_out                             # scalar

                d_h = (self.w2.flatten() * d_out) * self._relu_deriv(z1)  # (8,)
                grad_w1 = np.outer(x, d_h)                 # (2,8)
                grad_b1 = d_h                              # (8,)

                # update
                self.w2 -= self.lr * grad_w2
                self.b2 -= self.lr * grad_b2
                self.w1 -= self.lr * grad_w1
                self.b1 -= self.lr * grad_b1

            # optional lightweight progress print for long training (commented)
            # if (epoch+1) % 10 == 0:
            #     print(f"SimpleNet epoch {epoch+1}/{epochs}")

        # end train
