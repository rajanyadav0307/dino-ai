# ai/net.py
import numpy as np

class SimpleNet:
    def __init__(self, input_size=7, hidden=(32,), output_size=3):
        self.sizes = [input_size] + list(hidden) + [output_size]
        self.weights = [np.random.randn(self.sizes[i+1], self.sizes[i]) * 0.1 for i in range(len(self.sizes)-1)]
        self.biases = [np.zeros((s,1)) for s in self.sizes[1:]]

    def forward(self, x):
        a = x.reshape(-1,1)
        for W,b in zip(self.weights[:-1], self.biases[:-1]):
            a = np.maximum(0, W @ a + b)
        a = 1/(1+np.exp(-(self.weights[-1] @ a + self.biases[-1])))
        return a.flatten()

    def get_genome(self):
        parts = [w.flatten() for w in self.weights] + [b.flatten() for b in self.biases]
        return np.concatenate(parts)

    def set_genome(self, genome):
        idx = 0
        for i in range(len(self.weights)):
            w_shape = self.weights[i].shape
            w_size = w_shape[0]*w_shape[1]
            self.weights[i] = genome[idx:idx+w_size].reshape(w_shape); idx += w_size
        for i in range(len(self.biases)):
            b_shape = self.biases[i].shape
            b_size = b_shape[0]*b_shape[1]
            self.biases[i] = genome[idx:idx+b_size].reshape(b_shape); idx += b_size

    def clone(self):
        child = SimpleNet(self.sizes[0], tuple(self.sizes[1:-1]), self.sizes[-1])
        child.weights = [w.copy() for w in self.weights]; child.biases = [b.copy() for b in self.biases]
        return child
