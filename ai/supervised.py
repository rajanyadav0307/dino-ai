# ai/supervised.py
import time, numpy as np
from .net import SimpleNet

class SupervisedTrainer:
    def __init__(self, input_size=7, hidden=(32,), output_size=3, lr=0.01, epochs=300, batch_size=64, augment_k=4):
        self.input_size = input_size; self.hidden = hidden; self.output_size = output_size
        self.lr = lr; self.epochs = epochs; self.batch_size = batch_size; self.augment_k = augment_k

    def _augment(self, s):
        noise = np.random.randn(*s.shape) * 0.03
        return np.clip(s + s*noise, -5.0, 5.0)

    def _prepare(self, dataset):
        X=[]; Y=[]
        for s,a in dataset:
            X.append(s.copy()); Y.append(a.copy())
            if a.sum() > 0.01:
                for _ in range(self.augment_k):
                    X.append(self._augment(s)); Y.append(a.copy())
            else:
                for _ in range(max(1, self.augment_k//3)):
                    X.append(self._augment(s)); Y.append(a.copy())
        X = np.vstack([x.reshape(1,-1) for x in X]).astype(np.float32)
        Y = np.vstack([y.reshape(1,-1) for y in Y]).astype(np.float32)
        return X,Y

    def train_with_callback(self, progress_cb, dataset, epochs=None, sleep=0.01):
        if epochs is None: epochs = self.epochs
        if len(dataset) == 0:
            progress_cb(percent=1.0, history=[], status="no-data", done=True); return
        X,Y = self._prepare(dataset)
        n = X.shape[0]
        # small MLP params
        sizes = [self.input_size] + list(self.hidden) + [self.output_size]
        weights = [np.random.randn(sizes[i+1], sizes[i]) * 0.1 for i in range(len(sizes)-1)]
        biases = [np.zeros((s,1)) for s in sizes[1:]]
        history=[]
        for ep in range(epochs):
            perm = np.random.permutation(n)
            Xp = X[perm]; Yp = Y[perm]
            epoch_loss = 0.0; chunks=0
            for i in range(0,n,self.batch_size):
                xb = Xp[i:i+self.batch_size].T; yb = Yp[i:i+self.batch_size].T
                m = yb.shape[1]
                # forward
                a = xb; activ=[a]; zs=[]
                for W,b in zip(weights[:-1], biases[:-1]):
                    z = W @ a + b; zs.append(z); a = np.maximum(0,z); activ.append(a)
                z = weights[-1] @ a + biases[-1]; zs.append(z); a = 1.0 / (1.0 + np.exp(-z)); activ.append(a)
                loss = np.mean((a - yb)**2); epoch_loss += loss; chunks += 1
                # backprop
                dA = (a - yb) * (2.0/m)
                delta = dA * (a*(1.0-a))
                dW = delta @ activ[-2].T; db = np.sum(delta, axis=1, keepdims=True)
                weights[-1] -= self.lr * dW; biases[-1] -= self.lr * db
                delta_prev = delta
                for l in range(len(weights)-2, -1, -1):
                    Wn = weights[l+1]; z_l = zs[l]
                    da = Wn.T @ delta_prev
                    dz = da * (z_l > 0).astype(float)
                    dWl = dz @ activ[l].T; dbl = np.sum(dz, axis=1, keepdims=True)
                    weights[l] -= self.lr * dWl; biases[l] -= self.lr * dbl
                    delta_prev = dz
            avg_loss = float(epoch_loss / max(1, chunks))
            history.append(avg_loss)
            percent = float((ep+1)/epochs)
            progress_cb(percent=percent, history=list(history), status="running", extra={"epoch": ep+1, "loss": avg_loss})
            time.sleep(sleep)
        # pack into SimpleNet and return via extra
        model = SimpleNet(input_size=self.input_size, hidden=self.hidden, output_size=self.output_size)
        for i in range(min(len(model.weights), len(weights))):
            model.weights[i] = weights[i].copy()
        for i in range(min(len(model.biases), len(biases))):
            model.biases[i] = biases[i].copy()
        progress_cb(percent=1.0, history=history, status="finished", done=True, extra={"model": model})

# simple GA class used by render.py start_evolution (kept small for demo)
class EvolutionSimple:
    def __init__(self, population=18, eval_time=5.0):
        self.population = population; self.eval_time = eval_time
        self.nets = [SimpleNet() for _ in range(population)]
        self.fitness = [0.0]*population

    def evaluate_one(self, net):
        from game.env import DinoEnv
        env = DinoEnv(); t=0.0
        while t < self.eval_time and env.alive:
            s = env._get_state(); out = net.forward(s); env.step(out, 1.0/60.0); t += 1.0/60.0
        return env.score

    def train_with_callback(self, progress_cb, generations=12, sleep=0.1):
        history=[]
        for g in range(generations):
            # evaluate
            fits = []
            for i, n in enumerate(self.nets):
                f = self.evaluate_one(n); fits.append(f)
            idxs = sorted(range(len(fits)), key=lambda i:-fits[i])
            best = fits[idxs[0]]; history.append(best)
            # reproduce (elitism)
            elites = [self.nets[i].clone() for i in idxs[:4]]
            new = elites.copy()
            while len(new) < self.population:
                a,b = np.random.choice(elites,2)
                child = a.clone()  # naive
                # mutate small
                g = child.get_genome(); mask = np.random.rand(g.size) < 0.08; g[mask] += np.random.randn(mask.sum())*0.4; child.set_genome(g)
                new.append(child)
            self.nets = new
            percent = float((g+1)/generations)
            progress_cb(percent=percent, history=list(history), status="running", extra={"gen": g+1, "best": float(best)})
            time.sleep(sleep)
        progress_cb(percent=1.0, history=history, status="finished", done=True, extra={"best": self.nets[0]})
