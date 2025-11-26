import threading, time
from ai.simple_net import SimpleNet

class RLTrainer(threading.Thread):
    def __init__(self, env, policy, progress_callback=None):
        super().__init__()
        self.env = env
        self.policy = policy
        self.progress_callback = progress_callback
        self.model = SimpleNet()
        self.daemon = True

    def run(self):
        dataset=[]
        for epoch in range(200):
            obs=self.env.step(0)
            closest = obs['closest_obstacle']

            # RL action based on student reward selection
            if self.policy=='jump':
                action = 1 if closest < 50 else 0
            elif self.policy=='no_jump':
                action = 0
            else:
                action=0

            self.env.step(action)
            dataset.append({'closest_obstacle': closest, 'action': action})

            if self.progress_callback:
                self.progress_callback({'percent': epoch/200})
            time.sleep(0.01)

        self.model.train(dataset)
        if self.progress_callback:
            self.progress_callback({'percent': 1.0})
