# game/trainers.py
import threading, time, random
from ai.simple_net import SimpleNet

class RLTrainer(threading.Thread):
    """
    RL trainer: reward only if Dino jumps to collect basketball safely (no cactus collision).
    This trainer uses env.get_state() to observe, then env.step(action) to apply action,
    collects weighted samples and trains SimpleNet.
    """
    def __init__(self, env, progress_callback=None, duration=60):
        super().__init__()
        self.env = env
        self.progress_callback = progress_callback
        self.model = SimpleNet()
        self.daemon = True
        self.duration = duration
        self.training_done = False
        self.epsilon = 0.2  # exploration

    def compute_reward(self, state, action, result):
        """
        Reward:
          - +2 for collecting basketball without collision
          - -5 for collision
          - +0.01 survival
        """
        reward = 0.01
        if result.get('collected', False) and not result.get('collision', False):
            reward += 2.0
        if result.get('collision', False):
            reward -= 5.0
        return reward

    def run(self):
        samples = []
        start_time = time.time()

        while time.time() - start_time < self.duration:
            # observe current state (do NOT advance)
            state = self.env.get_state()
            closest_obs = float(state['closest_obstacle'])
            closest_ball = float(state['closest_ball'])
            dino_vel = float(state['dino_vel'])
            dino_y = float(state['dino_y'])
            in_air = bool(state['dino_in_air'])

            # epsilon-greedy decision (but be conservative: don't jump mid-air)
            if random.random() < self.epsilon:
                action = random.choice([0,1])
            else:
                # prefer jumping for ball only if ball close and not in air and no immediate obstacle
                if (closest_ball < 80) and (closest_obs > 50) and (not in_air):
                    action = 1
                else:
                    action = 0

            # apply action and get result (advances env)
            result = self.env.step(action)

            reward = self.compute_reward(state, action, result)
            weight = max(0.0, reward + 1.0)

            samples.append({
                'closest_obstacle': closest_obs,
                'closest_ball': closest_ball,
                'dino_vel': dino_vel,
                'action': int(action),
                'weight': float(weight)
            })

            if self.progress_callback:
                percent = min(1.0, (time.time() - start_time) / self.duration)
                self.progress_callback({'percent': percent})

        # train model from collected weighted samples
        self.model.weighted_train(samples, epochs=80)
        self.training_done = True
        if self.progress_callback:
            self.progress_callback({'percent': 1.0})
