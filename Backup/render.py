# dino_ai_standard.py
import pygame, sys, random, threading, time
import numpy as np

# ---------------- Constants ----------------
SCREEN_W, SCREEN_H = 600, 300
HUD_H = 100
FPS = 60

# ---------------- Game Objects ----------------
class Dino:
    def __init__(self):
        self.width, self.height = 40, 40
        self.x = 50
        self.y = SCREEN_H - 60 - self.height
        self.vel_y = 0
        self.jump_power = -12
        self.gravity = 0.6
        self.on_ground = True
        self.rect_cache = None

    def jump(self):
        if self.on_ground:
            self.vel_y = self.jump_power
            self.on_ground = False

    def update(self):
        self.vel_y += self.gravity
        self.y += self.vel_y
        if self.y >= SCREEN_H - 60 - self.height:
            self.y = SCREEN_H - 60 - self.height
            self.vel_y = 0
            self.on_ground = True
        self.rect_cache = pygame.Rect(int(self.x), int(self.y), self.width, self.height)
        return self.rect_cache

    def rect(self):
        return self.rect_cache

class Obstacle:
    def __init__(self):
        self.width, self.height = 20, random.randint(20,50)
        self.x = SCREEN_W
        self.y = SCREEN_H - 60 - self.height
        self.speed = 6
        self.rect_cache = None

    def update(self):
        self.x -= self.speed
        self.rect_cache = pygame.Rect(int(self.x), int(self.y), self.width, self.height)
        return self.rect_cache

    def rect(self):
        return self.rect_cache

# ---------------- Simple Neural Network ----------------
class SimpleNet:
    def predict(self, obs):
        # jump if closest obstacle < 100
        closest = obs.get('closest_obstacle', 1000)
        return 1 if closest < 100 else 0

# ---------------- Trainers ----------------
class SupervisedTrainer(threading.Thread):
    def __init__(self, dataset, progress_callback=None):
        super().__init__()
        self.dataset = dataset
        self.progress_callback = progress_callback
        self.model = SimpleNet()
        self.daemon = True

    def run(self):
        for epoch in range(50):
            time.sleep(0.05)  # simulate training
            if self.progress_callback:
                self.progress_callback({'percent': epoch/50})
        if self.progress_callback:
            self.progress_callback({'percent': 1.0})
        print("Supervised training done.")

class RLTrainer(threading.Thread):
    def __init__(self, env, progress_callback=None):
        super().__init__()
        self.env = env
        self.progress_callback = progress_callback
        self.model = SimpleNet()
        self.daemon = True

    def run(self):
        for epoch in range(50):
            self.env.step(random.choice([0,1]))
            time.sleep(0.05)
            if self.progress_callback:
                self.progress_callback({'percent': epoch/50})
        if self.progress_callback:
            self.progress_callback({'percent': 1.0})
        print("RL training done.")

# ---------------- Game Environment ----------------
class DinoEnv:
    def __init__(self):
        self.dino = Dino()
        self.obstacles = []
        self.spawn_timer = 0
        self.score = 0
        self.speed = 6

    def step(self, action):
        # action: 0 nothing, 1 jump
        if action==1:
            self.dino.jump()
        self.dino.update()
        self.spawn_timer +=1
        if self.spawn_timer>60:
            self.spawn_timer=0
            self.obstacles.append(Obstacle())
        for ob in self.obstacles:
            ob.update()
        self.obstacles = [o for o in self.obstacles if o.x+o.width>0]
        # collision
        for ob in self.obstacles:
            if ob.rect().colliderect(self.dino.rect()):
                self.score = 0
        self.score += 1
        # observation
        closest = 1000
        for ob in self.obstacles:
            if ob.x > self.dino.x:
                closest = min(closest, ob.x - self.dino.x)
        return {'closest_obstacle': closest}

# ---------------- Game UI ----------------
class GameUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("Dino AI Game")
        self.clock = pygame.time.Clock()
        self.running = True
        self.env = DinoEnv()
        self.mode = 'manual'
        self.dataset = []
        self.trainer_thread = None
        self.trained_model = None
        self.train_progress = None
        self.font = pygame.font.SysFont('Arial', 20)
        self.smallfont = pygame.font.SysFont('Arial', 16)
        self.history = []
        self.status = "idle"

    # --------- draw game ----------
    def draw_game(self):
        self.screen.fill((235,235,235))
        pygame.draw.line(self.screen, (180,180,180), (0, SCREEN_H-60), (SCREEN_W, SCREEN_H-60), 4)
        for ob in self.env.obstacles:
            pygame.draw.rect(self.screen, (34,139,34), ob.rect())
        pygame.draw.rect(self.screen, (20,20,20), self.env.dino.rect())

    # --------- draw HUD ----------
    def draw_hud(self):
        overlay = pygame.Surface((SCREEN_W, HUD_H), pygame.SRCALPHA)
        overlay.fill((255,255,255,180))
        self.screen.blit(overlay, (0,0))
        score = int(self.env.score)
        self.screen.blit(self.font.render(f"Mode: {self.mode}  Score: {score}", True, (20,20,20)), (10,8))
        hint = "SPACE=jump  T=train supervised  L=train RL  Q/ESC=quit"
        self.screen.blit(self.smallfont.render(hint, True, (50,50,50)), (10,36))

        if self.train_progress:
            percent = int(self.train_progress.get('percent',0)*100)
            self.screen.blit(self.smallfont.render(f"Training: {percent}%", True, (20,20,20)), (SCREEN_W-160,8))
            pygame.draw.rect(self.screen, (210,210,210), (SCREEN_W-160,36,150,12))
            pygame.draw.rect(self.screen, (60,180,60), (SCREEN_W-160,36,int(150*self.train_progress.get('percent',0)),12))

        # Learning curve
        hist = self.history[-120:]
        if hist:
            px, py, pw, ph = 10, 60, SCREEN_W-20, HUD_H-50
            pygame.draw.rect(self.screen, (250,250,250), (px, py, pw, ph))
            maxv = max(hist)
            minv = min(hist)
            span = maxv-minv if maxv!=minv else 1
            N = len(hist)
            step = max(1, pw/(max(1,N-1)))
            pts=[]
            for i,v in enumerate(hist):
                xi = int(px + i*step)
                yi = int(py+ph - ((v-minv)/span)*ph)
                pts.append((xi,yi))
            if len(pts)>=2:
                pygame.draw.lines(self.screen,(30,144,255),False,pts,2)
            self.screen.blit(self.smallfont.render("Learning curve (recent)", True,(60,60,60)),(px,py-16))

    # --------- Training helpers ----------
    def start_supervised_training(self):
        self.status="training"
        self.trainer_thread = SupervisedTrainer(self.dataset, self.update_progress)
        self.trainer_thread.start()

    def start_rl_training(self):
        self.status="training"
        self.trainer_thread = RLTrainer(self.env, self.update_progress)
        self.trainer_thread.start()

    def update_progress(self, progress):
        self.train_progress = progress
        if progress.get('percent',0)>=1.0:
            self.status="done"

    # --------- main loop ----------
    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type==pygame.QUIT:
                    self.running=False
                if event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE or event.key==pygame.K_q:
                        self.running=False
                    elif event.key==pygame.K_SPACE:
                        self.env.dino.jump()
                    elif event.key==pygame.K_t:
                        self.mode='supervised'
                        self.start_supervised_training()
                    elif event.key==pygame.K_l:
                        self.mode='rl'
                        self.start_rl_training()

            # Auto-play using trained model
            action=0
            if self.trainer_thread and self.trainer_thread.model:
                obs={'closest_obstacle': self.env.obstacles[0].x-self.env.dino.x if self.env.obstacles else 1000}
                action = self.trainer_thread.model.predict(obs)
            if action==1:
                self.env.dino.jump()

            self.env.step(0)
            self.history.append(self.env.score)

            self.draw_game()
            self.draw_hud()
            pygame.display.flip()
            self.clock.tick(FPS)

# ---------------- Main ----------------
if __name__=="__main__":
    ui = GameUI()
    ui.run()
    pygame.quit()
    sys.exit()
