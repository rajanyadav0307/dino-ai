# ui/game_ui.py
import pygame, time
from game.environment import DinoEnv
from game.trainers import RLTrainer
from ai.simple_net import SimpleNet

SCREEN_W, SCREEN_H = 600, 300
HUD_H = 50
TRAIN_DURATION = 60  # seconds supervised training

class GameUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("Dino AI Basketball")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial',20)
        self.smallfont = pygame.font.SysFont('Arial',16)

        self.env = DinoEnv()
        self.mode = None
        self.rl_policy = None

        self.student_training = False
        self.training_start_time = None
        self.dataset = []  # unified dataset for supervised: entries have closest_obstacle, closest_ball, action
        self.trained_model = None
        self.auto_play = False
        self.status_message = "Press S for Supervised, R for RL"
        self.dino_just_jumped = False

        self.trainer_thread = None

    # -----------------------------
    # Drawing helpers
    # -----------------------------
    def draw_mode_selection(self):
        self.screen.fill((255,255,255))
        text = self.font.render("Choose mode: S=Supervised, R=RL", True, (0,0,0))
        self.screen.blit(text, (50, SCREEN_H//2 - 20))
        if self.mode == 'rl' and self.rl_policy is None:
            msg = self.font.render("Choose RL Policy: J=Jump, N=No Jump", True, (0,0,150))
            self.screen.blit(msg, (50, SCREEN_H//2 + 20))
        pygame.display.flip()

    def draw_game(self):
        self.screen.fill((255,255,255))
        pygame.draw.line(self.screen, (180,180,180), (0, SCREEN_H-60), (SCREEN_W, SCREEN_H-60), 4)
        for ob in self.env.obstacles: ob.draw(self.screen)
        for ball in self.env.balls: ball.draw(self.screen)
        for hoop in self.env.hoops: hoop.draw(self.screen)
        self.env.dino.draw(self.screen)

    def draw_hud(self):
        overlay = pygame.Surface((SCREEN_W, HUD_H), pygame.SRCALPHA)
        overlay.fill((255,255,255,200))
        self.screen.blit(overlay, (0,0))
        score = int(self.env.score)
        basket = int(self.env.basket_score)
        self.screen.blit(self.font.render(f"Score: {score}  Basketballs: {basket}", True, (0,0,0)), (10,8))
        if self.student_training:
            elapsed = int(time.time() - self.training_start_time)
            percent = int((elapsed / TRAIN_DURATION) * 100)
            if percent > 100: percent = 100
            self.screen.blit(self.smallfont.render(f"Training: {percent}%", True, (200,0,0)), (SCREEN_W - 140, 15))
        elif self.trained_model:
            self.screen.blit(self.smallfont.render("Auto-play ready. Press A to start.", True, (0,100,0)), (SCREEN_W - 300, 15))
        elif self.status_message:
            self.screen.blit(self.smallfont.render(self.status_message, True, (0,0,150)), (SCREEN_W - 420, 15))

    # -----------------------------
    # Supervised training
    # -----------------------------
    def start_supervised_training(self):
        self.dataset = []
        self.student_training = True
        self.training_start_time = time.time()
        self.trained_model = None
        self.mode = 'supervised'
        self.status_message = "Supervised Training: Play for 1 minute"
        # reset environment to a fresh start optionally
        # self.env = DinoEnv()

    def end_supervised_training(self):
        self.student_training = False
        self.trained_model = SimpleNet()
        # Train with normalized dataset inside SimpleNet
        self.trained_model.train(self.dataset, epochs=80)
        self.status_message = "Dino has learned! Press A to see auto-play"
        print("Supervised training done. Dataset size:", len(self.dataset))

    # -----------------------------
    # RL training (unchanged here for Step 1)
    # -----------------------------
    def start_rl_training(self):
        self.trainer_thread = RLTrainer(self.env, self.rl_policy, progress_callback=self.update_progress)
        self.trainer_thread.start()
        self.status_message = f"RL Training with policy: {self.rl_policy}"

    def update_progress(self, info):
        percent = int(info.get('percent', 0) * 100)
        if percent > 100: percent = 100
        self.status_message = f"RL Training: {percent}%"
        if percent >= 100:
            self.trained_model = self.trainer_thread.model
            self.status_message = "Dino has learned! Press A to auto-play"

    # -----------------------------
    # Main loop
    # -----------------------------
    def run(self):
        while True:
            # handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key in [pygame.K_ESCAPE, pygame.K_q]:
                        return
                    # Mode selection
                    if self.mode is None:
                        if event.key == pygame.K_s:
                            self.start_supervised_training()
                        elif event.key == pygame.K_r:
                            self.mode = 'rl'
                    elif self.mode == 'rl' and self.rl_policy is None:
                        if event.key == pygame.K_j:
                            self.rl_policy = 'jump'; self.start_rl_training()
                        elif event.key == pygame.K_n:
                            self.rl_policy = 'no_jump'; self.start_rl_training()

                    # Student controls (during supervised training)
                    if event.key == pygame.K_SPACE:
                        # student jump (for both cactus and ball action)
                        self.env.dino.jump()
                        self.dino_just_jumped = True

                    # Auto-play start (only after training)
                    if event.key == pygame.K_a:
                        # If supervised: trained_model must be available
                        # If RL: ensure RL trainer has finished
                        if self.trained_model and (self.mode == 'supervised' or
                           (self.mode == 'rl' and self.trainer_thread and getattr(self.trainer_thread, 'training_done', False))):
                            self.auto_play = True

            # -----------------------------
            # During supervised training: log both distances + whether student jumped
            # -----------------------------
            if self.student_training:
                # Step the environment forward without forcing a student action (we executed jump on keydown already)
                obs = self.env.step(0)

                # closest cactus distance
                closest_cactus = obs['closest_obstacle']
                # closest ball distance: compute from balls list (if any)
                if self.env.balls:
                    closest_ball = min([b.x - self.env.dino.x for b in self.env.balls])
                else:
                    closest_ball = 1000

                action = 1 if self.dino_just_jumped else 0

                # Append sample to dataset (raw distances)
                self.dataset.append({
                    'closest_obstacle': float(closest_cactus),
                    'closest_ball': float(closest_ball),
                    'action': int(action)
                })

                # reset jump flag (we record one label per frame / per obstacle frame)
                self.dino_just_jumped = False

                # check for training end
                elapsed = time.time() - self.training_start_time
                if elapsed >= TRAIN_DURATION:
                    self.end_supervised_training()

                # draw while training
                self.draw_game()
                self.draw_hud()
                pygame.display.flip()
                self.clock.tick(30)
                continue  # skip the rest of the loop so we don't step env twice this frame

            # -----------------------------
            # Normal operation (non-training): environment steps & optionally autoplayer
            # -----------------------------
            obs = self.env.step(0)

            # Auto-play: use trained_model (supervised) if available
            if self.auto_play and self.trained_model:
                # compute closest ball
                if self.env.balls:
                    closest_ball = min([b.x - self.env.dino.x for b in self.env.balls])
                else:
                    closest_ball = 1000
                closest = obs['closest_obstacle']
                input_obs = {'closest_obstacle': float(closest), 'closest_ball': float(closest_ball)}
                action = self.trained_model.predict(input_obs)
                if action:
                    self.env.dino.jump()

            # Draw
            if self.mode is None or (self.mode == 'rl' and self.rl_policy is None):
                self.draw_mode_selection()
            else:
                self.draw_game()
                self.draw_hud()
                pygame.display.flip()
                self.clock.tick(60)
