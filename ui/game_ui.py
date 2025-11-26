# ui/game_ui.py
import pygame, time
from game.environment import DinoEnv
from ai.simple_net import SimpleNet

class GameUI:
    def __init__(self, screen_w=1080, screen_h=720):
        pygame.init()
        self.SCREEN_W = screen_w
        self.SCREEN_H = screen_h
        self.screen = pygame.display.set_mode((self.SCREEN_W, self.SCREEN_H))
        pygame.display.set_caption("Dino AI Basketball")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 24)
        self.smallfont = pygame.font.SysFont('Arial', 18)

        self.env = DinoEnv(self.SCREEN_W, self.SCREEN_H)
        self.mode = None

        self.student_training = False
        self.training_start_time = None
        self.dataset_cactus = []
        self.trained_model = None
        self.auto_play = False
        self.status_message = "Press S for Supervised"
        self.dino_just_jumped = False

    # -----------------------------
    # Drawing
    # -----------------------------
    def draw_mode_selection(self):
        self.screen.fill((255, 255, 255))
        text = self.font.render("Choose mode: S=Supervised", True, (0, 0, 0))
        self.screen.blit(text, (self.SCREEN_W//3, self.SCREEN_H//2 - 20))
        pygame.display.flip()

    def draw_game(self):
        self.screen.fill((255, 255, 255))

        # Draw ground line
        pygame.draw.line(self.screen, (180, 180, 180),
                         (0, self.env.ground_y),
                         (self.SCREEN_W, self.env.ground_y),
                         max(4, int(self.SCREEN_H/180)))

        # Draw obstacles
        for ob in self.env.obstacles: ob.draw(self.screen)
        # Draw balls and hoops
        for ball in self.env.balls: ball.draw(self.screen)
        for hoop in self.env.hoops: hoop.draw(self.screen)
        # Draw Dino
        self.env.dino.draw(self.screen)

    def draw_hud(self):
        overlay = pygame.Surface((self.SCREEN_W, 50), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 180))
        self.screen.blit(overlay, (0, 0))
        score = int(self.env.score)
        basket = int(self.env.basket_score)
        self.screen.blit(self.font.render(f"Score: {score}  Basketball: {basket}", True, (0, 0, 0)), (10, 10))
        if self.student_training:
            elapsed = int(time.time() - self.training_start_time)
            percent = int((elapsed / 60) * 100)
            self.screen.blit(self.smallfont.render(f"Training: {percent}%", True, (200, 0, 0)),
                             (self.SCREEN_W - 200, 15))
        elif self.trained_model:
            self.screen.blit(self.smallfont.render("Auto-play ready. Press A to start.", True, (0, 100, 0)),
                             (self.SCREEN_W - 350, 15))
        elif self.status_message:
            self.screen.blit(self.smallfont.render(self.status_message, True, (0, 0, 150)),
                             (self.SCREEN_W - 400, 15))

    # -----------------------------
    # Supervised training
    # -----------------------------
    def start_supervised_training(self):
        self.dataset_cactus = []
        self.student_training = True
        self.training_start_time = time.time()
        self.trained_model = None
        self.mode = 'supervised'
        self.status_message = "Supervised Training: Play for 1 minute"

    def end_supervised_training(self):
        self.student_training = False
        self.trained_model = SimpleNet()
        self.trained_model.train_threshold = True
        self.trained_model.threshold = None
        jumps = [d['closest_obstacle'] for d in self.dataset_cactus if d.get('action') == 1]
        if jumps:
            self.trained_model.threshold = min(jumps)
        self.status_message = "Supervised training done! Press A to auto-play."
        print("Supervised training done.")

    # -----------------------------
    # Main loop
    # -----------------------------
    def run(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: return
                if event.type == pygame.KEYDOWN:
                    if event.key in [pygame.K_ESCAPE, pygame.K_q]: return
                    if self.mode is None:
                        if event.key == pygame.K_s: self.start_supervised_training()
                    if event.key == pygame.K_SPACE:
                        self.env.dino.jump()
                        self.dino_just_jumped = True
                    if event.key == pygame.K_a and self.trained_model:
                        self.auto_play = True

            # Supervised training logic
            if self.student_training and self.env.obstacles:
                closest_cactus = self.env.obstacles[0].x - self.env.dino.x
                obstacle = self.env.obstacles[0]
                if obstacle != getattr(self.env.dino, 'current_obstacle', None):
                    action = 1 if self.dino_just_jumped else 0
                    self.dataset_cactus.append({'closest_obstacle': closest_cactus, 'action': action})
                    self.env.dino.current_obstacle = obstacle
                    self.dino_just_jumped = False
                if time.time() - self.training_start_time >= 60:
                    self.end_supervised_training()

            # Auto-play logic (threshold-based)
            if self.auto_play and self.trained_model and self.trained_model.train_threshold:
                closest = self.env.obstacles[0].x - self.env.dino.x if self.env.obstacles else 1000
                if self.trained_model.threshold is not None and closest <= self.trained_model.threshold:
                    self.env.dino.jump()

            # Update & Draw
            if self.mode is None:
                self.draw_mode_selection()
            else:
                self.env.step(0)
                self.draw_game()
                self.draw_hud()
                pygame.display.flip()
                self.clock.tick(60)
