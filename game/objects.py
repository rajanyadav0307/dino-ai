# game/objects.py
import pygame, os

ASSETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'assets')

class Dino:
    def __init__(self, screen_h):
        # scale with screen height
        self.width = int(40 * screen_h / 300)
        self.height = int(40 * screen_h / 300)
        self.x = int(50 * screen_h / 300)
        self.y = int(200 * screen_h / 300)
        self.vel_y = 0
        self.gravity = int(1 * screen_h / 300)
        self.is_jumping = False
        self.current_obstacle = None
        img = pygame.image.load(os.path.join(ASSETS_DIR, "dino.png"))
        self.image = pygame.transform.scale(img,(self.width,self.height))

    def jump(self):
        if not self.is_jumping:
            self.vel_y = -int(15 * self.height / 40)  # scale jump
            self.is_jumping = True

    def update(self):
        self.y += self.vel_y
        self.vel_y += self.gravity
        if self.y >= int(200 * self.height / 40):
            self.y = int(200 * self.height / 40)
            self.is_jumping = False

    def draw(self, screen):
        screen.blit(self.image,(self.x,self.y))


class Obstacle:
    def __init__(self, x, screen_h):
        self.width = int(20 * screen_h / 300)
        self.height = int(40 * screen_h / 300)
        self.x = x
        self.y = int(200 * screen_h / 300)
        img = pygame.image.load(os.path.join(ASSETS_DIR, "cactus.png"))
        self.image = pygame.transform.scale(img,(self.width,self.height))

    def update(self, speed):
        self.x -= speed

    def draw(self, screen):
        screen.blit(self.image,(self.x,self.y))


class BasketballPickup:
    def __init__(self, x, y, screen_h):
        self.width = int(20 * screen_h / 300)
        self.height = int(20 * screen_h / 300)
        self.x = x
        self.y = y
        img = pygame.image.load(os.path.join(ASSETS_DIR,"basketball.png"))
        self.image = pygame.transform.scale(img,(self.width,self.height))

    def update(self, speed):
        self.x -= speed

    def draw(self, screen):
        screen.blit(self.image,(self.x,self.y))


class Hoop:
    def __init__(self, x, y, screen_h):
        self.width = int(30 * screen_h / 300)
        self.height = int(30 * screen_h / 300)
        self.x = x
        self.y = y
        img = pygame.image.load(os.path.join(ASSETS_DIR,"hoop.png"))
        self.image = pygame.transform.scale(img,(self.width,self.height))

    def update(self, speed):
        self.x -= speed

    def draw(self, screen):
        screen.blit(self.image,(self.x,self.y))
