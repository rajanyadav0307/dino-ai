import pygame, os

ASSETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'assets')

class Dino:
    def __init__(self):
        self.x = 50
        self.y = 200
        self.width = 40
        self.height = 40
        self.vel_y = 0
        self.gravity = 1
        self.is_jumping = False
        self.current_obstacle = None
        img = pygame.image.load(os.path.join(ASSETS_DIR, "dino.png"))
        self.image = pygame.transform.scale(img, (self.width, self.height))

    def jump(self):
        if not self.is_jumping:
            self.vel_y = -15
            self.is_jumping = True

    def update(self):
        self.y += self.vel_y
        self.vel_y += self.gravity
        if self.y >= 200:
            self.y = 200
            self.is_jumping = False

    def draw(self, screen):
        screen.blit(self.image, (self.x, self.y))

class Obstacle:
    def __init__(self, x):
        self.width = 20
        self.height = 40
        self.x = x
        self.y = 200
        img = pygame.image.load(os.path.join(ASSETS_DIR, "cactus.png"))
        self.image = pygame.transform.scale(img, (self.width, self.height))

    def update(self, speed):
        self.x -= speed

    def draw(self, screen):
        screen.blit(self.image, (self.x, self.y))

class BasketballPickup:
    def __init__(self, x, y):
        self.width = 20
        self.height = 20
        self.x = x
        self.y = y
        img = pygame.image.load(os.path.join(ASSETS_DIR, "basketball.png"))
        self.image = pygame.transform.scale(img, (self.width, self.height))

    def update(self, speed):
        self.x -= speed

    def draw(self, screen):
        screen.blit(self.image, (self.x, self.y))

class Hoop:
    def __init__(self, x, y):
        self.width = 30
        self.height = 30
        self.x = x
        self.y = y
        img = pygame.image.load(os.path.join(ASSETS_DIR, "hoop.png"))
        self.image = pygame.transform.scale(img, (self.width, self.height))

    def update(self, speed):
        self.x -= speed

    def draw(self, screen):
        screen.blit(self.image, (self.x, self.y))
