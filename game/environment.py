# game/environment.py
from .objects import Dino, Obstacle, BasketballPickup, Hoop
import random

class DinoEnv:
    def __init__(self, screen_w=1080, screen_h=720):
        self.SCREEN_W = screen_w
        self.SCREEN_H = screen_h
        self.ground_y = int(250 * self.SCREEN_H / 300)  # scale ground
        self.dino = Dino(self.SCREEN_H)
        self.obstacles = []
        self.balls = []
        self.hoops = []
        self.speed = int(5 * self.SCREEN_H / 300)
        self.score = 0
        self.basket_score = 0
        self.cactus_spawn_counter = 0
        self.cactus_spawn_gap = random.randint(int(200*self.SCREEN_H/300), int(400*self.SCREEN_H/300))
        self.basket_spawn_counter = 0
        self.basket_spawn_gap = random.randint(int(150*self.SCREEN_H/300), int(300*self.SCREEN_H/300))

    def step(self, action):
        collected = False
        collision = False
        if action==1: self.dino.jump()
        self.dino.update()

        # spawn cactus
        self.cactus_spawn_counter += self.speed
        if self.cactus_spawn_counter >= self.cactus_spawn_gap:
            self.obstacles.append(Obstacle(self.SCREEN_W + random.randint(0,50), self.SCREEN_H))
            self.cactus_spawn_counter=0
            self.cactus_spawn_gap=random.randint(int(200*self.SCREEN_H/300), int(400*self.SCREEN_H/300))

        # spawn basketball
        self.basket_spawn_counter += self.speed
        if self.basket_spawn_counter >= self.basket_spawn_gap:
            basket_x = self.SCREEN_W + random.randint(50,100)
            # place basket between dino head and max jump
            max_jump_y = self.dino.y - int(15 * self.dino.height / 40) * 10
            basket_y = random.randint(max_jump_y + int(self.dino.height/2), self.dino.y - int(self.dino.height/2))
            self.balls.append(BasketballPickup(basket_x, basket_y, self.SCREEN_H))
            self.hoops.append(Hoop(basket_x, basket_y - int(30 * self.SCREEN_H/300), self.SCREEN_H))
            self.basket_spawn_counter=0
            self.basket_spawn_gap=random.randint(int(150*self.SCREEN_H/300), int(300*self.SCREEN_H/300))

        # update objects
        for ob in self.obstacles: ob.update(self.speed)
        for ball in self.balls: ball.update(self.speed)
        for hoop in self.hoops: hoop.update(self.speed)

        # check ball collection
        for ball, hoop in zip(self.balls[:], self.hoops[:]):
            if abs(self.dino.x-ball.x)<self.dino.width and abs(self.dino.y-ball.y)<self.dino.height:
                self.basket_score+=1
                collected=True
                try:
                    self.balls.remove(ball)
                    self.hoops.remove(hoop)
                except ValueError: pass

        # remove offscreen
        self.obstacles = [o for o in self.obstacles if o.x>-50]
        self.balls = [b for b in self.balls if b.x>-50]
        self.hoops = [h for h in self.hoops if h.x>-50]

        # collision
        if self.obstacles:
            nearest = self.obstacles[0]
            if abs(self.dino.x-nearest.x)<self.dino.width and self.dino.y >= self.ground_y - nearest.height:
                collision=True

        # score increment
        self.score += 0.1

        # return state
        closest_obstacle = self.obstacles[0].x - self.dino.x if self.obstacles else 1000
        closest_ball = self.balls[0].x - self.dino.x if self.balls else 1000

        return {
            'closest_obstacle': closest_obstacle,
            'closest_ball': closest_ball,
            'dino_vel': self.dino.vel_y,
            'dino_y': self.dino.y,
            'dino_in_air': self.dino.is_jumping,
            'collected': collected,
            'collision': collision
        }
