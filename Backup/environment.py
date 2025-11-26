from .objects import Dino, Obstacle, BasketballPickup, Hoop
import random

class DinoEnv:
    def __init__(self):
        self.dino = Dino()
        self.obstacles = []
        self.balls = []
        self.hoops = []
        self.speed = 5
        self.score = 0
        self.basket_score = 0

        self.cactus_spawn_counter = 0
        self.cactus_spawn_gap = random.randint(200, 400)

        self.basket_spawn_counter = 0
        self.basket_spawn_gap = random.randint(150, 300)

        self.SCREEN_W = 600

    def step(self, action):
        # Apply action
        if action == 1:
            self.dino.jump()
        self.dino.update()

        # Spawn cactus
        self.cactus_spawn_counter += self.speed
        if self.cactus_spawn_counter >= self.cactus_spawn_gap:
            cactus_x = self.SCREEN_W + random.randint(0,50)
            self.obstacles.append(Obstacle(cactus_x))
            self.cactus_spawn_counter = 0
            self.cactus_spawn_gap = random.randint(200, 400)

        # Spawn basketball + hoop
        self.basket_spawn_counter += self.speed
        if self.basket_spawn_counter >= self.basket_spawn_gap:
            basket_x = self.SCREEN_W + random.randint(50,100)
            basket_y = random.randint(150,180)
            hoop_y = basket_y - 30
            self.balls.append(BasketballPickup(basket_x, basket_y))
            self.hoops.append(Hoop(basket_x, hoop_y))
            self.basket_spawn_counter = 0
            self.basket_spawn_gap = random.randint(150,300)

        # Update objects
        for ob in self.obstacles: ob.update(self.speed)
        for ball in self.balls: ball.update(self.speed)
        for hoop in self.hoops: hoop.update(self.speed)

        # Remove off-screen
        self.obstacles = [ob for ob in self.obstacles if ob.x > -50]
        self.balls = [b for b in self.balls if b.x > -50]
        self.hoops = [h for h in self.hoops if h.x > -50]

        # Check basketball collection
        for ball, hoop in zip(self.balls[:], self.hoops[:]):
            if abs(self.dino.x - ball.x) < 20 and abs(self.dino.y - ball.y) < 20:
                self.basket_score += 1
                self.balls.remove(ball)
                self.hoops.remove(hoop)

        self.score += 0.1

        closest_obstacle = self.obstacles[0].x - self.dino.x if self.obstacles else 1000
        closest_ball = self.balls[0].x - self.dino.x if self.balls else 1000
        return {'closest_obstacle': closest_obstacle, 'closest_ball': closest_ball}
