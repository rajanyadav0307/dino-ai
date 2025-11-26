import pygame, sys
from ui.game_ui import GameUI

SCREEN_W, SCREEN_H = 1080, 720

class MainUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("Dino AI Learning")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 30)
        self.smallfont = pygame.font.SysFont("Arial", 24)

        self.state = "welcome"  # welcome -> menu -> intro -> play
        self.student_name = ""
        self.student_ml = ""
        self.input_active = False

    def draw_welcome(self):
        self.screen.fill((240, 248, 255))
        title = self.font.render("Welcome to Dino AI Learning!", True, (0,0,50))
        self.screen.blit(title, (SCREEN_W//2 - title.get_width()//2, 100))

        prompt = self.smallfont.render("Enter your Name: " + self.student_name, True, (0,0,0))
        self.screen.blit(prompt, (SCREEN_W//2 - prompt.get_width()//2, 250))

        prompt2 = self.smallfont.render("Prior Knowledge to ML (Supervised): " + self.student_ml, True, (0,0,0))
        self.screen.blit(prompt2, (SCREEN_W//2 - prompt2.get_width()//2, 300))

        info = self.smallfont.render("Press ENTER to submit", True, (50,50,50))
        self.screen.blit(info, (SCREEN_W//2 - info.get_width()//2, 500))

    def draw_menu(self):
        self.screen.fill((230, 245, 255))
        title = self.font.render(f"Hello {self.student_name}", True, (0,0,50))
        self.screen.blit(title, (SCREEN_W//2 - title.get_width()//2, 100))

        option1 = self.smallfont.render("1. Know Supervised Learning", True, (0,0,0))
        self.screen.blit(option1, (SCREEN_W//2 - option1.get_width()//2, 250))
        option2 = self.smallfont.render("2. Play Game", True, (0,0,0))
        self.screen.blit(option2, (SCREEN_W//2 - option2.get_width()//2, 300))

        info = self.smallfont.render("Press 1 or 2", True, (50,50,50))
        self.screen.blit(info, (SCREEN_W//2 - info.get_width()//2, 500))

    def draw_intro(self):
        self.screen.fill((255, 250, 240))
        text = self.smallfont.render(
            "Supervised Learning: AI learns from your actions (jump to avoid cactus).", True, (0,0,0)
        )
        self.screen.blit(text, (SCREEN_W//2 - text.get_width()//2, SCREEN_H//2 - 20))

        info = self.smallfont.render("Press ENTER to go back to menu", True, (50,50,50))
        self.screen.blit(info, (SCREEN_W//2 - info.get_width()//2, SCREEN_H//2 + 40))

    def run(self):
        active_input = "name"
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: sys.exit()
                if event.type == pygame.KEYDOWN:
                    if self.state == "welcome":
                        if event.key == pygame.K_RETURN:
                            if self.student_name and self.student_ml:
                                print(f"[DB] Storing user info: {self.student_name}, {self.student_ml}")
                                self.state = "menu"
                        elif event.key == pygame.K_BACKSPACE:
                            if active_input == "name" and self.student_name:
                                self.student_name = self.student_name[:-1]
                            elif active_input == "ml" and self.student_ml:
                                self.student_ml = self.student_ml[:-1]
                        else:
                            char = event.unicode
                            if active_input == "name":
                                self.student_name += char
                            elif active_input == "ml":
                                self.student_ml += char
                        # Switch field on TAB
                        if event.key == pygame.K_TAB:
                            active_input = "ml" if active_input=="name" else "name"

                    elif self.state == "menu":
                        if event.key == pygame.K_1:
                            self.state = "intro"
                        elif event.key == pygame.K_2:
                            self.state = "play"
                            self.game_ui = GameUI(SCREEN_W, SCREEN_H)
                            self.game_ui.run()
                            self.state = "menu"  # return to menu after game
                    elif self.state == "intro" and event.key == pygame.K_RETURN:
                        self.state = "menu"

            # ---------------- Draw ----------------
            if self.state == "welcome":
                self.draw_welcome()
            elif self.state == "menu":
                self.draw_menu()
            elif self.state == "intro":
                self.draw_intro()

            pygame.display.flip()
            self.clock.tick(60)
