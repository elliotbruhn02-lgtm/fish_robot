import math
import random
import time
from dataclasses import dataclass

import numpy as np
import pygame

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as e:
    raise SystemExit('Missing gymnasium. Install with: pip install gymnasium') from e

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
except ImportError as e:
    raise SystemExit('Missing stable-baselines3. Install with: pip install stable-baselines3') from e


WIDTH, HEIGHT = 1000, 650
TANK_MARGIN = 50
MAX_STEPS = 500


@dataclass
class Button:
    x: float
    y: float
    radius: float = 24.0


class FishEnv(gym.Env):
    metadata = {"render_modes": ["human", None], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.dt = 0.10
        self.max_speed = 5.0
        self.max_turn = 3.0
        self.drag = 0.93
        self.turn_drag = 0.85

        # Actions are two virtual tail motors in [-1, 1].
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        # Observation: normalized x,y, vx,vy, heading sin/cos, relative button x,y.
        self.observation_space = spaces.Box(-1.5, 1.5, shape=(8,), dtype=np.float32)

        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None
        self.steps = 0
        self.episode_reward = 0.0
        self.last_distance = 0.0
        self.successes = 0

        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.angle = 0.0
        self.ang_vel = 0.0
        self.tail_phase = 0.0
        self.tail1 = 0.0
        self.tail2 = 0.0
        self.button = Button(0.0, 0.0)

    def _random_button(self):
        side = random.choice(["left", "right", "top", "bottom"])
        pad = 90
        if side == "left":
            return Button(TANK_MARGIN + 18, random.uniform(TANK_MARGIN + pad, HEIGHT - TANK_MARGIN - pad))
        if side == "right":
            return Button(WIDTH - TANK_MARGIN - 18, random.uniform(TANK_MARGIN + pad, HEIGHT - TANK_MARGIN - pad))
        if side == "top":
            return Button(random.uniform(TANK_MARGIN + pad, WIDTH - TANK_MARGIN - pad), TANK_MARGIN + 18)
        return Button(random.uniform(TANK_MARGIN + pad, WIDTH - TANK_MARGIN - pad), HEIGHT - TANK_MARGIN - 18)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.episode_reward = 0.0
        self.x = random.uniform(WIDTH * 0.35, WIDTH * 0.65)
        self.y = random.uniform(HEIGHT * 0.35, HEIGHT * 0.65)
        self.vx = self.vy = 0.0
        self.angle = random.uniform(-math.pi, math.pi)
        self.ang_vel = 0.0
        self.tail_phase = 0.0
        self.tail1 = self.tail2 = 0.0
        self.button = self._random_button()
        self.last_distance = self._distance_to_button()
        obs = self._get_obs()
        if self.render_mode == "human":
            self.render()
        return obs, {}

    def _distance_to_button(self):
        return math.hypot(self.button.x - self.x, self.button.y - self.y)

    def _get_obs(self):
        relx = (self.button.x - self.x) / WIDTH
        rely = (self.button.y - self.y) / HEIGHT
        return np.array([
            (self.x - WIDTH/2) / (WIDTH/2),
            (self.y - HEIGHT/2) / (HEIGHT/2),
            self.vx / self.max_speed,
            self.vy / self.max_speed,
            math.sin(self.angle),
            math.cos(self.angle),
            relx,
            rely,
        ], dtype=np.float32)

    def step(self, action):
        self.steps += 1
        a1, a2 = np.clip(action, -1, 1)
        self.tail1 = float(a1)
        self.tail2 = float(a2)

        # Simple fake hydrodynamics: alternating tail bends generate thrust,
        # while asymmetric bends generate turning.
        wag = float(a1 - a2)
        bend = float(a1 + a2)
        thrust = abs(wag) * (1.0 - min(1.0, abs(bend) * 0.35))
        turn = bend * 0.14

        self.ang_vel = self.ang_vel * self.turn_drag + turn
        self.angle += self.ang_vel

        forward_x = math.cos(self.angle)
        forward_y = math.sin(self.angle)
        self.vx = self.vx * self.drag + forward_x * thrust * 0.42
        self.vy = self.vy * self.drag + forward_y * thrust * 0.42

        speed = math.hypot(self.vx, self.vy)
        if speed > self.max_speed:
            s = self.max_speed / speed
            self.vx *= s
            self.vy *= s

        self.x += self.vx
        self.y += self.vy
        self.tail_phase += 0.35 + 0.3 * abs(wag)

        # Tank collision.
        hit_wall = False
        if self.x < TANK_MARGIN + 20:
            self.x = TANK_MARGIN + 20
            self.vx = abs(self.vx) * 0.2
            hit_wall = True
        elif self.x > WIDTH - TANK_MARGIN - 20:
            self.x = WIDTH - TANK_MARGIN - 20
            self.vx = -abs(self.vx) * 0.2
            hit_wall = True
        if self.y < TANK_MARGIN + 20:
            self.y = TANK_MARGIN + 20
            self.vy = abs(self.vy) * 0.2
            hit_wall = True
        elif self.y > HEIGHT - TANK_MARGIN - 20:
            self.y = HEIGHT - TANK_MARGIN - 20
            self.vy = -abs(self.vy) * 0.2
            hit_wall = True

        distance = self._distance_to_button()
        progress = self.last_distance - distance
        self.last_distance = distance

        # Reward progress and a tiny amount of thrust efficiency.
        reward = progress * 0.30
        reward -= 0.002 * (float(a1*a1) + float(a2*a2))
        if hit_wall:
            reward -= 0.08

        pressed = distance < (self.button.radius + 26)
        if pressed:
            reward += 25.0
            self.successes += 1

        terminated = pressed
        truncated = self.steps >= MAX_STEPS
        self.episode_reward += reward

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), float(reward), terminated, truncated, {
            "distance": distance,
            "success": pressed,
        }

    def _ensure_window(self):
        if self.screen is None:
            pygame.init()
            pygame.display.set_caption("Learning Fish Robot")
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("arial", 24, bold=True)
            self.small_font = pygame.font.SysFont("arial", 18)

    @staticmethod
    def _rotate_point(px, py, ox, oy, angle):
        c, s = math.cos(angle), math.sin(angle)
        x, y = px - ox, py - oy
        return ox + x*c - y*s, oy + x*s + y*c

    def _draw_fish(self):
        cx, cy = self.x, self.y
        ang = self.angle

        # Body ellipse on transparent surface, rotated into heading.
        body = pygame.Surface((130, 72), pygame.SRCALPHA)
        pygame.draw.ellipse(body, (70, 175, 220), (15, 10, 90, 52))
        pygame.draw.circle(body, (10, 20, 30), (90, 28), 5)
        pygame.draw.circle(body, (235, 245, 250), (89, 27), 2)
        pygame.draw.polygon(body, (55, 145, 190), [(35, 30), (5, 8), (10, 34)])
        rotated = pygame.transform.rotate(body, -math.degrees(ang))
        rect = rotated.get_rect(center=(cx, cy))
        self.screen.blit(rotated, rect)

        # Two linked tail segments.
        tail_base = (cx - math.cos(ang)*40, cy - math.sin(ang)*40)
        seg1_ang = ang + math.pi + self.tail1 * 0.75
        p1 = (tail_base[0] + math.cos(seg1_ang)*36, tail_base[1] + math.sin(seg1_ang)*36)
        seg2_ang = seg1_ang + self.tail2 * 0.75
        p2 = (p1[0] + math.cos(seg2_ang)*38, p1[1] + math.sin(seg2_ang)*38)
        pygame.draw.line(self.screen, (45, 120, 165), tail_base, p1, 12)
        pygame.draw.line(self.screen, (35, 95, 145), p1, p2, 9)
        fin_left = (p2[0] + math.cos(seg2_ang + 2.2)*24, p2[1] + math.sin(seg2_ang + 2.2)*24)
        fin_right = (p2[0] + math.cos(seg2_ang - 2.2)*24, p2[1] + math.sin(seg2_ang - 2.2)*24)
        pygame.draw.polygon(self.screen, (35, 95, 145), [p2, fin_left, fin_right])

    def render(self):
        self._ensure_window()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise SystemExit

        self.screen.fill((218, 242, 250))
        pygame.draw.rect(self.screen, (35, 85, 110),
                         (TANK_MARGIN, TANK_MARGIN, WIDTH-2*TANK_MARGIN, HEIGHT-2*TANK_MARGIN), 5)

        # Button.
        pygame.draw.circle(self.screen, (160, 35, 45), (int(self.button.x), int(self.button.y)), int(self.button.radius + 8))
        pygame.draw.circle(self.screen, (235, 60, 70), (int(self.button.x), int(self.button.y)), int(self.button.radius))
        pygame.draw.circle(self.screen, (255, 185, 185), (int(self.button.x-6), int(self.button.y-6)), 7)

        self._draw_fish()

        dist = self._distance_to_button()
        info1 = self.font.render("Fish Robot — reach the red button", True, (15, 35, 50))
        info2 = self.small_font.render(
            f"Step {self.steps}/{MAX_STEPS}   Episode reward {self.episode_reward:6.2f}   Distance {dist:6.1f}",
            True, (15, 35, 50))
        info3 = self.small_font.render("ESC closes the window", True, (60, 70, 75))
        self.screen.blit(info1, (TANK_MARGIN, 10))
        self.screen.blit(info2, (TANK_MARGIN, HEIGHT - 34))
        self.screen.blit(info3, (WIDTH - 250, 14))

        keys = pygame.key.get_pressed()
        if keys[pygame.K_ESCAPE]:
            self.close()
            raise SystemExit

        pygame.display.flip()
        self.clock.tick(60)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None


def train(total_steps=200_000):
    env = FishEnv(render_mode=None)
    check_env(env, warn=True)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.99,
    )
    model.learn(total_timesteps=total_steps)
    model.save("fish_brain")
    print("Saved model to fish_brain.zip")
    env.close()


def watch(model_path="fish_brain"):
    env = FishEnv(render_mode="human")
    model = PPO.load(model_path)
    obs, _ = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            time.sleep(0.5)
            obs, _ = env.reset()


def random_demo():
    env = FishEnv(render_mode="human")
    obs, _ = env.reset()
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            time.sleep(0.4)
            obs, _ = env.reset()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train and watch a simple learning fish robot.")
    parser.add_argument("mode", choices=["demo", "train", "watch"], help="demo=random fish, train=PPO training, watch=watch trained model")
    parser.add_argument("--steps", type=int, default=200_000, help="training steps")
    parser.add_argument("--model", default="fish_brain", help="model path for watch")
    args = parser.parse_args()

    if args.mode == "demo":
        random_demo()
    elif args.mode == "train":
        train(args.steps)
    else:
        watch(args.model)
