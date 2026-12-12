"""Python port of Don't Trust The Floor physics & 5 levels for Neuroevolution AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

WIDTH = 720
HEIGHT = 380
NUM_LEVELS = 5


@dataclass
class Platform:
    x: float
    y: float
    w: float
    h: float
    trap_drop: bool = False
    dropped: bool = False


@dataclass
class Spike:
    x: float
    y: float
    w: float
    h: float
    hidden: bool = False
    trigger_x: float = 0.0


@dataclass
class Goal:
    x: float
    y: float
    w: float = 26.0
    h: float = 36.0
    run_away: bool = False


@dataclass
class Player:
    x: float = 46.0
    y: float = 260.0
    vx: float = 0.0
    vy: float = 0.0
    w: float = 24.0
    h: float = 24.0
    on_ground: bool = False
    coyote: int = 0


def rect_hit(ax: float, ay: float, aw: float, ah: float,
             bx: float, by: float, bw: float, bh: float) -> bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


class DontTrustTheFloorGame:
    """Deterministic simulation of Don't Trust The Floor."""

    INPUT_SIZE = 13
    OUTPUT_SIZE = 3  # [left, right, jump]

    def __init__(self, start_level: int = 0) -> None:
        self.start_level = start_level
        self.level = start_level
        self.deaths = 0
        self.alive = True
        self.won_all = False
        self.levels_cleared = 0
        self.steps = 0
        self.level_steps = 0
        self.inverted = False
        self.flag_moved = False
        self.ceiling_y = -40.0
        self.player = Player()
        self.platforms: List[Platform] = []
        self.spikes: List[Spike] = []
        self.goal = Goal(520.0, 274.0)
        self.wrapped_level4 = False
        self.load_level(start_level)

    def load_level(self, idx: int) -> None:
        self.level = idx
        self.level_steps = 0
        self.inverted = False
        self.flag_moved = False
        self.wrapped_level4 = False
        self.ceiling_y = -40.0
        self.player = Player()
        self.spikes = []

        if idx == 0:
            self.platforms = [
                Platform(0, 310, 240, 70),
                Platform(240, 310, 120, 70, trap_drop=True, dropped=False),
                Platform(360, 310, 360, 70),
            ]
            self.goal = Goal(520, 274, 26, 36, run_away=True)
        elif idx == 1:
            self.platforms = [
                Platform(0, 310, 190, 70),
                Platform(250, 280, 140, 24),
                Platform(460, 310, 260, 70),
            ]
            self.spikes = [
                Spike(300, 280, 38, 16, hidden=True, trigger_x=255),
                Spike(540, 310, 42, 16, hidden=True, trigger_x=500),
            ]
            self.goal = Goal(650, 274, 26, 36)
        elif idx == 2:
            self.platforms = [
                Platform(0, 310, 210, 70),
                Platform(260, 285, 170, 24),
                Platform(490, 310, 230, 70),
            ]
            self.spikes = [
                Spike(330, 269, 28, 16, hidden=False),
            ]
            self.goal = Goal(650, 274, 26, 36)
        elif idx == 3:
            self.ceiling_y = 0.0
            self.platforms = [
                Platform(0, 310, 720, 70),
                Platform(580, 180, 26, 130),
            ]
            self.goal = Goal(645, 274, 26, 36)
        else:
            self.platforms = [
                Platform(0, 310, 220, 70),
                Platform(290, 290, 120, 24, trap_drop=True, dropped=False),
                Platform(480, 310, 240, 70),
            ]
            self.goal = Goal(640, 274, 26, 36)

    def step(self, left: bool, right: bool, jump: bool) -> Tuple[bool, bool]:
        """Advance simulation by 1 frame.

        Returns (died, level_cleared).
        """
        if not self.alive or self.won_all:
            return False, False

        self.steps += 1
        self.level_steps += 1
        p = self.player

        # Level 3 sneaky control inversion past x > 215
        if self.level == 2 and p.x > 215 and not self.inverted:
            self.inverted = True

        go_l = right if self.inverted else left
        go_r = left if self.inverted else right

        if go_l and not go_r:
            p.vx = -4.2
        elif go_r and not go_l:
            p.vx = 4.2
        else:
            p.vx *= 0.72

        if p.on_ground:
            p.coyote = 6
        elif p.coyote > 0:
            p.coyote -= 1

        if jump and p.coyote > 0:
            p.vy = -9.6
            p.on_ground = False
            p.coyote = 0

        p.vy = min(12.0, p.vy + 0.52)
        p.x += p.vx

        # Level 4 secret wrap-around!
        if self.level == 3:
            if p.x < -18:
                p.x = WIDTH - 30.0
                self.wrapped_level4 = True
            elif p.x > WIDTH - p.w:
                p.x = WIDTH - p.w
        else:
            p.x = max(0.0, min(WIDTH - p.w, p.x))

        # Horizontal wall collisions
        for plat in self.platforms:
            if plat.dropped:
                continue
            if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vx > 0:
                    p.x = plat.x - p.w
                elif p.vx < 0:
                    p.x = plat.x + plat.w

        # Vertical movement & platform collisions
        p.y += p.vy
        p.on_ground = False
        for plat in self.platforms:
            if plat.trap_drop and not plat.dropped and p.x + p.w > plat.x + 26 and p.x < plat.x + plat.w:
                plat.dropped = True
            if plat.dropped:
                continue
            if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vy > 0:
                    p.y = plat.y - p.h
                    p.vy = 0.0
                    p.on_ground = True
                elif p.vy < 0:
                    p.y = plat.y + plat.h
                    p.vy = 0.0

        # Level 1 runaway flag
        if self.goal.run_away and not self.flag_moved and p.x > 470:
            self.flag_moved = True
            self.goal.x = 668.0

        # Level 4 falling ceiling
        if self.level == 3:
            self.ceiling_y += 0.36
            if p.y < self.ceiling_y + 24:
                self.deaths += 1
                self.alive = False
                return True, False

        # Spikes trigger & collision
        for s in self.spikes:
            if s.hidden and p.x + p.w > s.trigger_x:
                s.hidden = False
                s.y -= 16.0
            if not s.hidden and rect_hit(p.x, p.y, p.w, p.h, s.x, s.y, s.w, s.h):
                self.deaths += 1
                self.alive = False
                return True, False

        # Fall off screen
        if p.y > HEIGHT + 20:
            self.deaths += 1
            self.alive = False
            return True, False

        # Goal reached
        if rect_hit(p.x, p.y, p.w, p.h, self.goal.x, self.goal.y, self.goal.w, self.goal.h):
            self.levels_cleared += 1
            if self.level + 1 >= NUM_LEVELS:
                self.won_all = True
            else:
                self.load_level(self.level + 1)
            return False, True

        return False, False

    def _floor_distance_at(self, sample_x: float, from_y: float) -> float:
        """Normalized vertical distance from `from_y` down to nearest solid platform."""
        best = HEIGHT - from_y
        found = False
        for plat in self.platforms:
            if plat.dropped:
                continue
            if plat.x <= sample_x <= plat.x + plat.w and plat.y >= from_y - 4:
                dist = max(0.0, plat.y - from_y)
                if not found or dist < best:
                    best = dist
                    found = True
        if not found:
            return 1.0
        return min(1.0, best / HEIGHT)

    def get_observation(self) -> np.ndarray:
        """Return normalized 13-element sensor vector for the neural network."""
        p = self.player
        cx = p.x + p.w * 0.5
        cy = p.y + p.h * 0.5
        bottom = p.y + p.h

        # Floor directly below & ahead
        floor_below = self._floor_distance_at(cx, bottom)
        ahead_dir = 1.0 if p.vx >= 0 else -1.0
        floor_ahead = self._floor_distance_at(cx + ahead_dir * 38.0, bottom)

        # Nearest wall ahead (horizontal)
        wall_dist = 1.0
        for plat in self.platforms:
            if plat.dropped:
                continue
            if plat.y < bottom - 2 and plat.y + plat.h > p.y + 2:
                if ahead_dir > 0 and plat.x >= p.x + p.w:
                    wall_dist = min(wall_dist, (plat.x - (p.x + p.w)) / WIDTH)
                elif ahead_dir < 0 and plat.x + plat.w <= p.x:
                    wall_dist = min(wall_dist, (p.x - (plat.x + plat.w)) / WIDTH)

        # Nearest visible spike
        spike_dx = 1.0
        spike_dy = 0.0
        min_sdist = 1e9
        for s in self.spikes:
            if s.hidden:
                continue
            scx = s.x + s.w * 0.5
            scy = s.y + s.h * 0.5
            d = abs(scx - cx) + abs(scy - cy)
            if d < min_sdist:
                min_sdist = d
                spike_dx = (scx - cx) / WIDTH
                spike_dy = (scy - cy) / HEIGHT

        if self.ceiling_y < 0:
            ceiling_danger = 0.0
        else:
            ceiling_danger = max(0.0, min(1.0, 1.0 - (p.y - (self.ceiling_y + 24.0)) / HEIGHT))

        return np.array([
            p.x / WIDTH,
            p.y / HEIGHT,
            p.vx / 4.2,
            p.vy / 12.0,
            1.0 if p.on_ground else 0.0,
            (self.goal.x - p.x) / WIDTH,
            (self.goal.y - p.y) / HEIGHT,
            1.0 if self.inverted else 0.0,
            floor_below,
            floor_ahead,
            wall_dist,
            spike_dx,
            ceiling_danger,
        ], dtype=np.float32)

    def progress_score(self) -> float:
        """Dense progress score within the current level for fitness shaping."""
        p = self.player
        if self.level == 3:
            if not self.wrapped_level4:
                # Reward moving left toward the wrap edge (-18)
                return max(0.0, (46.0 - p.x) / 64.0) * 300.0
            else:
                # Wrapped! Now move left toward goal at 645
                return 350.0 + max(0.0, 1.0 - abs(p.x - self.goal.x) / 100.0) * 300.0
        else:
            start_x = 46.0
            total = max(1.0, self.goal.x - start_x)
            return max(0.0, min(1.2, (p.x - start_x) / total)) * 500.0
