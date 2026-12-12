"""Train a Neuroevolution AI to play Don't Trust The Floor."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from game import DontTrustTheFloorGame, HEIGHT, WIDTH
from neuroevolution import Population

HUD_HEIGHT = 64
STALL_LIMIT = 160
MAX_LEVEL_STEPS = 900


class AgentRunner:
    def __init__(self, start_level: int = 0) -> None:
        self.game = DontTrustTheFloorGame(start_level=start_level)
        self.max_progress = 0.0
        self.stall_frames = 0
        self.done = False

    def step(self, genome) -> None:
        if self.done:
            return
        obs = self.game.get_observation()
        left, right, jump = genome.decide(obs)
        died, cleared = self.game.step(left, right, jump)

        if cleared:
            self.max_progress = 0.0
            self.stall_frames = 0
        else:
            prog = self.game.progress_score()
            if prog > self.max_progress + 0.5:
                self.max_progress = prog
                self.stall_frames = 0
            else:
                self.stall_frames += 1

        if died or self.game.won_all or self.stall_frames >= STALL_LIMIT or self.game.level_steps >= MAX_LEVEL_STEPS:
            self.done = True

    def fitness(self) -> float:
        return (
            self.game.levels_cleared * 1500.0
            + self.max_progress
            + (500.0 if self.game.won_all else 0.0)
            - self.game.steps * 0.02
        )


def evaluate_headless(pop: Population, start_level: int) -> tuple[List[float], int, int]:
    runners = [AgentRunner(start_level) for _ in range(pop.pop_size)]
    while not all(r.done for r in runners):
        for r, g in zip(runners, pop.genomes):
            r.step(g)
    fitnesses = [r.fitness() for r in runners]
    max_level = max(r.game.level + 1 for r in runners)
    winners = sum(1 for r in runners if r.game.won_all)
    return fitnesses, max_level, winners


def draw_world(screen, font, small_font, pop: Population, runners: List[AgentRunner], speed_mult: int) -> None:
    import pygame

    # Pick the leading active agent to display its level environment
    active = [r for r in runners if not r.done]
    leader = max(active if active else runners, key=lambda r: (r.game.levels_cleared, r.max_progress))
    g = leader.game

    # Top HUD
    screen.fill((17, 24, 39))
    alive_cnt = len(active)
    best_lvl = max(r.game.level + 1 for r in runners)
    hud1 = font.render(
        f"Gen {pop.generation} | Alive {alive_cnt}/{pop.pop_size} | Level {g.level + 1}/5 (Max {best_lvl}) | Best Ever {pop.best_ever_fitness:.1f}",
        True,
        (253, 224, 71),
    )
    hud2 = small_font.render(
        "[SPACE] Speed: " + (f"{speed_mult}x" if speed_mult < 20 else "TURBO") + "   [S] Save Best   [ESC] Quit",
        True,
        (156, 163, 175),
    )
    screen.blit(hud1, (14, 10))
    screen.blit(hud2, (14, 36))

    # Game canvas area
    canvas_rect = pygame.Rect(0, HUD_HEIGHT, WIDTH, HEIGHT)
    pygame.draw.rect(screen, (254, 243, 199), canvas_rect)

    # Platforms
    for plat in g.platforms:
        if plat.dropped:
            continue
        pygame.draw.rect(screen, (146, 64, 14), (plat.x, HUD_HEIGHT + plat.y, plat.w, plat.h))
        pygame.draw.rect(screen, (180, 83, 9), (plat.x, HUD_HEIGHT + plat.y, plat.w, 6))

    # Falling ceiling (Level 4)
    if g.level == 3:
        ch = max(0, int(g.ceiling_y + 24))
        pygame.draw.rect(screen, (220, 38, 38), (0, HUD_HEIGHT, WIDTH, ch))

    # Spikes
    for s in g.spikes:
        if s.hidden:
            continue
        cnt = max(1, int(s.w // 14))
        sw = s.w / cnt
        for i in range(cnt):
            pts = [
                (s.x + i * sw, HUD_HEIGHT + s.y + s.h),
                (s.x + i * sw + sw / 2, HUD_HEIGHT + s.y),
                (s.x + (i + 1) * sw, HUD_HEIGHT + s.y + s.h),
            ]
            pygame.draw.polygon(screen, (220, 38, 38), pts)

    # Goal Flag
    pygame.draw.rect(screen, (17, 24, 39), (g.goal.x + 2, HUD_HEIGHT + g.goal.y, 4, g.goal.h))
    flag_pts = [
        (g.goal.x + 6, HUD_HEIGHT + g.goal.y),
        (g.goal.x + 28, HUD_HEIGHT + g.goal.y + 10),
        (g.goal.x + 6, HUD_HEIGHT + g.goal.y + 20),
    ]
    pygame.draw.polygon(screen, (16, 185, 129), flag_pts)

    # Draw all alive agents on the same level as leader
    for r in active:
        if r.game.level != g.level:
            continue
        p = r.game.player
        is_leader = r is leader
        color = (37, 99, 235) if is_leader else (17, 24, 39)
        pygame.draw.rect(screen, color, (p.x, HUD_HEIGHT + p.y, p.w, p.h))
        pygame.draw.rect(screen, (255, 255, 255), (p.x + 5, HUD_HEIGHT + p.y + 6, 4, 5))
        pygame.draw.rect(screen, (255, 255, 255), (p.x + 15, HUD_HEIGHT + p.y + 6, 4, 5))

    pygame.display.flip()


def run_visual(pop: Population, generations: int, start_level: int, save_path: Path) -> None:
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT + HUD_HEIGHT))
    pygame.display.set_caption("Don't Trust The Floor — Neuroevolution AI")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16, bold=True)
    small_font = pygame.font.SysFont("consolas", 13)

    speeds = [1, 3, 8, 25]
    speed_idx = 1

    for _ in range(generations):
        runners = [AgentRunner(start_level) for _ in range(pop.pop_size)]
        while not all(r.done for r in runners):
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    if pop.best_ever_genome is not None:
                        pop.best_ever_genome.save(save_path)
                    pygame.quit()
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if pop.best_ever_genome is not None:
                            pop.best_ever_genome.save(save_path)
                        pygame.quit()
                        return
                    if event.key == pygame.K_SPACE:
                        speed_idx = (speed_idx + 1) % len(speeds)
                    if event.key == pygame.K_s and pop.best_ever_genome is not None:
                        pop.best_ever_genome.save(save_path)
                        print(f"Saved best genome to {save_path}")

            for _step in range(speeds[speed_idx]):
                for r, g in zip(runners, pop.genomes):
                    r.step(g)
                if all(r.done for r in runners):
                    break

            draw_world(screen, font, small_font, pop, runners, speeds[speed_idx])
            clock.tick(60)

        fitnesses = [r.fitness() for r in runners]
        max_lvl = max(r.game.level + 1 for r in runners)
        winners = sum(1 for r in runners if r.game.won_all)
        gen_num = pop.generation
        stats = pop.evolve(fitnesses)
        print(
            f"Gen {gen_num:3d} | Best: {stats['best']:7.1f} | Avg: {stats['avg']:7.1f} "
            f"| BestEver: {stats['best_ever']:7.1f} | MaxLvl: {max_lvl}/5 | Winners: {winners}"
        )
        if pop.best_ever_genome is not None:
            pop.best_ever_genome.save(save_path)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Neuroevolution trainer for Don't Trust The Floor")
    parser.add_argument("--generations", type=int, default=60, help="Number of generations to evolve")
    parser.add_argument("--pop-size", type=int, default=80, help="Population size per generation")
    parser.add_argument("--level", type=int, default=0, help="Starting level index (0-4)")
    parser.add_argument("--headless", action="store_true", help="Train without Pygame window (fast)")
    parser.add_argument("--save", type=str, default="best_genome.json", help="Path to save best genome")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    pop = Population(pop_size=args.pop_size, seed=args.seed)
    save_path = Path(args.save)

    if args.headless:
        for _ in range(args.generations):
            fitnesses, max_lvl, winners = evaluate_headless(pop, args.level)
            gen_num = pop.generation
            stats = pop.evolve(fitnesses)
            print(
                f"Gen {gen_num:3d} | Best: {stats['best']:7.1f} | Avg: {stats['avg']:7.1f} "
                f"| BestEver: {stats['best_ever']:7.1f} | MaxLvl: {max_lvl}/5 | Winners: {winners}"
            )
        if pop.best_ever_genome is not None:
            pop.best_ever_genome.save(save_path)
            print(f"Saved best genome to {save_path}")
    else:
        run_visual(pop, args.generations, args.level, save_path)


if __name__ == "__main__":
    main()
