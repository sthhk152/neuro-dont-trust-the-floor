"""Watch the trained Neuroevolution AI play Don't Trust The Floor (or play manually)."""

from __future__ import annotations

import argparse
from pathlib import Path

from game import DontTrustTheFloorGame, HEIGHT, WIDTH
from neuroevolution import NeuralNetwork

HUD_HEIGHT = 64


def main() -> None:
    import pygame

    parser = argparse.ArgumentParser(description="Play or watch AI play Don't Trust The Floor")
    parser.add_argument("--genome", type=str, default="best_genome.json", help="Path to saved genome JSON")
    parser.add_argument("--level", type=int, default=0, help="Starting level (0-4)")
    parser.add_argument("--human", action="store_true", help="Play manually with Arrow keys / WASD + Space")
    args = parser.parse_args()

    net = None
    if not args.human:
        genome_path = Path(args.genome)
        if not genome_path.exists():
            raise FileNotFoundError(
                f"Genome file '{genome_path}' not found. Run 'python train.py --headless' first!"
            )
        net = NeuralNetwork.load(genome_path)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT + HUD_HEIGHT))
    pygame.display.set_caption("Don't Trust The Floor — AI Playback" if net else "Don't Trust The Floor — Human")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16, bold=True)
    small_font = pygame.font.SysFont("consolas", 13)

    game = DontTrustTheFloorGame(start_level=args.level)
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game = DontTrustTheFloorGame(start_level=args.level)

        if not game.won_all and game.alive:
            if net is not None:
                obs = game.get_observation()
                left, right, jump = net.decide(obs)
            else:
                keys = pygame.key.get_pressed()
                left = keys[pygame.K_LEFT] or keys[pygame.K_a]
                right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
                jump = keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]
            died, _ = game.step(left, right, jump)
            if died and args.human:
                game.alive = True
                game.load_level(game.level)

        # Draw HUD
        screen.fill((17, 24, 39))
        mode = "AI" if net else "HUMAN"
        status = "VICTORY!" if game.won_all else ("DEAD (Press R)" if not game.alive else "PLAYING")
        hud1 = font.render(
            f"[{mode}] Level {game.level + 1}/5 | Cleared: {game.levels_cleared} | Deaths: {game.deaths} | {status}",
            True,
            (253, 224, 71),
        )
        hud2 = small_font.render("[R] Restart   [ESC] Quit", True, (156, 163, 175))
        screen.blit(hud1, (14, 10))
        screen.blit(hud2, (14, 36))

        # Draw Game
        pygame.draw.rect(screen, (254, 243, 199), (0, HUD_HEIGHT, WIDTH, HEIGHT))
        for plat in game.platforms:
            if plat.dropped:
                continue
            pygame.draw.rect(screen, (146, 64, 14), (plat.x, HUD_HEIGHT + plat.y, plat.w, plat.h))
            pygame.draw.rect(screen, (180, 83, 9), (plat.x, HUD_HEIGHT + plat.y, plat.w, 6))

        if game.level == 3:
            ch = max(0, int(game.ceiling_y + 24))
            pygame.draw.rect(screen, (220, 38, 38), (0, HUD_HEIGHT, WIDTH, ch))

        for s in game.spikes:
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

        pygame.draw.rect(screen, (17, 24, 39), (game.goal.x + 2, HUD_HEIGHT + game.goal.y, 4, game.goal.h))
        pygame.draw.polygon(
            screen,
            (16, 185, 129),
            [
                (game.goal.x + 6, HUD_HEIGHT + game.goal.y),
                (game.goal.x + 28, HUD_HEIGHT + game.goal.y + 10),
                (game.goal.x + 6, HUD_HEIGHT + game.goal.y + 20),
            ],
        )

        p = game.player
        pygame.draw.rect(screen, (37, 99, 235) if net else (17, 24, 39), (p.x, HUD_HEIGHT + p.y, p.w, p.h))
        pygame.draw.rect(screen, (255, 255, 255), (p.x + 5, HUD_HEIGHT + p.y + 6, 4, 5))
        pygame.draw.rect(screen, (255, 255, 255), (p.x + 15, HUD_HEIGHT + p.y + 6, 4, 5))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
