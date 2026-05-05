"""
main.py – Entry point for Smart Racing Rival.

Wires together:
  GameEngine      → rendering + physics
  DQNAgent        → AI action selection
  Trainer         → reward + learning
  PlayerClassifier → player behaviour analysis
  HUD             → in-game overlay
  Overlay         → title/pause screens
  MetricsDashboard → background matplotlib charts

Run:
    python main.py [--no-dashboard] [--difficulty easy|medium|hard]

Controls:
    W/UP     – Accelerate
    S/DOWN   – Brake
    A/LEFT   – Turn left
    D/RIGHT  – Turn right
    SPACE    – Nitro boost
    P        – Pause
    ESC      – Quit
"""

import sys
import argparse
import pygame

# ── CLI arguments ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Smart Racing Rival")
parser.add_argument("--no-dashboard", action="store_true",
                    help="Disable the matplotlib metrics window")
parser.add_argument("--difficulty", default="medium",
                    choices=["easy", "medium", "hard"])
args = parser.parse_args()

# ── Imports ────────────────────────────────────────────────────────────────────
from config import (SCREEN_W, SCREEN_H, FPS, TITLE, WORLD_W, WORLD_H,
                    C_BLACK, NITRO_DURATION)
from game.engine  import GameEngine
from ai.dqn_agent import DQNAgent
from ai.trainer   import Trainer
from analysis.classifier import PlayerClassifier
from ui.hud     import HUD
from ui.overlay import Overlay

# Metrics dashboard (optional)
dashboard = None
if not args.no_dashboard:
    try:
        from ui.metrics import MetricsDashboard
        dashboard = MetricsDashboard()
        dashboard.start()
    except Exception as e:
        print(f"[Metrics] Dashboard disabled: {e}")


# ── Game states ───────────────────────────────────────────────────────────────
STATE_TITLE  = "title"
STATE_RACE   = "race"
STATE_PAUSE  = "pause"
STATE_LAP    = "lap_flash"


def main():
    pygame.init()
    pygame.font.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption(TITLE)
    clock  = pygame.time.Clock()

    # ── Core objects ──────────────────────────────────────────────────────────
    engine     = GameEngine()
    agent      = DQNAgent(difficulty=args.difficulty)
    trainer    = Trainer(agent)
    classifier = PlayerClassifier()
    hud        = HUD()

    # ── State machine ─────────────────────────────────────────────────────────
    game_state_name = STATE_TITLE
    tick            = 0
    paused          = False

    # Lap flash state
    lap_flash_timer = 0
    lap_flash_alpha = 0
    lap_flash_num   = 0

    # AI learning loop variables
    prev_ai_state   = engine.get_state()['ai_state_vec']
    ai_action       = 4   # no-op initially
    latest_reward   = 0.0
    player_style    = "balanced"

    # Metrics push counters
    _ep_reward_acc  = 0.0
    _metric_step    = 0

    print(f"\n{'='*52}")
    print(f"  Smart Racing Rival  |  difficulty: {args.difficulty}")
    print(f"  Device: {agent.device}")
    print(f"{'='*52}\n")

    running = True
    while running:
        dt = clock.tick(FPS)
        tick += 1

        # ── Event handling ────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_RETURN and game_state_name == STATE_TITLE:
                    game_state_name = STATE_RACE
                if event.key == pygame.K_p and game_state_name == STATE_RACE:
                    game_state_name = STATE_PAUSE
                elif event.key == pygame.K_p and game_state_name == STATE_PAUSE:
                    game_state_name = STATE_RACE

        # ── Title screen ──────────────────────────────────────────────────────
        if game_state_name == STATE_TITLE:
            screen.fill(C_BLACK)
            Overlay.draw_start(screen, tick)
            pygame.display.flip()
            continue

        # ── Pause ─────────────────────────────────────────────────────────────
        if game_state_name == STATE_PAUSE:
            engine.render(screen)
            Overlay.draw_pause(screen)
            pygame.display.flip()
            continue

        # ── Active race ───────────────────────────────────────────────────────

        # 1. Player input
        player_action = engine.process_input()
        engine.apply_player_action(player_action)

        # 2. AI selects action
        curr_ai_state = engine.get_state()['ai_state_vec']
        ai_action     = trainer.select_action(curr_ai_state)
        engine.apply_ai_action(ai_action)

        # 3. Step physics
        state = engine.step(ai_action)

        # 4. DQN learning step
        new_ai_state = state['ai_state_vec']
        latest_reward = trainer.tick(
            prev_ai_state, ai_action, state, new_ai_state, done=False)
        prev_ai_state = new_ai_state

        _ep_reward_acc += latest_reward
        _metric_step   += 1

        # Push metrics to dashboard
        if dashboard and _metric_step % 30 == 0:
            dashboard.push_epsilon(agent.epsilon)
            dashboard.set_laps(
                state['player_lap'], state['ai_lap'])

        if dashboard and agent.losses:
            dashboard.push_loss(agent.recent_avg_loss(20))

        # End of episode (player/AI lap) → push reward to dashboard
        if state['events'].get('player_lap') or state['events'].get('ai_lap'):
            if dashboard:
                dashboard.push_reward(_ep_reward_acc)
            _ep_reward_acc = 0.0
            trainer.reset_episode()

        # 5. Player style analysis
        classifier.update(state, player_action)
        player_style = classifier.classify()

        # 6. Adapt AI to player style (every 120 frames)
        if tick % 120 == 0:
            trainer.adapt_style(player_style)

        # 7. Lap flash notification
        if state['events'].get('player_lap'):
            lap_flash_timer = 120
            lap_flash_alpha = 255
            lap_flash_num   = state['player_lap']

        if lap_flash_timer > 0:
            lap_flash_timer -= 1
            lap_flash_alpha = max(0, int(lap_flash_timer / 120 * 255))

        # 8. Auto-save AI checkpoint every 1200 frames
        if tick % 1200 == 0:
            agent.save()

        # ── Rendering ─────────────────────────────────────────────────────────
        engine.render(screen)

        # HUD – pass nitro frames
        state['player_nitro'] = engine.player.nitro_frames
        hud.draw(screen, state, agent, player_style, latest_reward)

        # Lap flash
        if lap_flash_timer > 0:
            Overlay.draw_lap_flash(screen, lap_flash_num + 1, lap_flash_alpha)

        # Debug FPS (top-centre)
        fps_col = (100, 120, 160)
        try:
            fps_f = pygame.font.SysFont("consolas", 14)
            fps_t = fps_f.render(f"FPS {int(clock.get_fps())}  |  "
                                 f"steps {agent.steps:,}  |  "
                                 f"buf {len(agent.memory):,}", True, fps_col)
            screen.blit(fps_t, fps_t.get_rect(midtop=(SCREEN_W//2, 6)))
        except Exception:
            pass

        pygame.display.flip()

    # ── Shutdown ──────────────────────────────────────────────────────────────
    print("\n[Main] Saving AI checkpoint …")
    agent.save()
    if dashboard:
        dashboard.stop()
    pygame.quit()
    print("[Main] Goodbye!")
    sys.exit(0)


if __name__ == "__main__":
    main()
