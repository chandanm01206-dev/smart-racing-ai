# Smart Racing Rival – Setup & Run Guide

## Requirements

- Python 3.9+  (tested on 3.14.4)
- Windows / Linux / macOS

```powershell
pip install pygame-ce torch numpy matplotlib
```

## Project Structure

```
Car AI/
├── main.py              ← Entry point
├── config.py            ← All tuneable settings
├── requirements.txt
│
├── game/
│   ├── engine.py        ← Game loop, input, render pipeline
│   ├── car.py           ← Arcade physics + sprite rendering
│   ├── track.py         ← Catmull-Rom spline circuit
│   ├── camera.py        ← Smooth-follow camera
│   └── physics.py       ← Lap/checkpoint/boundary helpers
│
├── ai/
│   ├── model.py         ← Dueling DQN (PyTorch)
│   ├── dqn_agent.py     ← Agent: select/learn/save/load
│   ├── replay_buffer.py ← 50 000-capacity circular buffer
│   ├── reward.py        ← Shaped reward function
│   └── trainer.py       ← Per-frame training orchestrator
│
├── analysis/
│   ├── behavior.py      ← Rolling-window player tracker
│   └── classifier.py    ← Aggressive / Defensive / Balanced
│
└── ui/
    ├── hud.py           ← In-game HUD (speed, lap, AI status)
    ├── overlay.py       ← Title screen, pause, lap flash
    └── metrics.py       ← Matplotlib dashboard (background thread)
```

## Running

```powershell
cd "c:\Users\chand\Downloads\Car AI"
python main.py
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--difficulty easy` | medium | Lower epsilon floor (AI less random) |
| `--difficulty hard` | medium | Very low epsilon (AI exploits fast) |
| `--no-dashboard` | off | Disable matplotlib metrics window |

### Controls

| Key | Action |
|-----|--------|
| W / UP | Accelerate |
| S / DOWN | Brake |
| A / LEFT | Turn left |
| D / RIGHT | Turn right |
| SPACE | Nitro boost |
| P | Pause |
| ESC | Quit |

## How the AI Works

1. **State** – 12-element normalised vector: speed, track offset, heading error, opponent distance, lap progress, etc.
2. **Network** – Dueling DQN (256→256→128 shared + value/advantage heads).
3. **Training** – One gradient step per frame after 500 warm-up steps.
4. **Exploration** – Epsilon decays 1.0 → 0.05 at rate 0.9995/step.
5. **Target sync** – Hard copy every 500 steps (stable learning).
6. **Rewards** – On-track (+2), speed (+0.1×v), progress (+30×Δ), checkpoint (+15), lap (+50), crash (−10), off-track (−5).

The AI visibly improves within **3–5 minutes** of gameplay.

## Player Style Adaptation

Every 120 frames the **BehaviorTracker** classifies you as:

| Style | Criteria | AI Response |
|-------|----------|-------------|
| Aggressive | High speed + collisions + sharp turns | AI blocks defensively |
| Defensive | Low speed, smooth steering | AI pushes hard |
| Balanced | Middle ground | AI optimises racing line |

## Saving / Loading

The AI auto-saves to `ai_checkpoint.pth` every 20 seconds.  
On the next run it loads automatically and continues training from where it left off.
