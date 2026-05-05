# Smart Racing Rival – Complete Project Walkthrough

## Architecture Overview

```mermaid
flowchart TD
    subgraph Game["🎮 Game Layer"]
        T["track.py\nCatmull-Rom spline circuit\nCheckpoints + rendering"]
        Ca["car.py\nArcade physics\n12-feature state vector"]
        Cam["camera.py\nSmooth-follow lerp"]
        Ph["physics.py\nLap/checkpoint/bounds"]
        E["engine.py\nGame loop + render pipeline\nMinimap + effects"]
    end

    subgraph AI["🧠 AI Layer"]
        M["model.py\nDueling DQN\n256→256→128 + heads"]
        RB["replay_buffer.py\n50k circular buffer"]
        DQ["dqn_agent.py\nDouble DQN\nEpsilon-greedy\nSave/Load"]
        RW["reward.py\nShaped rewards\n9 components"]
        TR["trainer.py\nPer-frame tick\norchestrator"]
    end

    subgraph Analysis["🧬 Analysis"]
        BH["behavior.py\nRolling window\nSpeed/collisions/steer"]
        CL["classifier.py\nAggressive/Defensive/Balanced"]
    end

    subgraph UI["📊 UI Layer"]
        HUD["hud.py\nSpeed gauge\nAI status\nSparkline"]
        OV["overlay.py\nTitle / Pause / Lap flash"]
        ME["metrics.py\nMatplotlib dashboard\nBackground thread"]
    end

    E --> T & Ca & Cam & Ph
    TR --> DQ --> M & RB & RW
    BH --> CL
    E --> HUD & OV
    DQ --> ME
```

## File-by-file Summary

| File | Role | Key Tech |
|------|------|----------|
| `config.py` | All tuneable constants | Plain Python dict/constants |
| `game/track.py` | Closed-loop circuit | Catmull-Rom splines, numpy nearest-point |
| `game/car.py` | Physics + sprite | Programmatic top-down sprite, arcade physics |
| `game/camera.py` | Viewport tracking | Linear interpolation (lerp) |
| `game/physics.py` | World helpers | Lap wrap detection, checkpoint, bounds |
| `game/engine.py` | Core loop | pygame render pipeline, minimap, effects |
| `ai/model.py` | Neural network | PyTorch Dueling DQN, orthogonal init |
| `ai/replay_buffer.py` | Memory | `collections.deque`, 50k capacity |
| `ai/reward.py` | Reward shaping | 9-component reward with progress delta |
| `ai/dqn_agent.py` | Learning agent | Double DQN, target net, save/load |
| `ai/trainer.py` | Frame orchestrator | Connects reward → agent per frame |
| `analysis/behavior.py` | Player tracking | Rolling-window speed/collision/steer |
| `analysis/classifier.py` | Style facade | Aggressive / Defensive / Balanced |
| `ui/hud.py` | In-game overlay | Circular gauge, glass panels, sparkline |
| `ui/overlay.py` | Full-screen screens | Title animation, pause, lap flash |
| `ui/metrics.py` | Live charts | Matplotlib FuncAnimation in daemon thread |
| `main.py` | Entry point | State machine, wires all modules |

## Running the Game

```powershell
cd "c:\Users\chand\Downloads\Car AI"

# Standard run (with matplotlib dashboard)
python main.py

# No dashboard (runs lighter)
python main.py --no-dashboard

# Hard difficulty AI
python main.py --difficulty hard
```

## Controls

| Key | Action |
|-----|--------|
| W / ↑ | Accelerate |
| S / ↓ | Brake |
| A / ← | Turn left |
| D / → | Turn right |
| SPACE | Nitro boost |
| P | Pause |
| ESC | Quit |

## AI Learning Details

### Reward Function (9 components)
| Component | Value |
|-----------|-------|
| On track | +2.0 / frame |
| Off track | −5.0 / frame |
| Speed bonus | +0.1 × (spd/max) × 10 |
| Progress delta | +30 × Δprogress |
| Checkpoint | +15 |
| Lap complete | +50 |
| Crash | −10 |
| Smooth driving | +0.1 |
| Centre proximity | +0.5 × (1 − dist/width) |

### Network Architecture
```
Input (12) → Linear(256) → LayerNorm → LeakyReLU
           → Linear(256) → LayerNorm → LeakyReLU  
           → Linear(128) → LayerNorm → LeakyReLU
                              ↓
              ┌─────────────────────────────┐
              │ Value Head    Advantage Head │
              │ Linear(64)    Linear(64)     │
              │ LeakyReLU     LeakyReLU      │
              │ Linear(1)     Linear(5)      │
              └─────────────────────────────┘
                Q(s,a) = V(s) + A(s,a) − mean(A)
```

### Key Hyperparameters
| Parameter | Value |
|-----------|-------|
| Replay capacity | 50,000 |
| Batch size | 128 |
| Gamma (discount) | 0.97 |
| Learning rate | 3e-4 |
| Epsilon start/end | 1.0 / 0.05 |
| Epsilon decay | 0.9995/step |
| Target net sync | every 500 steps |
| Warm-up steps | 500 |

## Player Style System

Every **60 frames** the BehaviorTracker re-computes:

```
aggro_score = 0.4 × avg_speed + 0.4 × collision_rate + 0.2 × steer_sharpness
```

| Score | Classification |
|-------|---------------|
| > 0.60 | Aggressive |
| < 0.35 | Defensive |
| else | Balanced |

The AI's `eps_min` floor shifts based on style so it behaves more competitively against defensive players and more exploratively against aggressive ones.

> [!TIP]
> The AI auto-saves to `ai_checkpoint.pth` every 20 seconds. On restart it loads the checkpoint and continues learning from where it left off.

> [!NOTE]
> The matplotlib dashboard runs in a daemon thread. If you close the game window the thread dies automatically. You can also run `--no-dashboard` for a lighter experience.
