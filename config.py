# config.py – Central configuration for Smart Racing Rival
# Modify these values to tune gameplay and AI behaviour.

# ── Window ────────────────────────────────────────────────────────────────────
SCREEN_W   = 1280
SCREEN_H   = 720
FPS        = 60
TITLE      = "Smart Racing Rival – Real-Time Learning AI"

# ── World / Track ─────────────────────────────────────────────────────────────
WORLD_W    = 2400          # width of the full scrollable world
WORLD_H    = 2000          # height of the full scrollable world
TRACK_WIDTH = 110          # half-width of the driveable lane (pixels)

# ── Car Physics ───────────────────────────────────────────────────────────────
MAX_SPEED       = 8.0      # pixels/frame at top speed
ACCELERATION    = 0.18
BRAKE_FORCE     = 0.30
FRICTION        = 0.96     # velocity multiplied every frame (< 1 = drag)
GRASS_FRICTION  = 0.80     # extra slow-down on grass
TURN_SPEED      = 3.2      # degrees/frame at max speed
NITRO_MULT      = 1.6      # speed multiplier when nitro is active
NITRO_DURATION  = 120      # frames

# ── Car Sizes ─────────────────────────────────────────────────────────────────
PLAYER_W   = 36
PLAYER_H   = 60
AI_W       = 36
AI_H       = 60

# ── AI / DQN ──────────────────────────────────────────────────────────────────
STATE_SIZE      = 12       # feature vector length
NUM_ACTIONS     = 5        # accelerate, brake, left, right, none
REPLAY_CAPACITY = 50_000
BATCH_SIZE      = 128
GAMMA           = 0.97     # discount factor
LR              = 3e-4     # learning rate
EPS_START       = 1.0
EPS_END         = 0.05
EPS_DECAY       = 0.9995
TARGET_UPDATE   = 500      # steps between target-net syncs
WARMUP_STEPS    = 500      # steps before training begins

# ── Rewards ───────────────────────────────────────────────────────────────────
R_ON_TRACK      =  2.0
R_SPEED_COEFF   =  0.1
R_OVERTAKE      =  10.0
R_CRASH         = -10.0
R_OFF_TRACK     = -5.0
R_SMOOTH        =  1.0
R_CHECKPOINT    =  15.0
R_LAP           =  50.0

# ── Lap / Checkpoint ──────────────────────────────────────────────────────────
NUM_CHECKPOINTS = 8

# ── Colours ───────────────────────────────────────────────────────────────────
C_BLACK        = (  0,   0,   0)
C_WHITE        = (255, 255, 255)
C_TRACK_DARK   = ( 40,  40,  45)
C_TRACK_LIGHT  = ( 55,  55,  62)
C_GRASS        = ( 34,  90,  34)
C_GRASS_DARK   = ( 20,  70,  20)
C_ROAD_LINE    = (220, 220,  80)
C_PLAYER       = ( 30, 144, 255)
C_AI           = (255,  60,  60)
C_HUD_BG       = (  8,  10,  18, 200)
C_ACCENT       = ( 90, 200, 255)
C_GREEN        = ( 50, 230,  50)
C_RED          = (255,  60,  60)
C_YELLOW       = (255, 210,  50)
C_ORANGE       = (255, 140,   0)
C_PURPLE       = (160,  80, 255)

# ── Behaviour Analysis ────────────────────────────────────────────────────────
BEHAVIOUR_WINDOW = 300     # frames to average over

# ── Difficulty ────────────────────────────────────────────────────────────────
DIFFICULTY = "medium"      # "easy" | "medium" | "hard"
DIFFICULTY_EPS = {"easy": 0.4, "medium": 0.15, "hard": 0.02}
