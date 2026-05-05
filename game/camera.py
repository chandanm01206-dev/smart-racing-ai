"""
camera.py – Smooth-follow camera for a 2D top-down world.

The camera tracks a target (the player car) and applies lerp-based
smoothing so the world scrolls naturally without jerky motion.

Usage:
    cam = Camera(screen_w, screen_h, world_w, world_h)
    cam.follow(target_x, target_y)
    cam.apply(world_x, world_y) → (screen_x, screen_y)
    cam.offset  → (cam_x, cam_y)  # subtract from world pos for screen pos
"""


class Camera:
    """
    Smooth-follow camera that keeps the target centred on screen.
    The offset is the world-coordinate of the screen's top-left corner.
    """

    LERP_SPEED = 0.12     # 0 = never moves, 1 = instant snap

    def __init__(self, screen_w: int, screen_h: int,
                 world_w: int, world_h: int):
        self.sw = screen_w
        self.sh = screen_h
        self.ww = world_w
        self.wh = world_h

        # Camera offset = top-left corner of the viewport in world space
        self.x: float = 0.0
        self.y: float = 0.0

    def follow(self, target_x: float, target_y: float):
        """Lerp the camera towards the target (called each frame)."""
        # Desired position: target centred on screen
        desired_x = target_x - self.sw / 2
        desired_y = target_y - self.sh / 2

        # Clamp to world bounds
        desired_x = max(0.0, min(desired_x, self.ww - self.sw))
        desired_y = max(0.0, min(desired_y, self.wh - self.sh))

        # Smooth interpolation
        self.x += (desired_x - self.x) * self.LERP_SPEED
        self.y += (desired_y - self.y) * self.LERP_SPEED

    @property
    def offset(self) -> tuple[float, float]:
        return (self.x, self.y)

    def world_to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        return (int(wx - self.x), int(wy - self.y))

    def screen_to_world(self, sx: int, sy: int) -> tuple[float, float]:
        return (sx + self.x, sy + self.y)

    def is_visible(self, wx: float, wy: float,
                   margin: int = 64) -> bool:
        """Check if a world point is within the visible viewport."""
        sx, sy = self.world_to_screen(wx, wy)
        return (-margin <= sx <= self.sw + margin and
                -margin <= sy <= self.sh + margin)
