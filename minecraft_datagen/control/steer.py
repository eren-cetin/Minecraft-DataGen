"""Waypoint steering with glances, from the same four actions the hop policy uses.

``SteerPolicy`` walks the agent along a list of recorded positions -- a previous leg's
pose track, forwards or in reverse -- by hopping forward and turning ``turn_deg`` whenever
the bearing to the next waypoint drifts past ``tol_deg``. It is a decision rule on the
agent's own ``(x, z, yaw)``, so the same object drives the live env tick by tick and a
kinematic stand-in of it when a trajectory design is scored before anything is collected.

Every ``glance_every`` frames it turns ``k`` ticks one way, holds a few noops, and turns
back, so the same place is seen from a different angle. Every frame is still one of
``noop | forward | left | right`` with jump held on the moving ones, exactly like the walk.

Minecraft yaw: 0 faces +z, a left turn decreases yaw, heading = (-sin yaw, cos yaw).
"""

import math

import numpy as np

from .policy import DRIVE_IDS, env_action


def wrap_deg(a):
    """Wrap degrees to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def bearing_deg(x, z, tx, tz):
    """The yaw that faces from ``(x, z)`` toward ``(tx, tz)``."""
    return math.degrees(math.atan2(-(tx - x), tz - z))


class SteerPolicy:
    """Follow ``waypoints`` ((N, 2) world x/z) with periodic glances.

    Args:
        waypoints: Positions to pass through, in order.
        rng: ``numpy.random.Generator`` for the glance direction.
        turn_deg: Yaw per turn action.
        tol_deg: Bearing error that triggers a turn instead of a hop.
        reach: A waypoint counts as reached inside this radius, in blocks.
        lookahead: Steer toward this many waypoints past the nearest unreached one, so the
            20-degree quantisation cuts corners smoothly instead of zig-zagging.
        glance_every: Frames between glances; 0 disables them.
        glance_turns: ``(lo, hi)`` inclusive range of turn ticks per glance side.
        glance_hold: Noop frames at the rotated heading.
    """

    def __init__(
        self,
        waypoints,
        rng,
        turn_deg=20.0,
        tol_deg=10.0,
        reach=1.0,
        lookahead=2,
        glance_every=15,
        glance_turns=(2, 3),
        glance_hold=2,
    ):
        self.wp = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
        self.rng = rng
        self.turn_deg = float(turn_deg)
        self.tol = float(tol_deg)
        self.reach = float(reach)
        self.lookahead = int(lookahead)
        self.glance_every = int(glance_every)
        self.glance_turns = (int(glance_turns[0]), int(glance_turns[1]))
        self.glance_hold = int(glance_hold)
        self.i = 0  # nearest unreached waypoint
        self.t = 0  # frames emitted
        self.queue = []  # pending glance actions
        self.n_glances = 0
        # (first frame index within this leg, turn ticks, +1 right / -1 left) per glance, so a
        # consumer can bucket frames by how far off the path they were looking.
        self.glances = []

    @property
    def done(self):
        """True once every waypoint has been reached or passed."""
        return self.i >= len(self.wp)

    def _advance(self, x, z):
        """Consume every waypoint within reach of, or already behind, the agent."""
        while self.i < len(self.wp):
            d = self.wp[self.i] - (x, z)
            if np.hypot(*d) < self.reach:
                self.i += 1
                continue
            # Behind: the next waypoint is closer than this one, and this one is not ahead.
            if self.i + 1 < len(self.wp):
                nxt = self.wp[self.i + 1] - (x, z)
                seg = self.wp[self.i + 1] - self.wp[self.i]
                if np.hypot(*nxt) < np.hypot(*d) and float(d @ seg) < 0:
                    self.i += 1
                    continue
            break

    def _glance(self):
        k = int(self.rng.integers(self.glance_turns[0], self.glance_turns[1] + 1))
        side, back = ("left", "right") if self.rng.random() < 0.5 else ("right", "left")
        self.n_glances += 1
        self.glances.append((self.t - 1, k, 1 if side == "right" else -1))
        return [side] * k + ["noop"] * self.glance_hold + [back] * k

    def sample(self, pose):
        """The ``(action_dict, action_id)`` for this tick given the agent's raw pose."""
        x, z, yaw = float(pose[0]), float(pose[2]), float(pose[3])
        self.t += 1
        if not self.queue and self.glance_every > 0 and self.t % self.glance_every == 0:
            self.queue = self._glance()
        if self.queue:
            name = self.queue.pop(0)
        else:
            self._advance(x, z)
            if self.done:
                name = "noop"
            else:
                j = min(self.i + self.lookahead, len(self.wp) - 1)
                err = wrap_deg(bearing_deg(x, z, *self.wp[j]) - yaw)
                if abs(err) <= self.tol:
                    name = "forward"
                else:
                    name = "left" if err < 0 else "right"
        return env_action(name, self.turn_deg, jump=name != "noop"), DRIVE_IDS[name]


def spin_actions(turn_deg=20.0, sign=1):
    """The turn actions of a 180-degree spin in place, ``sign`` -1 = left, +1 = right."""
    n = int(round(180.0 / turn_deg))
    if abs(n * turn_deg - 180.0) > 1e-6:
        raise ValueError(f"turn_deg={turn_deg} does not divide 180")
    name = "right" if sign > 0 else "left"
    return [(env_action(name, turn_deg, jump=True), DRIVE_IDS[name]) for _ in range(n)]
