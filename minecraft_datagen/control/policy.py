"""The forward-leg action streams, each made seedable per episode.

:class:`HopPolicy` is a port of ``external/collect-minecraft/collect.py``'s
``SimpleAgent``: every action holds jump, the agent hops forward with probability
``prob_forward`` and otherwise turns +-``turn_deg`` in place, resampling every
``action_repeat`` frames and capping forward runs at ``max_consec_fwd``. The only change
is an explicit ``rng`` so episode ``i`` replays the same action stream for a given seed.

:class:`LoopWalkPolicy` is the second stream: the LoopCraft bundle walk, ported from
``external/loopcraft-datagen/source/agent.py`` under the same seeding rule. Both expose
``sample()``, so ``rollout.episode`` drives either through one interface.
"""

import numpy as np

# Discrete action ids follow the TECO npz convention: 0=init, 1=forward, 2=left, 3=right.
N_ACTIONS = 4

_NAMES = ("forward", "left", "right")


def env_action(name, turn_deg=20.0, jump=True):
    """The MineRL action dict for one discrete action name (``forward|left|right|noop``)."""
    camera = {"forward": 0.0, "left": -turn_deg, "right": +turn_deg, "noop": 0.0}[name]
    return {
        "forward": np.array(1 if name == "forward" else 0),
        "jump": np.array(1 if jump and name != "noop" else 0),
        "camera": np.array([0.0, camera], dtype=np.float32),
    }


# What a hand-driven key maps to. Same ids the policy emits, so a driven episode is
# indistinguishable from a generated one in the shard.
# ``left``/``right`` are camera yaw deltas, not Malmo's strafe keys: the stored 4-wide one-hot
# has no id for strafing or walking backwards.
DRIVE_IDS = {"noop": 0, "forward": 1, "left": 2, "right": 3}


def drive_action(name, turn_deg=20.0, jump=True):
    """The ``(action, id)`` pair for one hand-driven key.

    Mirrors :meth:`HopPolicy.sample`'s return so both drive
    :func:`minecraft_datagen.rollout.episode.step_episode` through the same interface.

    Args:
        name: One of ``DRIVE_IDS``.
        turn_deg: Degrees of yaw per turn action.
        jump: Hold jump, as every non-noop TECO action does.

    Returns:
        ``(action_dict, action_id)``.

    Raises:
        ValueError: If ``name`` is not a drivable action.
    """
    if name not in DRIVE_IDS:
        raise ValueError(f"{name!r} is not drivable; expected one of {sorted(DRIVE_IDS)}")

    return env_action(name, turn_deg, jump), DRIVE_IDS[name]


class HopPolicy:
    """Sample the TECO random-hop action stream.

    Args:
        rng: ``numpy.random.Generator`` owning all randomness of the stream.
        prob_forward: Probability of the forward action at each resample.
        action_repeat: Frames an action is held before resampling.
        max_consec_fwd: Forward-frame run length that forces a turn.
        turn_deg: Camera yaw delta per turn frame (degrees).
    """

    def __init__(self, rng, prob_forward=0.9, action_repeat=5, max_consec_fwd=50, turn_deg=20.0):
        self.rng = rng
        self.prob_forward = prob_forward
        self.action_repeat = action_repeat
        self.max_consec_fwd = max_consec_fwd
        self.turn_deg = turn_deg
        self.n_fwd = 0
        self.counter = 0
        self.name = None

    def sample(self):
        """Return ``(action_dict, action_id)`` for the next frame."""
        p_fwd = 0.0 if self.n_fwd >= self.max_consec_fwd else self.prob_forward
        if self.name is None or self.counter % self.action_repeat == 0:
            p_turn = (1.0 - p_fwd) / 2.0
            self.name = self.rng.choice(_NAMES, p=[p_fwd, p_turn, p_turn])

        self.n_fwd = self.n_fwd + 1 if self.name == "forward" else 0
        self.counter += 1
        return env_action(self.name, self.turn_deg), _NAMES.index(self.name) + 1


class LoopWalkPolicy:
    """Sample the LoopCraft bundle walk.

    Port of ``external/loopcraft-datagen/source/agent.py``'s ``random_walk``, with its
    module-level ``np.random`` calls replaced by an injected generator so episode ``i``
    replays the same stream for a given seed. Each bundle draws a turn count, a forward
    count and one direction, shuffles those units together behind a leading forward, and
    holds every unit for ``action_repeat`` frames.

    Unlike :class:`HopPolicy` this never emits a noop, so a leg driven by it carries only
    ids 1-3.

    Args:
        rng: ``numpy.random.Generator`` owning all randomness of the stream.
        action_repeat: Frames each bundle unit is held.
        turn_deg: Camera yaw delta per turn frame (degrees).
    """

    # A turn unit is action_repeat frames of turn_deg, so at the LoopCraft defaults one
    # unit is a 90-degree turn and a bundle turns 90 to 360 degrees in a single direction.
    _TURNS = (1, 2, 3, 4)
    _TURN_P = (0.1, 0.3, 0.1, 0.5)

    def __init__(self, rng, action_repeat=9, turn_deg=10.0):
        self.rng = rng
        self.action_repeat = int(action_repeat)
        self.turn_deg = float(turn_deg)
        self.queue = []

    def _bundle(self):
        """One bundle of unit names: a leading forward, then shuffled forwards and turns."""
        n_turn = int(self.rng.choice(self._TURNS, p=self._TURN_P))
        n_fwd = int(self.rng.integers(n_turn, 3 * n_turn))
        turn = "left" if self.rng.random() < 0.5 else "right"
        units = ["forward"] * n_fwd + [turn] * n_turn
        self.rng.shuffle(units)
        return ["forward"] + units

    def sample(self):
        """Return ``(action_dict, action_id)`` for the next frame."""
        if not self.queue:
            self.queue = [n for unit in self._bundle() for n in [unit] * self.action_repeat]

        name = self.queue.pop(0)
        return env_action(name, self.turn_deg), _NAMES.index(name) + 1


def _turtle(names, turn_deg):
    """Planar positions of a planned walk under LoopCraft's turtle model.

    One unit of distance per forward frame and ``turn_deg`` of heading per turn frame, from
    the origin facing +y; ``len(names) + 1`` points, the first being the origin.
    """
    pos = np.zeros((len(names) + 1, 2))
    heading = 0.0
    for i, name in enumerate(names):
        heading += {"forward": 0.0, "left": -turn_deg, "right": turn_deg}[name]
        pos[i + 1] = pos[i]
        if name == "forward":
            r = np.deg2rad(heading)
            pos[i + 1] += (np.sin(r), np.cos(r))

    return pos


def _chamfer(a, b):
    """Bidirectional chamfer distance between two planar point sets."""
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(d.min(1).mean() + d.min(0).mean())


class LowChamferPolicy(LoopWalkPolicy):
    """Replay a LoopCraft test-split plan: the bundle walk, chosen for looping back.

    Port of ``external/loopcraft-datagen`` ``agent.py``'s ``make_low_chamfer_trajectory``,
    with a ``window`` argument. Plans ``num_samples`` whole walks up front, turtle-simulates
    each, scores how closely its
    positions over frames ``[cutoff, window)`` revisit those of frames ``[0, cutoff)`` (the
    bidirectional chamfer distance), keeps the ``top_p`` lowest and replays one of them,
    chosen at random. The first planned action is dropped: it belongs to frame 0, which here
    is the settled spawn view rather than the view after one forward step.

    Args:
        rng: ``numpy.random.Generator`` owning all randomness of the stream.
        n_frames: Frames of the walk, plan included; the leg the plan is for.
        action_repeat: Frames each bundle unit is held.
        turn_deg: Camera yaw delta per turn frame (degrees).
        cutoff: First scored frame of the tail; the context/generation split.
        window: One past the last scored frame; None scores the whole tail.
        top_p: Fraction of the lowest-scoring plans one is drawn from.
        num_samples: Plans scored.
    """

    def __init__(
        self,
        rng,
        n_frames,
        action_repeat=9,
        turn_deg=10.0,
        cutoff=256,
        window=None,
        top_p=0.1,
        num_samples=100,
    ):
        super().__init__(rng, action_repeat, turn_deg)
        plans = [self._walk(int(n_frames)) for _ in range(int(num_samples))]
        scores = []
        for plan in plans:
            pos = _turtle(plan, self.turn_deg)
            scores.append(_chamfer(pos[:cutoff], pos[cutoff:window]))

        keep = max(1, int(np.ceil(float(top_p) * len(plans))))
        chosen = int(self.rng.choice(np.argsort(scores)[:keep]))
        self.plan = plans[chosen]
        self.chamfer = scores[chosen]
        self.queue = list(self.plan[1:])

    def _walk(self, n_frames):
        """A planned walk of ``n_frames`` unit names, bundle after bundle."""
        names = []
        while len(names) < n_frames:
            names += [n for unit in self._bundle() for n in [unit] * self.action_repeat]

        return names[:n_frames]


def mirror_action_ids(ids, lead=0):
    """Time-reverse a forward action-id track for the return leg.

    Reversing a trajectory maps each forward transition to the opposite one: the
    hop stays a hop, but a left yaw delta becomes a right one. ``ids[t]`` is the
    action that produced frame ``t``, so the reversed track is the mirrored ids in
    reverse transition order, with a fresh leading slot.

    Args:
        ids: The forward leg's action-id track.
        lead: Id for the return leg's first frame, which the teleport arrival produced
            rather than any action. 0 (init) by default; a dataset whose action vocabulary
            has no noop passes 1 so the id never appears.

    Returns:
        The mirrored, reversed id track, same length as ``ids``.
    """
    swap = {0: 0, 1: 1, 2: 3, 3: 2}
    rev = [swap[int(a)] for a in ids[1:][::-1]]
    return np.array([lead] + rev, dtype=np.int64)
