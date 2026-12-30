"""PushT physics, reachable evaluation pairs and per-command replay."""

import os

import cv2
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def make_simulator():
    from stable_worldmodel.envs.pusht import PushT

    cv2.setNumThreads(1)
    env = PushT()
    # Skip automatic rendering at every step. Capture only requested observations.
    env.render = lambda: None
    return env


def initialize():
    global env
    env = make_simulator()


def frame():
    return resize(type(env).render(env))


def resize(rgb):
    return cv2.resize(rgb, (48, 48), interpolation=cv2.INTER_AREA)


def random_walk(n, seed, dim=2, length=25):
    """Return correlated bounded commands, including pauses and changes of direction.

    A leaky integral only shapes the excitation signal. It uses no measurements.
    """
    rng = np.random.default_rng(seed)
    amplitude = rng.uniform(0.5, 1.5, (n, 1))
    # Resample a direction and strength over time. Keep integrated commands
    # from drifting indefinitely using a weak pull back toward zero.
    direction = np.zeros((n, dim))
    total = np.zeros_like(direction)
    u = np.empty((n, length, dim), np.float32)
    for i in range(length):
        change = (rng.random((n, 1)) < 0.25) | (i == 0)
        direction = np.where(
            change, rng.normal(0, 0.72, (n, dim)) * amplitude, direction
        )
        u[:, i] = (direction - total * 0.22 + rng.normal(0, 0.1, (n, dim))).clip(-1, 1)
        total += u[:, i]
    return u


def reset(env, start, goal, seed):
    # Both physics initialization steps must use the same noncontact start.
    # A random pre-reset can leave a residual impulse on the T.
    env.reset(seed=seed, options={"state": start, "goal_state": start})
    env._set_goal_state(goal)


def center(state):
    # Center of gravity in the physics engine, 45 units along the stem.
    angle = state[4]
    return state[2:4] + 45 * np.array([-np.sin(angle), np.cos(angle)])


def starting_scene(seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(20, 492, 2)
    c = rng.uniform(95, 417, 2)
    if np.linalg.norm(p - c) < 140:
        return
    a = rng.uniform(0, 2 * np.pi)
    start = np.r_[p, c - 45 * np.array([-np.sin(a), np.cos(a)]), a, 0.0, 0.0]

    reset(env, start, start, seed)
    if not np.allclose(env._get_obs(), start, rtol=0, atol=1e-6):
        return
    return start, c


def attempt(seed):
    scene = starting_scene(seed)
    if scene is None:
        return
    start, c = scene

    a = start[4]
    # Independent draws, never repeated attempts on a promising pose.
    u = random_walk(1, seed + 1000000, length=125)[0]
    for action in u:
        x = env.step(action)[0]["state"]
        if min(*x[:2], *(512 - x[:2])) < 15:
            return
    shift = np.linalg.norm(center(x) - c)
    angle = np.abs(np.arctan2(np.sin(x[4] - a), np.cos(x[4] - a)))
    if shift < 60 or angle < np.pi / 6 or np.max(np.abs(center(x) - 256)) > 171:
        return
    return seed, start, x, u


def scene(seed):
    result = attempt(int(seed))
    if result is None:
        raise ValueError(
            f"Rejected witness seed {seed}. Check the locked simulator version."
        )
    _, initial, goal, commands = result
    reset(env, initial, goal, 42)
    first = frame()
    for u in commands:
        obs, _, matched, *_ = env.step(u)
    np.testing.assert_allclose(obs["state"][:5], goal[:5], rtol=0, atol=1e-5)
    assert matched
    return np.stack([initial, goal]), np.stack([first, frame()])


def held(poses, goal, limit=20):
    """Joint position norm and wrapped angle, at arrival and through release."""
    if len(poses) < 6:
        raise ValueError("Expected the endpoint and five idle steps")
    d = np.asarray(poses)[-6:, :5] - np.asarray(goal)[:5]
    angle = np.abs(np.rad2deg(np.arctan2(np.sin(d[:, 4]), np.cos(d[:, 4]))))
    return bool(((np.linalg.norm(d[:, :4], axis=1) < limit) & (angle < limit)).all())


def replay(job):
    i, pair, commands, active = job
    start, goal = pair
    reset(env, start, goal, 42 + i % 128)
    u = commands[: active + 5]
    if (
        len(u) != active + 5
        or u[-5:].any()
        or not np.isfinite(u).all()
        or np.abs(u).max() > 1
    ):
        raise ValueError("Bad command sequence or missing idle period")
    poses = [env._get_obs()[:5].copy()]
    flags = []
    for action in u:
        obs, _, ok, *_ = env.step(action)
        poses.append(obs["state"][:5].copy())
        flags.append(ok)
    poses = np.stack(poses)
    success = held(poses, goal)
    assert success == all(flags[-6:])
    return poses, success
