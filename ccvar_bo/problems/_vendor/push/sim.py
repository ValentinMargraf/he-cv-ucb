"""Deterministic headless wrapper around the vendored Box2D push simulator.

One open-loop push of two objects by two robots (Wang et al. 2018, 14-D). The
two objects' densities (masses) are exposed so they can carry the CVaR
environmental variable. (In this top-down, gravity-free sim the fixture-friction
coefficient and the friction-joint maxForce are both inert -- only density moves
the outcome -- so mass is the physical unobservable we vary.) Native-unit inputs;
returns the reward ``-(initial_dist - final_dist)`` (lower = worse push)."""
from __future__ import annotations

import numpy as np

from .push_utils import (
    b2WorldInterface,
    create_body,
    end_effector,
    make_base,
    run_simulation,
)

_SXY = (0.0, 2.0)
_SXY2 = (0.0, -2.0)
_GXY = np.array([4.0, 3.5])
_GXY2 = np.array([-4.0, 3.5])
_FIXTURE_FRICTION = 0.01  # inert in this top-down sim; kept at the original value


def rotate_goals(angle: float):
    """Rigidly rotate the goal pair (_GXY, _GXY2) about the origin by ``angle``
    (radians). Returns (goal1, goal2) as float ndarrays."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]], dtype=float)
    return R @ _GXY, R @ _GXY2


def simulate_push(params, density1: float, density2: float, seed: int = 0,
                  goal1=None, goal2=None, single: bool = False) -> float:
    """Run a single push. ``params`` is length-14 in native push units.

    density1 -> mass of object 1 (the rectangle); density2 -> object 2 (circle).
    goal1/goal2 default to the module goals (_GXY/_GXY2); pass rotated goals to
    change ONLY the reward readout (the physics does not depend on the goal).
    single=True makes object-2 and robot-2 collision-transparent (Box2D sensors)
    so object-1 cannot domino into object-2 and robot-1 cannot overlap it, and
    the reward is object-1-only (used for the single-robot pushing_lv problem).
    """
    p = [float(v) for v in params]
    rx, ry, xvel, yvel = p[0], p[1], p[2], p[3]
    simu_steps, init_angle = int(p[4] * 10), p[5]
    rx2, ry2, xvel2, yvel2 = p[6], p[7], p[8], p[9]
    simu_steps2, init_angle2 = int(p[10] * 10), p[11]
    rtor, rtor2 = p[12], p[13]

    # run_simulation adds N(0, 1e-6) jitter via the numpy global RNG; seed it
    # locally (and restore) so f(x, w) is reproducible without polluting callers.
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        world = b2WorldInterface(False)
        base = make_base(500, 500, world)
        body = create_body(base, world, "rectangle", (0.5, 0.5), _FIXTURE_FRICTION, density1, _SXY)
        body2 = create_body(base, world, "circle", 1, _FIXTURE_FRICTION, density2, _SXY2)
        robot = end_effector(world, (rx, ry), base, init_angle, "rectangle", (1, 0.3))
        robot2 = end_effector(world, (rx2, ry2), base, init_angle2, "rectangle", (1, 0.3))
        if single:
            # SINGLE-object push: make object-2 and robot-2 collision-transparent
            # (Box2D sensors) so they neither push nor are pushed. This prevents
            # object-1 from domino-ing into object-2 and robot-1 from overlapping
            # it, so f(x, w) is a faithful single-object push. Used by pushing_lv.
            for fix in body2.fixtures:
                fix.sensor = True
            for fix in robot2.hand.fixtures:
                fix.sensor = True
        ret1, ret2 = run_simulation(
            world, body, body2, robot, robot2,
            xvel, yvel, xvel2, yvel2, rtor, rtor2, simu_steps, simu_steps2,
        )
    finally:
        np.random.set_state(rng_state)

    g1 = _GXY if goal1 is None else np.asarray(goal1, dtype=float)
    if single:
        initial_dist = float(np.linalg.norm(g1 - np.array(_SXY)))
        d1 = float(np.linalg.norm(g1 - np.array(ret1)))
        return -(initial_dist - d1)
    g2 = _GXY2 if goal2 is None else np.asarray(goal2, dtype=float)
    initial_dist = float(np.linalg.norm(g1 - np.array(_SXY))
                         + np.linalg.norm(g2 - np.array(_SXY2)))
    d1 = float(np.linalg.norm(g1 - np.array(ret1)))
    d2 = float(np.linalg.norm(g2 - np.array(ret2)))
    return -(initial_dist - d1 - d2)
