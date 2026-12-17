"""Analytical physics + trust-region quadratic controller (training-free anchor baseline).

Maintains all visited ``(rel_pos, log_sharpness)`` observations, fits a regularized
positive-definite 3D quadratic sharpness model (diagonal + optional cross-terms),
takes trust-region jumps to the predicted peak, and verifies local 6-neighborhood
optimality only when budget permits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RUN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN_ROOT / "src"))

from cv5_harness import FastSEMSimulator  # noqa: E402


def _fit_quad_peak(
    pts: np.ndarray,
    vals: np.ndarray,
    center: np.ndarray,
    max_step: float = 3.0,
) -> tuple[tuple[int, int, int] | None, np.ndarray]:
    """Fit S(p) ~ c + g^T (p - c) - 0.5 * sum_i h_i (p_i - c_i)^2 with h_i > 0.

    Returns (predicted_integer_peak, per_axis_curvature).
    """
    X = pts - center[None, :]  # (N, 3)
    # Separable quadratic basis: [1, dz, dx, dy, -0.5 dz^2, -0.5 dx^2, -0.5 dy^2]
    A = np.column_stack([
        np.ones(len(X)),
        X[:, 0], X[:, 1], X[:, 2],
        -0.5 * X[:, 0] ** 2, -0.5 * X[:, 1] ** 2, -0.5 * X[:, 2] ** 2,
    ])
    # Weight sharper / closer points higher (quadratic approx holds best near peak)
    v_rel = vals - vals.max()
    w = np.exp(np.clip(v_rel, -3.0, 0.0))
    sw = np.sqrt(w)
    Aw = A * sw[:, None]
    yw = vals * sw
    # Ridge regularization biased gently toward positive curvature
    reg = np.diag([1e-6, 1e-3, 1e-3, 1e-3, 0.02, 0.02, 0.02])
    prior = np.array([vals.max(), 0.0, 0.0, 0.0, 0.08, 0.08, 0.08])
    theta = np.linalg.solve(Aw.T @ Aw + reg, Aw.T @ yw + reg @ prior)
    g = theta[1:4]
    h = theta[4:7]
    step = np.zeros(3, dtype=np.float64)
    for ax in range(3):
        if h[ax] > 0.015:
            step[ax] = np.clip(g[ax] / h[ax], -max_step, max_step)
        elif abs(g[ax]) > 0.01:
            step[ax] = np.sign(g[ax]) * min(2.0, max_step)
    target = tuple(int(round(center[i] + step[i])) for i in range(3))
    return target, h


def make_bayes_quad_physics(
    *,
    sharpness_mode: str = "lmin_s2",
    verify_neighbors: bool = True,
    max_jump: int = 3,
):
    """Build an analytical physics quadratic trust-region controller."""

    def score(sim: FastSEMSimulator) -> float:
        if sharpness_mode == "lmin_s2":
            return float(np.log(max(float(sim.feat("repo")[0]), 1e-12)))
        # Multi-scale noise-aware log-lmin blend: s=2 primary + gentle s=1 and s=4 support
        p40 = sim.feat("phys40")
        return float(0.15 * p40[0] + 0.70 * p40[4] + 0.15 * p40[8])

    def ctrl(sim: FastSEMSimulator) -> None:
        visited: dict[tuple[int, int, int], float] = {}

        def record() -> tuple[tuple[int, int, int], float]:
            p = sim.rel_pos
            s = score(sim)
            visited[p] = s
            return p, s

        def best_point() -> tuple[tuple[int, int, int], float]:
            return max(visited.items(), key=lambda kv: kv[1])

        def go(target: tuple[int, int, int]) -> bool:
            """Move to target if budget allows; return False if we should stop now."""
            if target == sim.rel_pos:
                return True
            if sim.steps_remaining <= 0:
                return False
            # Reserve last step to return to best point if we aren't there!
            bp, _ = best_point()
            if sim.steps_remaining == 1 and target != bp:
                if sim.rel_pos != bp:
                    sim.move_to(*bp)
                return False
            done, _ = sim.move_to(*target)
            if done:
                return False
            record()
            return True

        record()

        # Phase 1: Smart adaptive coordinate + quadratic ascent
        # Order: Z first (largest blur), then X, then Y
        for _cycle in range(8):
            bp, bv = best_point()
            # Ensure we have at least one probe on each axis around best point
            progressed = False
            for axis in (0, 1, 2):
                bp, bv = best_point()
                if sim.steps_remaining <= 1:
                    break
                # Check if we already know both +/-1 neighbors along this axis
                p_pos = list(bp)
                p_pos[axis] += 1
                p_neg = list(bp)
                p_neg[axis] -= 1
                t_pos, t_neg = tuple(p_pos), tuple(p_neg)

                # If neither +/-1 is visited, probe +1 first; if better, jump with quadratic/coarse step!
                if t_pos not in visited and t_neg not in visited:
                    if not go(t_pos):
                        break
                    v_pos = visited.get(t_pos, -1e9)
                    if v_pos > bv:
                        progressed = True
                        # Moving +1 improved! Try jumping +2 from new best (i.e. +3 from old) or +1
                        p_jump = list(t_pos)
                        p_jump[axis] += 1
                        t_jump = tuple(p_jump)
                        if t_jump not in visited and sim.steps_remaining > 1:
                            if not go(t_jump):
                                break
                        continue
                    # +1 was worse -> try -1!
                    if t_neg not in visited and sim.steps_remaining > 1:
                        if not go(t_neg):
                            break
                        if visited.get(t_neg, -1e9) > bv:
                            progressed = True
                            p_jump = list(t_neg)
                            p_jump[axis] -= 1
                            t_jump = tuple(p_jump)
                            if t_jump not in visited and sim.steps_remaining > 1:
                                if not go(t_jump):
                                    break
                else:
                    # Try fitting 1D/3D quadratic over all visited points if >= 4 points
                    if len(visited) >= 4:
                        pts = np.array(list(visited.keys()), dtype=np.float64)
                        vals = np.array(list(visited.values()), dtype=np.float64)
                        pred, _ = _fit_quad_peak(pts, vals, np.asarray(bp, float), max_step=float(max_jump))
                        if pred is not None and pred not in visited and sim.steps_remaining > 1:
                            if not go(pred):
                                break
                            if visited.get(pred, -1e9) > bv:
                                progressed = True
                                continue
                    # Otherwise ensure the missing +/-1 neighbor of current best is checked
                    for cand in (t_pos, t_neg):
                        if cand not in visited and sim.steps_remaining > 1:
                            if not go(cand):
                                break
                            if visited.get(cand, -1e9) > bv:
                                progressed = True
                                break

            if sim.done or sim.steps_remaining <= 1:
                break

            # Try a joint 3D quadratic jump if we have enough samples
            bp, bv = best_point()
            if len(visited) >= 5:
                pts = np.array(list(visited.keys()), dtype=np.float64)
                vals = np.array(list(visited.values()), dtype=np.float64)
                pred, _ = _fit_quad_peak(pts, vals, np.asarray(bp, float), max_step=float(max_jump))
                if pred is not None and pred not in visited and sim.steps_remaining > 1:
                    if not go(pred):
                        break
                    if visited.get(pred, -1e9) > bv:
                        progressed = True

            # Check if all 6 neighbors of best_point are visited and strictly worse
            bp, bv = best_point()
            unvisited_nbs = []
            for axis in (0, 1, 2):
                for d in (-1, 1):
                    nb = list(bp)
                    nb[axis] += d
                    t = tuple(nb)
                    if t not in visited:
                        unvisited_nbs.append(t)
            if not progressed and (not verify_neighbors or not unvisited_nbs):
                break
            if not progressed and verify_neighbors:
                improved_nb = False
                for nb in unvisited_nbs:
                    if sim.steps_remaining <= 1:
                        break
                    if not go(nb):
                        break
                    if visited.get(nb, -1e9) > bv:
                        improved_nb = True
                        break
                if not improved_nb:
                    break

        if not sim.done:
            bp, _ = best_point()
            if sim.rel_pos != bp and sim.steps_remaining >= 1:
                sim.move_to(*bp)
            if not sim.done:
                sim.stop()

    return ctrl
