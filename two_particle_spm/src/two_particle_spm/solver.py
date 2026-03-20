from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig, ParticleConfig
from .grids import RadialGrid, SimulationGrids
from .matrices import ParticleMatrices, SimulationMatrices
from .fluxes import FluxProfile


@dataclass
class ParticleSolution:
    t: NDArray[np.float64]
    r: NDArray[np.float64]
    c: NDArray[np.float64]


@dataclass
class SimulationSolution:
    neg: ParticleSolution
    pos: ParticleSolution


def _build_initial_state(p_cfg: ParticleConfig, p_grid: RadialGrid) -> NDArray[np.float64]:
    return np.ones(p_grid.n_pts) * p_cfg.c_0


def _step_particle(c_prev: NDArray, p_mat: ParticleMatrices, j_next: float, dt: float) -> NDArray[np.float64]:
    rhs    = p_mat.M_rhs_base @ c_prev + dt * p_mat.b_flux * j_next
    c_next = np.linalg.solve(p_mat.M_lhs, rhs)
    return c_next


def solve_particle(
    p_cfg: ParticleConfig,
    p_grid: RadialGrid,
    p_mat: ParticleMatrices,
    j_t: NDArray[np.float64],
    t: NDArray[np.float64],
    dt: float,
) -> ParticleSolution:

    if j_t.shape != t.shape:
        raise ValueError("j_t and t must have the same shape.")

    N_t = len(t)
    N_r = p_grid.n_pts

    c_hist      = np.zeros((N_t, N_r))
    c_hist[0,:] = _build_initial_state(p_cfg, p_grid)

    for n in range(N_t - 1):
        j_next      = j_t[n + 1]
        c_hist[n + 1, :] = _step_particle(c_hist[n, :], p_mat, j_next, dt)

    return ParticleSolution(t=t, r=p_grid.r, c=c_hist)

def solve_simulation(
    cfg: SimulationConfig,
    grids: SimulationGrids,
    matrices: SimulationMatrices,
    flux_profile: FluxProfile,
) -> SimulationSolution:

    dt = grids.time.dt
    t  = grids.time.t

    neg = solve_particle(cfg.model.neg, grids.neg, matrices.neg, flux_profile.j_n, t, dt)
    pos = solve_particle(cfg.model.pos, grids.pos, matrices.pos, flux_profile.j_p, t, dt)

    return SimulationSolution(neg=neg, pos=pos)