from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig, ParticleConfig
from .solver import SimulationSolution, ParticleSolution


@dataclass
class ParticleSurfaceStates:
    """Surface concentration and stoichiometry history for one particle."""
    t: NDArray[np.float64]
    c_surf: NDArray[np.float64]
    theta_surf: NDArray[np.float64]


@dataclass
class SurfaceStates:
    """Surface states for both particles."""
    neg: ParticleSurfaceStates
    pos: ParticleSurfaceStates


def extract_particle_surface_states(
    p_cfg: ParticleConfig,
    p_sol: ParticleSolution,
) -> ParticleSurfaceStates:
    """Extract surface concentration and stoichiometry for one particle."""
    if p_sol.c.ndim != 2:
        raise ValueError("p_sol.c must be a 2D array of shape (N_t, N_r).")
    if p_sol.c.shape[0] != p_sol.t.shape[0]:
        raise ValueError("Time dimension of p_sol.c must match p_sol.t.")

    c_surf = np.asarray(p_sol.c[:, -1], dtype=np.float64)
    theta_surf = np.asarray(c_surf / p_cfg.c_max, dtype=np.float64)

    return ParticleSurfaceStates(
        t=p_sol.t,
        c_surf=c_surf,
        theta_surf=theta_surf,
    )


def extract_surface_states(
    cfg: SimulationConfig,
    sol: SimulationSolution,
) -> SurfaceStates:
    """Extract surface states for both negative and positive particles."""
    neg = extract_particle_surface_states(cfg.model.neg, sol.neg)
    pos = extract_particle_surface_states(cfg.model.pos, sol.pos)
    return SurfaceStates(neg=neg, pos=pos)