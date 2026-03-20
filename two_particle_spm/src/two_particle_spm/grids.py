from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from .config import SimulationConfig

@dataclass
class RadialGrid:
    """Numerical grid for one spherical particle."""
    r: NDArray[np.float64]
    dr: float 
    n_pts: int
    #
    @property
    def centre_idx(self) -> int:
        return 0

    @property
    def surface_idx(self) -> int:
        return self.n_pts - 1

    @property
    def interior_slice(self) -> slice:
        return slice(self.centre_idx + 1, self.surface_idx)

@dataclass 
class TimeGrid:
    """Numerical time grid."""
    t:  NDArray[np.float64]
    dt: float
    n_pts: int


@dataclass 
class SimulationGrids:
    """Top level simulation numerical parameters"""
    neg: RadialGrid
    pos: RadialGrid
    time: TimeGrid


def build_radial_grid(R: float, N_r: int) -> RadialGrid:
    dr = R / (N_r - 1)
    r = np.linspace(0.0, R, N_r)
    return RadialGrid(r=r, dr=dr, n_pts=N_r)


def build_time_grid(t_final: float, dt: float) -> TimeGrid:
    n_steps = t_final / dt
    if not np.isclose(n_steps, round(n_steps)):
        raise ValueError(f"t_final={t_final} / dt={dt} is not a whole number of steps")
    n_pts = round(n_steps) + 1
    t = np.linspace(0.0, t_final, n_pts)
    return TimeGrid(t=t, dt=dt, n_pts=n_pts)


def build_grids(cfg: SimulationConfig) -> SimulationGrids:
    R_n = cfg.model.neg.R
    R_p = cfg.model.pos.R

    N_r_n = cfg.grid.N_r_n
    N_r_p = cfg.grid.N_r_p

    t_final = cfg.grid.t_final
    dt = cfg.grid.dt

    neg_grid = build_radial_grid(R_n, N_r_n)
    pos_grid = build_radial_grid(R_p, N_r_p)

    time_grid = build_time_grid(t_final, dt)

    return SimulationGrids(neg=neg_grid, pos=pos_grid, time=time_grid)