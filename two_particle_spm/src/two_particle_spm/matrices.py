from dataclasses import dataclass
from numpy.typing import NDArray
import numpy as np

from .config import ParticleConfig, SimulationConfig
from .grids import RadialGrid, SimulationGrids


@dataclass
class ParticleMatrices:
    A: NDArray[np.float64]
    b_flux: NDArray[np.float64]
    M_lhs: NDArray[np.float64]
    M_rhs_base: NDArray[np.float64]


@dataclass
class SimulationMatrices:
    neg: ParticleMatrices
    pos: ParticleMatrices



def _centre_row_coeffs(D: float, dr: float) -> tuple[float, float]:

    c_0 = ((-6*D)/(dr**2))
    c_1 = ((6*D)/(dr**2))

    return (c_0, c_1)

def _interior_row_coeffs(D: float, dr: float, r_i: float) -> tuple[float, float, float]:
    
    c_i = ((-2*D)/(dr**2))
    c_i_minus_1 = (((D)/(dr**2))-((D)/((r_i)*(dr))))
    c_i_plus_1 = (((D)/(dr**2))+((D)/((r_i)*(dr))))
    
    return (c_i_minus_1, c_i, c_i_plus_1)

def _surface_row_coeffs(D: float, dr: float, r_surface: float) -> tuple[float, float, float]:
    c_im1 = 2*D / dr**2
    c_i   = -2*D / dr**2
    b     = -(2/dr + 2/r_surface)

    return (c_im1, c_i, b)    

def _assemble_A_and_b(p_cfg: ParticleConfig, p_grid: RadialGrid) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    D   = p_cfg.D
    dr  = p_grid.dr
    N   = p_grid.n_pts
    r_s = p_grid.r[p_grid.surface_idx]

    A = np.zeros((N, N))
    b = np.zeros(N)

    # Row 0: centre
    c0, c1 = _centre_row_coeffs(D, dr)
    A[0, 0] = c0
    A[0, 1] = c1

    # Rows 1 to N-2: interior
    for i in range(1, N - 1):
        r_i = p_grid.r[i]
        cm1, ci, cp1 = _interior_row_coeffs(D, dr, r_i)
        A[i, i-1] = cm1
        A[i, i]   = ci
        A[i, i+1] = cp1

    # Row N-1: surface
    cm1, ci, b_coeff = _surface_row_coeffs(D, dr, r_s)
    A[-1, -2] = cm1
    A[-1, -1] = ci
    b[-1]     = b_coeff

    return A, b
  

def _build_euler_matrices(A: NDArray, dt: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    
    N = A.shape[0]
    I = np.eye(N)

    M_lhs      = I - dt * A
    M_rhs_base = I

    return M_lhs, M_rhs_base

def build_particle_matrices(p_cfg: ParticleConfig, p_grid: RadialGrid, dt: float) -> ParticleMatrices:
    A, b_flux              = _assemble_A_and_b(p_cfg, p_grid)
    M_lhs, M_rhs_base      = _build_euler_matrices(A, dt)
    return ParticleMatrices(A=A, b_flux=b_flux, M_lhs=M_lhs, M_rhs_base=M_rhs_base)    

def build_all_matrices(cfg: SimulationConfig, grids: SimulationGrids) -> SimulationMatrices:
    neg = build_particle_matrices(cfg.model.neg, grids.neg, grids.time.dt)
    pos = build_particle_matrices(cfg.model.pos, grids.pos, grids.time.dt)
    return SimulationMatrices(neg=neg, pos=pos)