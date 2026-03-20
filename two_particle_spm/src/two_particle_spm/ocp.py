import numpy as np
from numpy.typing import NDArray
from pathlib import Path

StoichInput = float | NDArray[np.float64]
OCPOutput = float | NDArray[np.float64]

_data = np.load(Path(__file__).with_name("ocp_data.npz"))

theta_n_grid = _data["theta_n"]
U_n_grid = _data["U_n"]
theta_p_grid = _data["theta_p"]
U_p_grid = _data["U_p"]


def _interp_ocp(
    theta: StoichInput,
    theta_grid: NDArray[np.float64],
    U_grid: NDArray[np.float64],
) -> OCPOutput:
    theta_arr = np.asarray(theta, dtype=np.float64)
    theta_clip = np.clip(theta_arr, theta_grid[0], theta_grid[-1])
    U = np.interp(theta_clip, theta_grid, U_grid)

    if np.isscalar(theta):
        return float(U)
    return U


def chen2020_U_n(theta: StoichInput) -> OCPOutput:
    return _interp_ocp(theta, theta_n_grid, U_n_grid)


def chen2020_U_p(theta: StoichInput) -> OCPOutput:
    return _interp_ocp(theta, theta_p_grid, U_p_grid)