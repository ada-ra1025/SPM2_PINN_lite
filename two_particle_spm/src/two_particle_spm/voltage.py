from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .surface import SurfaceStates
from .current_profiles import CurrentProfile


@dataclass
class VoltageTrace:
    """Clean terminal-voltage trace and its reduced-model components."""
    t: NDArray[np.float64]
    V: NDArray[np.float64]
    U_p_eq: NDArray[np.float64]
    U_n_eq: NDArray[np.float64]
    V_eq: NDArray[np.float64]
    V_ohmic: NDArray[np.float64]


def build_voltage_trace(
    cfg: SimulationConfig,
    surface_states: SurfaceStates,
    current_profile: CurrentProfile,
) -> VoltageTrace:
    """Build the clean terminal-voltage trace from surface states and current."""
    t = np.asarray(surface_states.neg.t, dtype=np.float64)
    t_pos = np.asarray(surface_states.pos.t, dtype=np.float64)
    t_I = np.asarray(current_profile.t, dtype=np.float64)

    theta_n_surf = np.asarray(surface_states.neg.theta_surf, dtype=np.float64)
    theta_p_surf = np.asarray(surface_states.pos.theta_surf, dtype=np.float64)
    I = np.asarray(current_profile.I, dtype=np.float64)

    if t.shape != t_pos.shape:
        raise ValueError("Negative and positive time axes do not match in shape.")
    if not np.allclose(t, t_pos):
        raise ValueError("Negative and positive time axes do not match in values.")
    if t.shape != t_I.shape:
        raise ValueError("Surface-state and current time axes do not match in shape.")
    if not np.allclose(t, t_I):
        raise ValueError("Surface-state and current time axes do not match in values.")

    if theta_n_surf.shape != theta_p_surf.shape or theta_n_surf.shape != I.shape:
        raise ValueError("theta_n_surf, theta_p_surf, and I must have the same shape.")

    U_n_eq = np.asarray(cfg.model.U_n(theta_n_surf), dtype=np.float64)
    U_p_eq = np.asarray(cfg.model.U_p(theta_p_surf), dtype=np.float64)

    V_eq = U_p_eq - U_n_eq
    V_ohmic = I * cfg.model.R_ohm
    V = V_eq - V_ohmic

    return VoltageTrace(
        t=t,
        V=V,
        U_p_eq=U_p_eq,
        U_n_eq=U_n_eq,
        V_eq=V_eq,
        V_ohmic=V_ohmic,
    )