from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .current_profiles import CurrentProfile


@dataclass
class FluxProfile:
    """Surface molar fluxes defined on the simulation time grid."""
    t: NDArray[np.float64]
    j_n: NDArray[np.float64]  # negative-particle surface flux [mol m^-2 s^-1]
    j_p: NDArray[np.float64]  # positive-particle surface flux [mol m^-2 s^-1]


def specific_area_n(cfg: SimulationConfig) -> float:
    """Negative-electrode specific interfacial area [m^-1]."""
    return 3.0 * cfg.model.eps_s_n / cfg.model.neg.R


def specific_area_p(cfg: SimulationConfig) -> float:
    """Positive-electrode specific interfacial area [m^-1]."""
    return 3.0 * cfg.model.eps_s_p / cfg.model.pos.R


def flux_scale_n(cfg: SimulationConfig) -> float:
    """Current-to-flux scale for the negative particle [mol m^-2 s^-1 A^-1]."""
    return 1.0 / (
        cfg.model.n_e_n
        * cfg.model.F
        * cfg.model.A_cell
        * cfg.model.L_n
        * specific_area_n(cfg)
    )


def flux_scale_p(cfg: SimulationConfig) -> float:
    """Current-to-flux scale for the positive particle [mol m^-2 s^-1 A^-1]."""
    return 1.0 / (
        cfg.model.n_e_p
        * cfg.model.F
        * cfg.model.A_cell
        * cfg.model.L_p
        * specific_area_p(cfg)
    )


def negative_flux_from_current(
    cfg: SimulationConfig,
    I: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Map terminal current to the negative-particle surface flux.

    Sign convention:
    +I = discharge

    Under discharge, lithium leaves the negative particle, so j_n is negative.
    """
    return flux_scale_n(cfg) * I


def positive_flux_from_current(
    cfg: SimulationConfig,
    I: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Map terminal current to the positive-particle surface flux.

    Sign convention:
    +I = discharge

    Under discharge, lithium enters the positive particle, so j_p is positive.
    """
    return -flux_scale_p(cfg) * I


def build_fluxes(cfg: SimulationConfig, profile: CurrentProfile) -> FluxProfile:
    """Build negative- and positive-particle surface flux trajectories."""
    t = np.asarray(profile.t, dtype=np.float64)
    I = np.asarray(profile.I, dtype=np.float64)

    if t.shape != I.shape:
        raise ValueError("CurrentProfile.t and CurrentProfile.I must have the same shape.")

    j_n = negative_flux_from_current(cfg, I)
    j_p = positive_flux_from_current(cfg, I)

    return FluxProfile(t=t, j_n=j_n, j_p=j_p)