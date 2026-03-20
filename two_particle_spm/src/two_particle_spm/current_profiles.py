from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .grids import SimulationGrids


@dataclass
class CurrentProfile:
    """Current waveform defined on the simulation time grid."""
    t: NDArray[np.float64]
    I: NDArray[np.float64]


def build_rest_pulse_rest(cfg: SimulationConfig, grids: SimulationGrids) -> CurrentProfile:
    t = grids.time.t
    dt = grids.time.dt
    t_final = t[-1]

    I_mag = cfg.current.I_mag
    t_rest_1 = cfg.current.t_rest_1
    t_pulse = cfg.current.t_pulse
    t_rest_2 = cfg.current.t_rest_2
    charge_sign = cfg.current.charge_sign

    total_profile_time = t_rest_1 + t_pulse + t_rest_2
    if not np.isclose(total_profile_time, t_final):
        raise ValueError(
            f"Current-profile duration ({total_profile_time}) does not match "
            f"simulation horizon ({t_final})."
        )

    I = np.zeros_like(t, dtype=np.float64)

    pulse_start = int(round(t_rest_1 / dt))
    pulse_end = int(round((t_rest_1 + t_pulse) / dt))
    I[pulse_start:pulse_end] = I_mag * charge_sign

    return CurrentProfile(t=t, I=I)


def build_constant_current(cfg: SimulationConfig, grids: SimulationGrids) -> CurrentProfile:
    t = grids.time.t
    I = np.full_like(t, cfg.current.I_mag * cfg.current.charge_sign, dtype=np.float64)
    return CurrentProfile(t=t, I=I)


def build_multi_step(cfg: SimulationConfig, grids: SimulationGrids) -> CurrentProfile:
    t = grids.time.t
    t_final = t[-1]

    step_times = np.asarray(cfg.current.step_times, dtype=np.float64)
    step_currents = np.asarray(cfg.current.step_currents, dtype=np.float64)
    charge_sign = cfg.current.charge_sign

    if not np.isclose(step_times[-1], t_final):
        raise ValueError(
            f"Final step time ({step_times[-1]}) does not match simulation horizon ({t_final})."
        )

    I = np.zeros_like(t, dtype=np.float64)

    for k in range(len(step_currents)):
        t_start = step_times[k]
        t_end = step_times[k + 1]

        if k < len(step_currents) - 1:
            mask = (t >= t_start) & (t < t_end)
        else:
            mask = (t >= t_start) & (t <= t_end)

        I[mask] = charge_sign * step_currents[k]

    return CurrentProfile(t=t, I=I)


def build_current_profile(cfg: SimulationConfig, grids: SimulationGrids) -> CurrentProfile:
    profile_type = cfg.current.profile_type

    if profile_type == "rest_pulse_rest":
        return build_rest_pulse_rest(cfg, grids)

    if profile_type == "constant_current":
        return build_constant_current(cfg, grids)

    if profile_type == "multi_step":
        return build_multi_step(cfg, grids)

    raise ValueError(f"Unknown current profile type: {profile_type}")