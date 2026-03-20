from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .voltage import VoltageTrace


@dataclass
class VoltageObservations:
    t: NDArray[np.float64]
    V_clean: NDArray[np.float64]
    V_noisy: NDArray[np.float64]
    V_obs: NDArray[np.float64]
    obs_mask: NDArray[np.bool_]
    obs_indices: NDArray[np.int64]


def build_observation_mask(n_pts: int, obs_stride: int) -> NDArray[np.bool_]:
    if n_pts <= 0:
        raise ValueError("n_pts must be > 0.")
    if obs_stride < 1:
        raise ValueError("obs_stride must be >= 1.")

    mask = np.zeros(n_pts, dtype=bool)
    mask[::obs_stride] = True
    return mask


def add_voltage_noise(
    V_clean: NDArray[np.float64],
    noise_std: float,
    random_seed: int,
) -> NDArray[np.float64]:
    V_clean = np.asarray(V_clean, dtype=np.float64)

    if V_clean.ndim != 1:
        raise ValueError("V_clean must be a 1D array.")
    if noise_std < 0:
        raise ValueError("noise_std must be >= 0.")

    rng = np.random.default_rng(random_seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=V_clean.shape)
    return V_clean + noise


def build_voltage_observations(
    cfg: SimulationConfig,
    voltage_trace: VoltageTrace,
) -> VoltageObservations:
    t = np.asarray(voltage_trace.t, dtype=np.float64)
    V_clean = np.asarray(voltage_trace.V, dtype=np.float64)

    if t.ndim != 1:
        raise ValueError("voltage_trace.t must be a 1D array.")
    if V_clean.ndim != 1:
        raise ValueError("voltage_trace.V must be a 1D array.")
    if t.shape != V_clean.shape:
        raise ValueError("voltage_trace.t and voltage_trace.V must have the same shape.")

    V_noisy = add_voltage_noise(
        V_clean=V_clean,
        noise_std=cfg.observation.voltage_noise_std,
        random_seed=cfg.observation.random_seed,
    )

    obs_mask = build_observation_mask(
        n_pts=len(t),
        obs_stride=cfg.observation.obs_stride,
    )
    obs_indices = np.flatnonzero(obs_mask).astype(np.int64)

    # observed values only, NaN elsewhere
    V_obs = np.full_like(V_noisy, np.nan, dtype=np.float64)
    V_obs[obs_mask] = V_noisy[obs_mask]

    return VoltageObservations(
        t=t,
        V_clean=V_clean,
        V_noisy=V_noisy,
        V_obs=V_obs,
        obs_mask=obs_mask,
        obs_indices=obs_indices,
    )