from dataclasses import dataclass
import json
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .grids import SimulationGrids
from .current_profiles import CurrentProfile
from .solver import SimulationSolution
from .surface import SurfaceStates
from .voltage import VoltageTrace
from .observe import VoltageObservations


@dataclass
class SimulationDataset:
    t: NDArray[np.float64]
    r_n: NDArray[np.float64]
    r_p: NDArray[np.float64]
    I: NDArray[np.float64]

    c_n: NDArray[np.float64]
    c_p: NDArray[np.float64]

    c_n_surf: NDArray[np.float64]
    c_p_surf: NDArray[np.float64]
    theta_n_surf: NDArray[np.float64]
    theta_p_surf: NDArray[np.float64]

    V_clean: NDArray[np.float64]
    V_noisy: NDArray[np.float64]
    V_obs: NDArray[np.float64]
    V_eq: NDArray[np.float64]
    V_ohmic: NDArray[np.float64]

    obs_mask: NDArray[np.bool_]
    obs_indices: NDArray[np.int64]


def _check_time_axis(
    t_ref: NDArray[np.float64],
    t_other: NDArray[np.float64],
    name: str,
) -> None:
    if t_ref.shape != t_other.shape:
        raise ValueError(f"{name} time axis shape does not match reference time axis.")
    if not np.allclose(t_ref, t_other):
        raise ValueError(f"{name} time axis values do not match reference time axis.")


def build_simulation_dataset(
    grids: SimulationGrids,
    current_profile: CurrentProfile,
    solution: SimulationSolution,
    surface_states: SurfaceStates,
    voltage_trace: VoltageTrace,
    observations: VoltageObservations,
) -> SimulationDataset:
    t = np.asarray(grids.time.t, dtype=np.float64)
    r_n = np.asarray(grids.neg.r, dtype=np.float64)
    r_p = np.asarray(grids.pos.r, dtype=np.float64)

    _check_time_axis(t, np.asarray(current_profile.t, dtype=np.float64), "current_profile")
    _check_time_axis(t, np.asarray(solution.neg.t, dtype=np.float64), "solution.neg")
    _check_time_axis(t, np.asarray(solution.pos.t, dtype=np.float64), "solution.pos")
    _check_time_axis(t, np.asarray(surface_states.neg.t, dtype=np.float64), "surface_states.neg")
    _check_time_axis(t, np.asarray(surface_states.pos.t, dtype=np.float64), "surface_states.pos")
    _check_time_axis(t, np.asarray(voltage_trace.t, dtype=np.float64), "voltage_trace")
    _check_time_axis(t, np.asarray(observations.t, dtype=np.float64), "observations")

    c_n = np.asarray(solution.neg.c, dtype=np.float64)
    c_p = np.asarray(solution.pos.c, dtype=np.float64)

    if c_n.ndim != 2 or c_n.shape != (t.shape[0], r_n.shape[0]):
        raise ValueError("solution.neg.c must have shape (len(t), len(r_n)).")
    if c_p.ndim != 2 or c_p.shape != (t.shape[0], r_p.shape[0]):
        raise ValueError("solution.pos.c must have shape (len(t), len(r_p)).")

    I = np.asarray(current_profile.I, dtype=np.float64)

    c_n_surf = np.asarray(surface_states.neg.c_surf, dtype=np.float64)
    c_p_surf = np.asarray(surface_states.pos.c_surf, dtype=np.float64)
    theta_n_surf = np.asarray(surface_states.neg.theta_surf, dtype=np.float64)
    theta_p_surf = np.asarray(surface_states.pos.theta_surf, dtype=np.float64)

    V_clean = np.asarray(observations.V_clean, dtype=np.float64)
    V_noisy = np.asarray(observations.V_noisy, dtype=np.float64)
    V_obs = np.asarray(observations.V_obs, dtype=np.float64)
    V_eq = np.asarray(voltage_trace.V_eq, dtype=np.float64)
    V_ohmic = np.asarray(voltage_trace.V_ohmic, dtype=np.float64)

    obs_mask = np.asarray(observations.obs_mask, dtype=bool)
    obs_indices = np.asarray(observations.obs_indices, dtype=np.int64)

    one_d_arrays = {
        "I": I,
        "c_n_surf": c_n_surf,
        "c_p_surf": c_p_surf,
        "theta_n_surf": theta_n_surf,
        "theta_p_surf": theta_p_surf,
        "V_clean": V_clean,
        "V_noisy": V_noisy,
        "V_obs": V_obs,
        "V_eq": V_eq,
        "V_ohmic": V_ohmic,
        "obs_mask": obs_mask,
    }

    for name, arr in one_d_arrays.items():
        if arr.shape != t.shape:
            raise ValueError(f"{name} must have shape {t.shape}.")

    return SimulationDataset(
        t=t,
        r_n=r_n,
        r_p=r_p,
        I=I,
        c_n=c_n,
        c_p=c_p,
        c_n_surf=c_n_surf,
        c_p_surf=c_p_surf,
        theta_n_surf=theta_n_surf,
        theta_p_surf=theta_p_surf,
        V_clean=V_clean,
        V_noisy=V_noisy,
        V_obs=V_obs,
        V_eq=V_eq,
        V_ohmic=V_ohmic,
        obs_mask=obs_mask,
        obs_indices=obs_indices,
    )


def dataset_to_dict(dataset: SimulationDataset) -> dict[str, NDArray]:
    return {
        "t": dataset.t,
        "r_n": dataset.r_n,
        "r_p": dataset.r_p,
        "I": dataset.I,
        "c_n": dataset.c_n,
        "c_p": dataset.c_p,
        "c_n_surf": dataset.c_n_surf,
        "c_p_surf": dataset.c_p_surf,
        "theta_n_surf": dataset.theta_n_surf,
        "theta_p_surf": dataset.theta_p_surf,
        "V_clean": dataset.V_clean,
        "V_noisy": dataset.V_noisy,
        "V_obs": dataset.V_obs,
        "V_eq": dataset.V_eq,
        "V_ohmic": dataset.V_ohmic,
        "obs_mask": dataset.obs_mask,
        "obs_indices": dataset.obs_indices,
    }


def _callable_name(fn: object) -> str:
    return getattr(fn, "__name__", type(fn).__name__)


def build_metadata_dict(cfg: SimulationConfig) -> dict:
    return {
        "model": {
            "neg": {
                "D": cfg.model.neg.D,
                "R": cfg.model.neg.R,
                "c_max": cfg.model.neg.c_max,
                "theta_0": cfg.model.neg.theta_0,
                "c_0": cfg.model.neg.c_0,
            },
            "pos": {
                "D": cfg.model.pos.D,
                "R": cfg.model.pos.R,
                "c_max": cfg.model.pos.c_max,
                "theta_0": cfg.model.pos.theta_0,
                "c_0": cfg.model.pos.c_0,
            },
            "R_ohm": cfg.model.R_ohm,
            "A_cell": cfg.model.A_cell,
            "L_n": cfg.model.L_n,
            "L_p": cfg.model.L_p,
            "eps_s_n": cfg.model.eps_s_n,
            "eps_s_p": cfg.model.eps_s_p,
            "F": cfg.model.F,
            "n_e_n": cfg.model.n_e_n,
            "n_e_p": cfg.model.n_e_p,
            "U_n_name": _callable_name(cfg.model.U_n),
            "U_p_name": _callable_name(cfg.model.U_p),
        },
        "grid": {
            "N_r_n": cfg.grid.N_r_n,
            "N_r_p": cfg.grid.N_r_p,
            "t_final": cfg.grid.t_final,
            "dt": cfg.grid.dt,
        },
        "current": {
            "profile_type": cfg.current.profile_type,
            "I_mag": cfg.current.I_mag,
            "t_rest_1": cfg.current.t_rest_1,
            "t_pulse": cfg.current.t_pulse,
            "t_rest_2": cfg.current.t_rest_2,
            "charge_sign": cfg.current.charge_sign,
        },
        "observation": {
            "voltage_noise_std": cfg.observation.voltage_noise_std,
            "obs_stride": cfg.observation.obs_stride,
            "random_seed": cfg.observation.random_seed,
        },
        "output": {
            "stem": cfg.output.stem,
            "save_format": cfg.output.save_format,
            "out_dir": str(cfg.output.out_dir),
            "data_path": str(cfg.output.data_path),
            "metadata_path": str(cfg.output.metadata_path),
            "metadata_suffix": cfg.output.metadata_suffix,
        },
    }


def save_dataset(cfg: SimulationConfig, dataset: SimulationDataset) -> None:
    cfg.output.out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(cfg.output.data_path, **dataset_to_dict(dataset))

    with open(cfg.output.metadata_path, "w", encoding="utf-8") as f:
        json.dump(build_metadata_dict(cfg), f, indent=2)