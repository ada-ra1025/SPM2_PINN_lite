from two_particle_spm.config import default_config
from two_particle_spm.grids import build_grids
from two_particle_spm.current_profiles import build_current_profile
from two_particle_spm.fluxes import build_fluxes
from two_particle_spm.matrices import build_all_matrices
from two_particle_spm.solver import solve_simulation
from two_particle_spm.surface import extract_surface_states
from two_particle_spm.voltage import build_voltage_trace
from two_particle_spm.observe import build_voltage_observations
from two_particle_spm.dataset import build_simulation_dataset
from two_particle_spm.checks import (
    check_no_nan_inf,
    check_shape,
    check_time_alignment,
    check_concentration_bounds,
    check_1d,
    check_2d,
)


def main() -> None:
    cfg = default_config()

    grids = build_grids(cfg)
    current_profile = build_current_profile(cfg, grids)
    flux_profile = build_fluxes(cfg, current_profile)
    matrices = build_all_matrices(cfg, grids)

    solution = solve_simulation(
        cfg=cfg,
        grids=grids,
        matrices=matrices,
        flux_profile=flux_profile,
    )

    surface_states = extract_surface_states(cfg, solution)
    voltage_trace = build_voltage_trace(cfg, surface_states, current_profile)
    observations = build_voltage_observations(cfg, voltage_trace)

    dataset = build_simulation_dataset(
        grids=grids,
        current_profile=current_profile,
        solution=solution,
        surface_states=surface_states,
        voltage_trace=voltage_trace,
        observations=observations,
    )

    t = dataset.t
    r_n = dataset.r_n
    r_p = dataset.r_p

    check_1d(t, "t")
    check_1d(r_n, "r_n")
    check_1d(r_p, "r_p")
    check_1d(dataset.I, "I")
    check_1d(dataset.c_n_surf, "c_n_surf")
    check_1d(dataset.c_p_surf, "c_p_surf")
    check_1d(dataset.theta_n_surf, "theta_n_surf")
    check_1d(dataset.theta_p_surf, "theta_p_surf")
    check_1d(dataset.V_clean, "V_clean")
    check_1d(dataset.V_noisy, "V_noisy")
    check_1d(dataset.V_obs, "V_obs")
    check_1d(dataset.V_eq, "V_eq")
    check_1d(dataset.V_ohmic, "V_ohmic")

    check_2d(dataset.c_n, "c_n")
    check_2d(dataset.c_p, "c_p")

    check_shape(dataset.c_n, (len(t), len(r_n)), "c_n")
    check_shape(dataset.c_p, (len(t), len(r_p)), "c_p")
    check_shape(dataset.I, t.shape, "I")
    check_shape(dataset.c_n_surf, t.shape, "c_n_surf")
    check_shape(dataset.c_p_surf, t.shape, "c_p_surf")
    check_shape(dataset.theta_n_surf, t.shape, "theta_n_surf")
    check_shape(dataset.theta_p_surf, t.shape, "theta_p_surf")
    check_shape(dataset.V_clean, t.shape, "V_clean")
    check_shape(dataset.V_noisy, t.shape, "V_noisy")
    check_shape(dataset.V_obs, t.shape, "V_obs")
    check_shape(dataset.V_eq, t.shape, "V_eq")
    check_shape(dataset.V_ohmic, t.shape, "V_ohmic")
    check_shape(dataset.obs_mask, t.shape, "obs_mask")

    check_time_alignment(t, current_profile.t, "dataset.t", "current_profile.t")
    check_time_alignment(t, solution.neg.t, "dataset.t", "solution.neg.t")
    check_time_alignment(t, solution.pos.t, "dataset.t", "solution.pos.t")
    check_time_alignment(t, surface_states.neg.t, "dataset.t", "surface_states.neg.t")
    check_time_alignment(t, surface_states.pos.t, "dataset.t", "surface_states.pos.t")
    check_time_alignment(t, voltage_trace.t, "dataset.t", "voltage_trace.t")
    check_time_alignment(t, observations.t, "dataset.t", "observations.t")

    check_no_nan_inf(dataset.I, "I")
    check_no_nan_inf(dataset.c_n, "c_n")
    check_no_nan_inf(dataset.c_p, "c_p")
    check_no_nan_inf(dataset.c_n_surf, "c_n_surf")
    check_no_nan_inf(dataset.c_p_surf, "c_p_surf")
    check_no_nan_inf(dataset.theta_n_surf, "theta_n_surf")
    check_no_nan_inf(dataset.theta_p_surf, "theta_p_surf")
    check_no_nan_inf(dataset.V_clean, "V_clean")
    check_no_nan_inf(dataset.V_noisy, "V_noisy")
    check_no_nan_inf(dataset.V_eq, "V_eq")
    check_no_nan_inf(dataset.V_ohmic, "V_ohmic")

    check_concentration_bounds(dataset.c_n, "c_n", lower=0.0, upper=cfg.model.neg.c_max)
    check_concentration_bounds(dataset.c_p, "c_p", lower=0.0, upper=cfg.model.pos.c_max)
    check_concentration_bounds(dataset.c_n_surf, "c_n_surf", lower=0.0, upper=cfg.model.neg.c_max)
    check_concentration_bounds(dataset.c_p_surf, "c_p_surf", lower=0.0, upper=cfg.model.pos.c_max)

    if dataset.obs_indices.shape[0] != int(dataset.obs_mask.sum()):
        raise ValueError("obs_indices count does not match obs_mask sum.")

    print("Smoke test passed.")
    print(f"t shape: {dataset.t.shape}")
    print(f"r_n shape: {dataset.r_n.shape}")
    print(f"r_p shape: {dataset.r_p.shape}")
    print(f"c_n shape: {dataset.c_n.shape}")
    print(f"c_p shape: {dataset.c_p.shape}")
    print(f"observed points: {dataset.obs_indices.shape[0]}")
    print(f"V_clean min/max: {dataset.V_clean.min():.6f}, {dataset.V_clean.max():.6f}")
    print(f"V_noisy min/max: {dataset.V_noisy.min():.6f}, {dataset.V_noisy.max():.6f}")
    print(f"c_n min/max: {dataset.c_n.min():.6f}, {dataset.c_n.max():.6f}")
    print(f"c_p min/max: {dataset.c_p.min():.6f}, {dataset.c_p.max():.6f}")


if __name__ == "__main__":
    main()