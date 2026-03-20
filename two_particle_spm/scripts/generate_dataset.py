from two_particle_spm.config import default_config, multistep_config
from two_particle_spm.grids import build_grids
from two_particle_spm.current_profiles import build_current_profile
from two_particle_spm.fluxes import build_fluxes
from two_particle_spm.matrices import build_all_matrices
from two_particle_spm.solver import solve_simulation
from two_particle_spm.surface import extract_surface_states
from two_particle_spm.voltage import build_voltage_trace
from two_particle_spm.observe import build_voltage_observations
from two_particle_spm.dataset import build_simulation_dataset, save_dataset

def main() -> None:
    cfg = multistep_config()   # or default_config()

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

    save_dataset(cfg, dataset)

    print(f"Saved dataset:  {cfg.output.data_path}")
    print(f"Saved metadata: {cfg.output.metadata_path}")


if __name__ == "__main__":
    main()