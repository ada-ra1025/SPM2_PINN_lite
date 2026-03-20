from dataclasses import dataclass
from typing import Callable, Literal
from pathlib import Path
from .ocp import chen2020_U_n, chen2020_U_p

import numpy as np
from numpy.typing import NDArray


StoichInput = float | NDArray[np.float64]
OCPOutput = float | NDArray[np.float64]


@dataclass
class ParticleConfig:
    """Parameters for one spherical electrode particle."""
    D: float        # solid diffusivity [m^2/s]
    R: float        # particle radius [m]
    c_max: float    # maximum concentration [mol/m^3]
    theta_0: float  # initial stoichiometry [-]

    def __post_init__(self) -> None:
        if self.D <= 0:
            raise ValueError("D must be > 0.")
        if self.R <= 0:
            raise ValueError("R must be > 0.")
        if self.c_max <= 0:
            raise ValueError("c_max must be > 0.")
        if not (0.0 <= self.theta_0 <= 1.0):
            raise ValueError("theta_0 must lie in [0, 1].")

    @property
    def c_0(self) -> float:
        """Initial concentration derived from stoichiometry [mol/m^3]."""
        return self.theta_0 * self.c_max


@dataclass
class ModelConfig:
    """Cell-level physical model settings."""
    neg: ParticleConfig
    pos: ParticleConfig
    R_ohm: float
    U_n: Callable[[StoichInput], OCPOutput]
    U_p: Callable[[StoichInput], OCPOutput]

    # Macro / porous-electrode quantities needed to convert current [A]
    # into particle-surface molar flux [mol m^-2 s^-1] later in fluxes.py.
    A_cell: float = 0.0   # effective cell area [m^2]
    L_n: float = 0.0      # negative electrode thickness [m]
    L_p: float = 0.0      # positive electrode thickness [m]
    eps_s_n: float = 0.0  # negative active-material volume fraction [-]
    eps_s_p: float = 0.0  # positive active-material volume fraction [-]
    F: float = 96485.33212  # Faraday constant [C mol^-1]
    n_e_n: float = 1.0      # electrons in negative reaction [-]
    n_e_p: float = 1.0      # electrons in positive reaction [-]

    def __post_init__(self) -> None:
        if self.R_ohm < 0:
            raise ValueError("R_ohm must be >= 0.")
        if self.A_cell <= 0:
            raise ValueError("A_cell must be > 0.")
        if self.L_n <= 0:
            raise ValueError("L_n must be > 0.")
        if self.L_p <= 0:
            raise ValueError("L_p must be > 0.")
        if not (0.0 < self.eps_s_n <= 1.0):
            raise ValueError("eps_s_n must lie in (0, 1].")
        if not (0.0 < self.eps_s_p <= 1.0):
            raise ValueError("eps_s_p must lie in (0, 1].")
        if self.F <= 0:
            raise ValueError("F must be > 0.")
        if self.n_e_n <= 0:
            raise ValueError("n_e_n must be > 0.")
        if self.n_e_p <= 0:
            raise ValueError("n_e_p must be > 0.")


@dataclass
class GridConfig:
    """Spatial and temporal discretisation settings."""
    N_r_n: int      # number of radial grid points in negative particle
    N_r_p: int      # number of radial grid points in positive particle
    t_final: float  # final simulation time [s]
    dt: float       # time step [s]

    def __post_init__(self) -> None:
        if self.N_r_n < 3:
            raise ValueError("N_r_n must be >= 3.")
        if self.N_r_p < 3:
            raise ValueError("N_r_p must be >= 3.")
        if self.t_final <= 0:
            raise ValueError("t_final must be > 0.")
        if self.dt <= 0:
            raise ValueError("dt must be > 0.")


@dataclass
class CurrentProfileConfig:
    """Input-current profile settings."""
    profile_type: Literal["rest_pulse_rest", "constant_current", "multi_step"]
    charge_sign: Literal[-1, 1] = 1  # +1 = discharge, -1 = charge

    # rest_pulse_rest / constant_current
    I_mag: float = 0.0
    t_rest_1: float = 0.0
    t_pulse: float = 0.0
    t_rest_2: float = 0.0

    # multi_step
    step_times: tuple[float, ...] = ()
    step_currents: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.profile_type == "rest_pulse_rest":
            if self.I_mag < 0:
                raise ValueError("I_mag must be >= 0.")
            if self.t_rest_1 < 0:
                raise ValueError("t_rest_1 must be >= 0.")
            if self.t_pulse <= 0:
                raise ValueError("t_pulse must be > 0.")
            if self.t_rest_2 < 0:
                raise ValueError("t_rest_2 must be >= 0.")
            return

        if self.profile_type == "constant_current":
            if self.I_mag < 0:
                raise ValueError("I_mag must be >= 0.")
            return

        if self.profile_type == "multi_step":
            if len(self.step_times) < 2:
                raise ValueError("step_times must contain at least two time points.")
            if len(self.step_currents) != len(self.step_times) - 1:
                raise ValueError("step_currents must have length len(step_times) - 1.")
            if self.step_times[0] != 0.0:
                raise ValueError("step_times must start at 0.0.")
            if any(t < 0 for t in self.step_times):
                raise ValueError("step_times must be non-negative.")
            if any(self.step_times[i] >= self.step_times[i + 1] for i in range(len(self.step_times) - 1)):
                raise ValueError("step_times must be strictly increasing.")
            if any(i_mag < 0 for i_mag in self.step_currents):
                raise ValueError("step_currents must be >= 0.")
            return

        raise ValueError(f"Unknown profile_type: {self.profile_type}")


@dataclass
class ObservationConfig:
    """Voltage observation and noise settings."""
    voltage_noise_std: float
    obs_stride: int
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.voltage_noise_std < 0:
            raise ValueError("voltage_noise_std must be >= 0.")
        if self.obs_stride < 1:
            raise ValueError("obs_stride must be >= 1.")


@dataclass
class OutputConfig:
    """Output paths and dataset naming for saved simulation artefacts."""
    stem: str
    save_format: Literal["npz"] = "npz"
    out_dir: Path = Path("data/two_particle_spm")
    metadata_suffix: str = "_meta.json"

    def __post_init__(self) -> None:
        if not self.stem.strip():
            raise ValueError("stem must be a non-empty string.")

    @property
    def data_path(self) -> Path:
        return self.out_dir / f"{self.stem}.{self.save_format}"

    @property
    def metadata_path(self) -> Path:
        return self.out_dir / f"{self.stem}{self.metadata_suffix}"


@dataclass
class SimulationConfig:
    """Top-level simulation configuration."""
    model: ModelConfig
    grid: GridConfig
    current: CurrentProfileConfig
    observation: ObservationConfig
    output: OutputConfig


def default_U_n(theta: StoichInput) -> OCPOutput:
    """
    Placeholder negative-electrode OCP function.

    Note:
    This is temporary and only keeps the package runnable.
    Replace it later with the actual OCP relation used in voltage.py.
    """
    return 0.1 + 0.9 * np.asarray(theta)


def default_U_p(theta: StoichInput) -> OCPOutput:
    """
    Placeholder positive-electrode OCP function.

    Note:
    This is temporary and only keeps the package runnable.
    Replace it later with the actual OCP relation used in voltage.py.
    """
    return 4.2 - 0.9 * np.asarray(theta)


def default_config() -> SimulationConfig:
    """
    Return a baseline configuration for the two-particle SPM package.

    Note:
    - Particle radii, diffusivities, maximum concentrations, and initial
      concentrations are based on the Chen2020 LG M50 parameter set in PyBaMM.
    - Electrode thicknesses and active-material volume fractions are also taken
      from the same Chen2020 parameter set.
    - A_cell is formed from the Chen2020 electrode height * electrode width
      * number in parallel (here 1.0).
    - R_ohm, grid settings, current profile settings, observation settings,
      and placeholder OCP functions are project defaults.
    """

    # -------------------------------------------------------------------------
    # Particle physical parameters
    # Source: PyBaMM Chen2020 parameter set for an LG M50 cell
    # -------------------------------------------------------------------------
    neg = ParticleConfig(
        D=3.3e-14,                 # Chen2020: negative particle diffusivity [m^2/s]
        R=5.86e-6,                 # Chen2020: negative particle radius [m]
        c_max=33133.0,             # Chen2020: max concentration in negative electrode [mol/m^3]
        theta_0=29866.0 / 33133.0, # Chen2020-derived stoichiometry from initial/max concentration
    )

    pos = ParticleConfig(
        D=4e-15,                   # Chen2020: positive particle diffusivity [m^2/s]
        R=5.22e-6,                 # Chen2020: positive particle radius [m]
        c_max=63104.0,             # Chen2020: max concentration in positive electrode [mol/m^3]
        theta_0=17038.0 / 63104.0, # Chen2020-derived stoichiometry from initial/max concentration
    )

    # -------------------------------------------------------------------------
    # Cell-level settings
    # A_cell = electrode height * electrode width * number in parallel
    #        = 0.065 * 1.58 * 1.0 for the Chen2020 baseline
    # -------------------------------------------------------------------------
    model = ModelConfig(
        neg=neg,
        pos=pos,
        R_ohm=0.01,           # lumped ohmic resistance [ohm]
        U_n=chen2020_U_n,     # otherwise  default_U_n
        U_p=chen2020_U_p,     # otherwise  default_U_p
        A_cell=0.065 * 1.58 * 1.0,  # Chen2020-derived effective cell area [m^2]
        L_n=8.52e-05,         # Chen2020: negative electrode thickness [m]
        L_p=7.56e-05,         # Chen2020: positive electrode thickness [m]
        eps_s_n=0.75,         # Chen2020: negative active-material volume fraction [-]
        eps_s_p=0.665,        # Chen2020: positive active-material volume fraction [-]
        F=96485.33212,        # Faraday constant [C mol^-1]
        n_e_n=1.0,            # standard Li-ion stoichiometry
        n_e_p=1.0,            # standard Li-ion stoichiometry
    )

    # -------------------------------------------------------------------------
    # Numerical discretisation defaults
    # Chosen for a stable, readable first simulator build.
    # -------------------------------------------------------------------------
    grid = GridConfig(
        N_r_n=30,
        N_r_p=30,
        t_final=2000.0,
        dt=1.0,
    )

    # -------------------------------------------------------------------------
    # Current-profile defaults
    # Chosen to produce visible diffusion transients.
    # -------------------------------------------------------------------------
    current = CurrentProfileConfig(
        profile_type="rest_pulse_rest",
        I_mag=1.0,
        t_rest_1=200.0,
        t_pulse=1200.0,
        t_rest_2=600.0,
        charge_sign=1,
    )

    # -------------------------------------------------------------------------
    # Observation defaults
    # Chosen for noisy and sparse synthetic voltage observations.
    # -------------------------------------------------------------------------
    observation = ObservationConfig(
        voltage_noise_std=0.002,
        obs_stride=10,
        random_seed=42,
    )

    # -------------------------------------------------------------------------
    # Output defaults
    # -------------------------------------------------------------------------
    output = OutputConfig(
        stem="chen2020_baseline_run",
        save_format="npz",
        out_dir=Path("data/two_particle_spm"),
        metadata_suffix="_meta.json",
    )

    return SimulationConfig(
        model=model,
        grid=grid,
        current=current,
        observation=observation,
        output=output,
    )


def multistep_config() -> SimulationConfig:
    cfg = default_config()

    cfg.current = CurrentProfileConfig(
        profile_type="multi_step",
        charge_sign=1,
        step_times=(
            0.0,
            200.0,
            500.0,
            650.0,
            1050.0,
            1200.0,
            1500.0,
            1700.0,
            2000.0,
        ),
        step_currents=(
            0.0,   # 0-200 s
            0.5,   # 200-500 s
            0.0,   # 500-650 s
            1.0,   # 650-1050 s
            0.0,   # 1050-1200 s
            1.5,   # 1200-1500 s
            0.0,   # 1500-1700 s
            0.8,   # 1700-2000 s
        ),
    )

    cfg.output = OutputConfig(
        stem="chen2020_multistep_run",
        save_format="npz",
        out_dir=Path("data/two_particle_spm"),
        metadata_suffix="_meta.json",
    )

    return cfg