from numpy.typing import NDArray
import numpy as np


def check_no_nan_inf(arr: NDArray, name: str) -> None:
    arr = np.asarray(arr)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf.")


def check_shape(arr: NDArray, expected_shape: tuple[int, ...], name: str) -> None:
    arr = np.asarray(arr)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} has shape {arr.shape}, expected {expected_shape}.")


def check_time_alignment(
    t_ref: NDArray[np.float64],
    t_other: NDArray[np.float64],
    ref_name: str,
    other_name: str,
) -> None:
    t_ref = np.asarray(t_ref, dtype=np.float64)
    t_other = np.asarray(t_other, dtype=np.float64)

    if t_ref.shape != t_other.shape:
        raise ValueError(
            f"{other_name} time axis shape {t_other.shape} does not match "
            f"{ref_name} time axis shape {t_ref.shape}."
        )
    if not np.allclose(t_ref, t_other):
        raise ValueError(f"{other_name} time axis values do not match {ref_name}.")


def check_concentration_bounds(
    c: NDArray[np.float64],
    name: str,
    lower: float = 0.0,
    upper: float | None = None,
) -> None:
    c = np.asarray(c, dtype=np.float64)

    if np.any(c < lower):
        raise ValueError(f"{name} has values below {lower}.")
    if upper is not None and np.any(c > upper):
        raise ValueError(f"{name} has values above {upper}.")


def check_1d(arr: NDArray, name: str) -> None:
    arr = np.asarray(arr)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got {arr.ndim}D.")


def check_2d(arr: NDArray, name: str) -> None:
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.ndim}D.")