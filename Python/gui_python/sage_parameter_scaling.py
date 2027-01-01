# SITEhydrology | Python source
# File: gui_python/sage_parameter_scaling.py
# Copyright (c) 2026 Jasper A. Vrugt
# University of California, Irvine | jasper@uci.edu
# ==========================================================================
# SAGEhydrology | Python source
# File: gui_python/sage_parameter_scaling.py
#
# Per-parameter [0,1] <-> physical mappings, outside all model kernels.
#
# Copyright (c) 2026 Jasper A. Vrugt
# University of California, Irvine | jasper@uci.edu
# ==========================================================================

"""Per-parameter [0,1] <-> physical mappings, outside all model kernels.

Missing settings mean Linear, preserving historical networks and sessions.
Model-specific defaults are applied explicitly on model selection/default reset.
"""

import numpy as np


# The native CaRT kernels accept logs for these positive physical
# parameters. Saved bounds and theta retain those solver coordinates.
_CART_LOG_INDICES = {
    18: (0, 2, 3, 5, 7, 9, 11, 12, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 31, 32),
    19: (0, 2, 3, 5, 7, 9, 10),
    20: (0, 2, 3, 5, 7, 9, 10),
}


def cart_log_indices(model):
    if int(model) == 29:
        from carn3 import FIXED, names
        from cartplus_basin_inputs import _parameter_spec

        spec = _parameter_spec()
        full_order = [*spec["static"], *spec["law"]]
        log_keys = {full_order[i] for i in _CART_LOG_INDICES[18]} - FIXED
        return tuple(i for i, key in enumerate(names(spec)) if key in log_keys)
    return _CART_LOG_INDICES.get(18 if int(model) in (27, 28, 25, 26) else int(model), ())


def modes(c):
    """Resolve each parameter scaling mode."""
    n = len(c["lower"])
    values = c.get("parameter_scales")
    if values is None:
        return ["linear"] * n
    if not isinstance(values, (list, tuple)) or len(values) != n:
        raise ValueError(
            f"Parameter Scale must contain {n} Linear/Log choices."
        )
    result = [str(value).lower() for value in values]
    encoded = cart_log_indices(c.get("model", 0))
    if any(
        value not in ("linear", "log")
        and not (value == "physical_linear" and index in encoded)
        for index, value in enumerate(result)
    ):
        raise ValueError("Parameter Scale must be Linear or Log.")
    return result


def validate(c):
    """Validate parameter scaling and physical bounds."""
    lo = np.asarray(c["lower"], float)
    hi = np.asarray(c["upper"], float)
    if (
        lo.ndim != 1
        or lo.shape != hi.shape
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or np.any(hi <= lo)
    ):
        raise ValueError("Parameter bounds must be finite, with Min < Max.")
    selected = modes(c)
    log = np.array([value == "log" for value in selected], bool)
    if np.any(log & (lo <= 0)):
        rows = ", ".join(
            str(i + 1) for i in np.flatnonzero(log & (lo <= 0))
        )
        raise ValueError(
            f"Log scale requires Min > 0 (parameter rows {rows})."
        )
    physical_linear = np.asarray([value == "physical_linear" for value in selected])
    if np.any(physical_linear):
        with np.errstate(over="ignore", under="ignore"):
            physical_lo, physical_hi = np.exp(lo[physical_linear]), np.exp(hi[physical_linear])
        if np.any(physical_lo <= 0) or np.any(~np.isfinite(physical_hi)) or np.any(physical_hi <= physical_lo):
            raise ValueError("CaRT physical bounds must be finite, positive and distinct.")
    return lo, hi, log


def default_mode(lower, upper, *, encoded=False):
    """Use log sampling for physical bounds spanning more than three decades."""
    lo, hi = float(lower), float(upper)
    if encoded:
        # These solver coordinates are already natural logarithms of the
        # physical parameters. Linear interpolation here is log sampling.
        span = hi - lo
        threshold = np.log(1000.0)
        wide = span > threshold and not np.isclose(span, threshold, rtol=0, atol=1e-14)
        return "linear" if wide else "physical_linear"
    return "log" if lo > 0 and hi / lo > 1000.0 else "linear"


def defaults(model, lower, upper):
    """Choose the sampling scale from each parameter's physical bounds."""
    if len(lower) != len(upper):
        raise ValueError("Parameter bounds must have equal lengths.")
    encoded = set(cart_log_indices(model))
    return [default_mode(lo, hi, encoded=i in encoded)
            for i, (lo, hi) in enumerate(zip(lower, upper))]


def physical(c, x):
    """Map normalized parameters to physical values.

    Parameters
    ----------
    c : dict
        Physical lower/upper bounds and each parameter's Linear/Log mode.
    x : array-like
        Normalized parameters with the parameter dimension on the last axis.

    Returns
    -------
    ndarray
        Physical parameters with the input shape and the configured mapping.
    """
    lo, hi, log = validate(c)
    x = np.asarray(x, float)
    if x.ndim < 1 or x.shape[-1] != len(lo):
        raise ValueError(
            "Normalized parameter dimensions do not match bounds."
        )
    result = lo + x * (hi - lo)
    result[..., log] = _log_physical(lo[log], hi[log], x[..., log])
    for index, scale in enumerate(modes(c)):
        if scale == "physical_linear":
            result[..., index] = _cart_physical_linear(lo[index], hi[index], x[..., index])
    return result


def normalized(c, p):
    """Map physical parameters to normalized values."""
    lo, hi, log = validate(c)
    p = np.asarray(p, float)
    if p.ndim < 1 or p.shape[-1] != len(lo):
        raise ValueError(
            "Physical parameter dimensions do not match bounds."
        )
    if np.any(p[..., log] <= 0):
        raise ValueError(
            "Physical parameters on Log scale must be positive."
        )
    result = (p - lo) / (hi - lo)
    result[..., log] = (np.log(p[..., log]) - np.log(lo[log])) / (
        np.log(hi[log]) - np.log(lo[log])
    )
    for index, scale in enumerate(modes(c)):
        if scale == "physical_linear":
            result[..., index] = _cart_normalized(lo[index], hi[index], p[..., index])
    return result


def derivative(c, p):
    """dp/dx evaluated at physical p, for the model Jacobian chain rule."""
    lo, hi, log = validate(c)
    p = np.asarray(p, float)
    result = np.broadcast_to(hi - lo, p.shape).copy()
    result[..., log] = p[..., log] * (np.log(hi[log]) - np.log(lo[log]))
    for index, scale in enumerate(modes(c)):
        if scale == "physical_linear":
            result[..., index] = (np.exp(hi[index]) - np.exp(lo[index])) / np.exp(p[..., index])
    return result


def physical_column(c, index, x):
    """Map one normalized parameter column to physical values."""
    lo, hi, log = validate(c)
    x = np.asarray(x, float)
    if modes(c)[index] == "physical_linear":
        return _cart_physical_linear(lo[index], hi[index], x)
    return (
        _log_physical(lo[index], hi[index], x)
        if log[index]
        else lo[index] + x * (hi[index] - lo[index])
    )


def _cart_physical_linear(lo, hi, x):
    value = np.log((1 - x) * np.exp(lo) + x * np.exp(hi))
    return np.where(x == 0, lo, np.where(x == 1, hi, value))


def _cart_normalized(lo, hi, value):
    lower = np.exp(lo)
    return (np.exp(value) - lower) / (np.exp(hi) - lower)


def _log_physical(lo, hi, x):
    """Evaluate the logarithmic parameter back-transformation."""
    values = lo * np.exp(x * (np.log(hi) - np.log(lo)))
    # Bound roundoff must not make a valid normalized endpoint fail a native
    # model's strict physical-bound check. No out-of-domain values are
    # clipped.
    values = np.where(
        (x >= 0) & (x <= 1), np.minimum(np.maximum(values, lo), hi), values
    )
    return np.where(x == 0, lo, np.where(x == 1, hi, values))


def normalized_column(c, index, p):
    """Normalize one physical parameter column."""
    lo, hi, log = validate(c)
    p = np.asarray(p, float)
    if modes(c)[index] == "physical_linear":
        return _cart_normalized(lo[index], hi[index], p)
    return (
        (np.log(p) - np.log(lo[index]))
        / (np.log(hi[index]) - np.log(lo[index]))
        if log[index]
        else (p - lo[index]) / (hi[index] - lo[index])
    )
