"""Daily CaRT24 and daily/hourly/15-minute CaRT27 CPU and staged CUDA solvers in physical calibration coordinates."""
from functools import lru_cache
import json
import numpy as np
import ctypes
from pathlib import Path
import sys
from scipy.special import logit

ROOT = (Path(sys._MEIPASS) / "cart_runtime/CaRT24" if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[2] / "Native/models/CaRT24")
LIBRARY = ROOT / "cart24_daily.dll"
CART27_LIBRARY = ROOT.parent / "CaRTPlus/cart27_daily.dll"
CART27_15MIN_LIBRARY = CART27_LIBRARY.with_name("cart27_15min.dll")
ODE_LIBRARY = ROOT.with_name("CaRTPlus") / "cart24_numerics_v4.dll"
CART27_ODE_LIBRARY = ODE_LIBRARY.with_name("cart27_ode.dll")
LOCAL = 24
COLUMNS = np.array([8,33,34,19,35,9,0,1,2,13,14,15,21,20,10,6,7,41,16,32,36,4,11,39,
                    5,37,38,26,27,22,23,24], dtype=np.int32)


@lru_cache(maxsize=2)
def specification(model=24):
    if model == 31:
        return json.loads((CART27_LIBRARY.parent / "cart27.json").read_text(encoding="utf-8"))
    return json.loads((ROOT / "parameters.json").read_text(encoding="utf-8"))


PARAMETER_SYMBOLS = {
    "X4": "X_{4}", "X3": "X_{3}", "X2": "X_{2}",
    "CFMAX": r"f_{\mathrm{dd}}", "SFCF": r"\mathrm{sf}_{\mathrm{cf}}",
    "tau": r"\tau", "tau_z": r"\tau_{z}", "tau_u": r"\tau_{u}",
    "tau_v": r"\tau_{v}", "kappa": r"\kappa",
    "lambda_E": r"\lambda_E", "gamma": r"\gamma", "Gamma": r"\mathit{Γ}",
    "theta": r"\theta", "P_star": "P^{*}", "l0": "l_{0}",
}


def parameter_symbol(name):
    if name.startswith("u(") and name.endswith(")"):
        return f"u({parameter_symbol(name[2:-1])})"
    return PARAMETER_SYMBOLS.get(name, name)


# Display metadata follows the manuscript notation. The upstream keys still
# identify parameters in the solver specification and regional reports.
CART27_PARAMETER_DISPLAY = {
    "C": (r"S_{\mathrm{cap}}", "mm", "Soil capacity"),
    "X4": (r"X_{4}", "d", "Primary hydrograph time base"),
    "X3": (r"X_{3}", "mm", "Quick-store storage scale"),
    "tau": (r"\tau_{\mathrm{G}}", "d", "Groundwater residence time"),
    "X2": (r"X_{2}", "mm/d", "Signed exchange coefficient"),
    "kp_rel": (r"r_{\mathrm{kp}}", "-", "Percolation multiplier"),
    "TT": (r"T_{0}", "°C", "Rain-snow threshold"),
    "CFMAX": (r"f_{\mathrm{dd}}", "mm/(d °C)", "Degree-day melt factor"),
    "SFCF": (r"s_{\mathrm{cf}}", "-", "Snowfall correction factor"),
    "w": (r"a_{\mathrm{V}}", "-", "Near-stream area fraction"),
    "C_z": (r"V_{\mathrm{cap}}", "mm", "Near-stream capacity"),
    "t_z": (r"\tau_{\mathrm{V}}", "d", "Near-stream drainage time"),
    "k_v": (r"\kappa_{\mathrm{v}}", "-", "Phenology amplitude of evaporative demand"),
    "lambda_E": (r"\lambda_{\mathrm{G}}", "-", "Groundwater uptake coefficient"),
    "b": ("b", "-", "Production-store Pareto shape"),
    "C_u": (r"U_{\mathrm{cap}}", "mm", "Surface-layer capacity"),
    "tau_u": (r"\tau_{\mathrm{U}}", "d", "Surface-layer drainage time"),
    "L": (r"L_{\mathrm{c}}", "mm/d", "Channel loss capacity"),
    "C_d": (r"D_{\mathrm{cap}}", "mm", "Mean depression capacity"),
    "gamma": (r"\gamma", "-", "Connected-fraction bypass coefficient"),
    "J_in": (r"q_{\mathrm{ext,in}}", "mm/d", "External inflow"),
    "r_p": (r"r_{\mathrm{p}}", "-", "PET-index melt factor"),
    "P_star": (r"q_{\mathrm{inf,cap}}", "mm/d", "Mean infiltration capacity"),
    "a_F": (r"a_{\mathrm{f}}", "-", "Frost effect on release"),
    "C_theta": (r"\mathcal{W}_{\mathrm{cap}}", "mm", "Hillslope wetness capacity"),
    "tau_theta": (r"\tau_{\mathrm{W}}", "d", "Hillslope wetness drainage time"),
    "lambda_s": (r"\lambda_{\mathrm{s}}", "-", "Soil wetness threshold shift"),
    "GAMMA": (r"\mathit{Γ}", "°C/km", "Elevation temperature lapse rate"),
    "A_MIN": (r"c_{\mathrm{min}}", "-", "Minimum connected fraction"),
    "THETA_C": (r"\vartheta_{\mathrm{c}}", "-", "Connectivity wetness threshold"),
    "S_THETA": (r"s_{\vartheta}", "-", "Connectivity transition scale"),
    "T_F": (r"T_{\mathrm{f}}", "°C", "Frost temperature threshold"),
    "S_F": (r"s_{\mathrm{f}}", "°C", "Frost temperature transition scale"),
    "T_G": (r"T_{\mathrm{g}}", "d", "Ground-temperature response time"),
    "T_V": (r"T_{\mathrm{v}}", "°C", "Vegetation temperature threshold"),
    "S_V": (r"s_{\mathrm{v}}", "°C", "Vegetation temperature transition scale"),
    "TAU_V": (r"\tau_{\mathrm{M}}", "d", "Vegetation memory time"),
}


def catalogue_entry(model=24):
    spec = specification(model)
    if model == 31:
        local = [
            dict(symbol=symbol, unit=unit, description=description,
                 lower=row["lower"], upper=row["upper"])
            for row in spec["catchment"]
            for symbol, unit, description in (CART27_PARAMETER_DISPLAY[row["name"]],)
        ]
        shared = [
            dict(symbol=rf"\underline{{\beta}}_{{{j}}}\,({CART27_PARAMETER_DISPLAY[row['name']][0]})",
                 description=CART27_PARAMETER_DISPLAY[row["name"]][2] + " (normalized regional coordinate)",
                 unit="-", lower=0., upper=1.)
            for j, row in enumerate(spec["regional"], 1)
        ]
    else:
        local = [dict(symbol=parameter_symbol(row["name"]), description=row["description"],
                      unit="", lower=row["lower"], upper=row["upper"])
                 for row in spec["catchment"]]
        shared = [dict(symbol=parameter_symbol(f"u({row['name']})"),
                       description="Shared regional coordinate for " + row["description"],
                       unit="-", lower=0., upper=1.)
                  for row in spec["regional"]]
    return dict(name="CaRT+" if model == 31 else "CaRT24", states=0,
                initial_states=[], parameters=local + shared)


def regional_initial(model=24):
    raw = []
    for p in specification(model)["regional"]:
        form, v = p["transform"], p["initial"]
        if isinstance(form, list):
            scale, lo, hi = form
            if scale == "log":
                lo, hi, v = np.log([lo, hi, v])
            v = logit((v - lo) / (hi - lo))
        elif form == "exp":
            v = np.log(v)
        raw.append(v)
    return np.array(raw)


def decode_regional(unit, model=24):
    """Physical shared coefficients and derivatives w.r.t. optimizer coordinates."""
    unit = np.asarray(unit, dtype=float)
    regional = specification(model)["regional"]
    if unit.shape != (len(regional),) or not np.all((unit > 0) & (unit < 1)):
        raise ValueError("Regional coordinates must be strictly inside (0, 1).")
    raw = logit(unit)
    values, jac = raw.copy(), 1. / (unit * (1. - unit))
    for i, p in enumerate(regional):
        form = p["transform"]
        if isinstance(form, list):
            scale, lo, hi = form
            if scale == "log":
                lo, hi = np.log([lo, hi])
            values[i] = lo + (hi - lo) * unit[i]
            jac[i] = hi - lo
            if scale == "log":
                values[i] = np.exp(values[i])
                jac[i] *= values[i]
        elif form == "exp":
            values[i] = np.exp(raw[i])
            jac[i] *= values[i]
    return values, jac


@lru_cache(maxsize=6)
def entrypoint(model=24, resolution=1, jacobian=False):
    if model == 31:
        from cart_cpu_selection import selected_cart_library
        path = (CART27_15MIN_LIBRARY if resolution == 96 else
                selected_cart_library(CART27_LIBRARY, jacobian, resolution == 1))
        lib = ctypes.CDLL(str(path))
        fun = {1: lib.cart27_daily, 24: lib.cart27_hourly}[resolution] if resolution != 96 else lib.cart27_15min
    else:
        fun = ctypes.CDLL(str(LIBRARY)).cart24_daily
    ptr = ctypes.POINTER(ctypes.c_double)
    fun.argtypes = [ctypes.c_size_t, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ctypes.c_int]
    fun.restype = ctypes.c_int
    return fun


def checked_daily_inputs(weather, elevations, areas, physical, count):
    weather, elevations, areas, physical = [np.ascontiguousarray(x, dtype=np.float64)
                                            for x in (weather, elevations, areas, physical)]
    n = len(weather)
    if (not n or weather.shape != (n, 4) or elevations.shape != (5,) or areas.shape != (5,)
            or physical.shape != (count,) or not all(np.isfinite(x).all() for x in (weather, elevations, areas, physical))):
        raise ValueError(f"Expected P, T, PET, training flags, five bands and {count} finite coefficients.")
    for col, label in ((0, "rainfall"), (2, "PET demand")):
        invalid = np.flatnonzero(weather[:, col] < 0)
        if invalid.size:
            i = invalid[0]
            raise ValueError(f"Negative {label} at forcing row {i + 1}: {weather[i, col]:.6g} mm per step.")
    if not np.isin(weather[:, 3], [0, 1]).all() or not weather[:, 3].any():
        raise ValueError("Model needs a binary training mask with at least one training day.")
    if np.any(areas < 0) or not np.isclose(areas.sum(), 1., rtol=0, atol=1e-10):
        raise ValueError(f"Model needs nonnegative elevation-band fractions that sum to 1 (sum={areas.sum():.12g}).")
    return weather, elevations, areas, physical


def native_daily(fun, weather, elevations, areas, physical, jacobian, fixed):
    n = len(weather)
    out = np.empty((n, 4))
    jac = np.empty((n, len(physical))) if jacobian else None
    anchors = np.empty(7) if fixed is None else np.ascontiguousarray(fixed, dtype=np.float64)
    if anchors.shape != (7,) or (fixed is not None and not np.isfinite(anchors).all()):
        raise ValueError("Invalid detached states.")
    def ptr(x):
        return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if x is not None else None
    status = fun(n, ptr(weather), ptr(elevations), ptr(areas), ptr(physical),
                          ptr(out), ptr(jac), ptr(anchors), fixed is not None)
    if status or not np.isfinite(out).all() or (jacobian and not np.isfinite(jac).all()):
        raise ValueError("Simulation produced nonfinite fluxes or sensitivities.")
    return out, jac, anchors


def daily_weather(forcing, config):
    weather = np.column_stack((forcing[:, 0], forcing[:, 2], forcing[:, 1], config["cartplus_training"]))
    if config.get("region") == "CAMELS_LUX" and config.get("pet", 1) == 1:
        # Signed PET_PM can indicate condensation. CaRT24 uses its evaporative demand.
        # Keep missing values, including the regional reader's sentinel codes, for validation.
        pet = weather[:, 2]
        pet[np.isfinite(pet) & (pet < 0) & ~np.isin(pet, (-999, -9999))] = 0.
    return weather


def checked_inputs(weather, elevations, areas, physical, model=24):
    args = checked_daily_inputs(weather, elevations, areas, physical, 37 if model == 31 else 32)
    p = args[-1]
    if model == 31:
        if np.any(p[[24,25,27,30,32,33,35,36]] <= 0) or p[26] < 0 or not 0 < p[28] <= 1:
            raise ValueError("Invalid CaRT27 wetness, connection or temperature coefficients.")
        # Validate the common coefficients in CaRT24 order.
        p = p[[*range(24),27,31,32,33,28,34,35,36]]
    if (np.any(p[[0,1,2,3,5,7,8,10,11,14,15,16,17,18,22,24,26,27,30,31]] <= 0)
            or p[1] > 6 or p[4] > 0 or np.any(p[[20,21,23]] < 0)
            or np.any((p[[9,12,13,19,28]] < 0) | (p[[9,12,13,19,28]] > 1))):
        raise ValueError("Invalid CaRT capacity, timescale, fraction or exchange coefficient.")
    return args


def daily(weather, elevations, areas, physical, *, jacobian=True, fixed=None, model=24):
    args = checked_inputs(weather, elevations, areas, physical, model)
    return native_daily(entrypoint(model, 1, jacobian), *args, jacobian, fixed)


def hourly_weather(weather, daily_temperature=None, resolution=24):
    """Hold daily air temperature and infer the training-rain intensity ratio."""
    if resolution not in (24, 96) or len(weather) % resolution:
        raise ValueError("Subdaily CaRT27 requires complete days.")
    days = weather.reshape(-1, resolution, 4)
    mask = days[:, :, 3]
    if np.any(mask != mask[:, :1]):
        raise ValueError("Subdaily CaRT27 requires a training mask covering whole days.")
    temperature = (days[:, :, 1].mean(axis=1) if daily_temperature is None
                   else np.asarray(daily_temperature, dtype=float))
    if temperature.shape != (len(days),) or not np.isfinite(temperature).all():
        raise ValueError("Expected one finite air temperature in degrees C per day.")
    days[:, :, 1] = temperature[:, None]
    rain = days[mask[:, 0].astype(bool), :, 0]
    totals = rain.sum(axis=1)
    # Total training rainfall cancels between the two rain-weighted means.
    return float(resolution) * np.square(rain).sum() / np.square(totals).sum() if totals.any() else 1.


def model_inputs(theta, forcing, config, model=24):
    local, shared = (27, 10) if model == 31 else (24, 8)
    resolution = config.get("resolution", 1)
    if resolution != 1 and not (model == 31 and resolution in (24, 96)):
        raise ValueError("CaRT27 supports daily, hourly and 15-minute forcing. CaRT24 is daily only.")
    if np.shape(theta) != (local + shared,):
        raise ValueError(f"Expected {local} local parameters and {shared} shared coordinates.")
    regional, shared_seed = decode_regional(theta[local:], model)
    p = np.r_[theta[:local], regional]
    seeds = np.r_[np.ones(local), shared_seed]
    floor = config.get("cartplus_infiltration_floor", 0.)
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("Invalid CaRT infiltration floor.")
    bands = config["cartplus_bands"]
    args = checked_inputs(daily_weather(forcing, config), bands["elevation_m"],
                          bands["area_fraction"], p, model)
    if resolution in (24, 96):
        weather, _, _, p = args
        kappa = hourly_weather(weather, config.get("cartplus_daily_temperature"), resolution)
        p[22] *= kappa
        seeds[22] *= kappa
    if p[22] < floor:
        p[22], seeds[22] = floor, 0.
    return (*args, seeds)


def simulate(theta, forcing, config, *, sensitivities=True, model=24):
    if model == 31 and len(theta) == 41:
        from cart_temperature import simulate as thermal_simulate
        outputs, derivatives, _ = thermal_simulate(theta, forcing, config, sensitivities=sensitivities)
        return outputs["Q"], derivatives["Q"]
    weather, z, area, p, seeds = model_inputs(theta, forcing, config, model)
    if config.get("cart_formulation") == "ode":
        from cartplus_basin_inputs import cart_ode_options

        q, jac, _ = continuous(weather, z, area, p, jacobian=sensitivities, model=model,
                               resolution=config.get("resolution", 1),
                               active_tangents_only=config.get(
                                   "cart_active_tangents_only", False),
                               training_only=config.get("cart_training_only", False) and model == 31,
                               tail_solver=config.get("cart_tail_solver"),
                               tail_rtol=config.get("cart_tail_rtol"),
                               tail_atol=config.get("cart_tail_atol"),
                               **cart_ode_options(config))
        return q, jac * seeds if jac is not None else None
    flux, jac, _ = native_daily(entrypoint(model, config.get("resolution", 1), sensitivities), weather, z, area, p, sensitivities, None)
    if jac is not None:
        jac *= seeds
    return flux[:, 0], jac


@lru_cache(maxsize=4)
def ode_entrypoint(model=24, path=None, training_only=False):
    library = path or (CART27_ODE_LIBRARY if model == 31 else ODE_LIBRARY)
    dll = ctypes.CDLL(str(library))
    call = dll.cartplus_configured_training_run if training_only else dll.cartplus_configured_run
    ptr = ctypes.POINTER(ctypes.c_double)
    call.argtypes = [ctypes.c_size_t, *([ptr] * 6), ctypes.c_int, *([ptr] * 5),
                     ctypes.c_int, ctypes.c_double, ctypes.c_double]
    if training_only:
        call.argtypes += [ctypes.c_int, ctypes.c_double, ctypes.c_double]
    call.restype = ctypes.c_int
    return call


def pack_ode_parameters(physical, model=24):
    """Map physical model coordinates into the coupled 42-slot layout."""
    packed = np.zeros(42)
    columns = CART27_COLUMNS if model == 31 else COLUMNS
    packed[columns] = physical
    packed[9] *= (4. / 9.) ** 4
    packed[35] *= (30. / packed[34]) ** 3.5
    packed[17] = 1. if model == 31 else .99999976
    return packed


def continuous(weather, elevations, areas, physical, *, refinement, solver, rtol,
               atol, max_step=None, min_step=0., jacobian=True, model=24,
               resolution=1, active_tangents_only=False, training_only=False,
               tail_solver=None, tail_rtol=None, tail_atol=None):
    """Integrate the coupled stores and routing cascades.

    active_tangents_only : Experimental daily CaRT+ option. Seed the 37
        returned physical sensitivity coordinates only. The five fixed
        internal coordinates remain constant in the augmented ODE. This
        changes the adaptive error norm, not the differentiated model.
        Off by default pending full-cohort numerical validation.
    training_only : Stop sensitivity propagation after the last training
        interval. Jacobian tail rows are zero placeholders, not derivatives.
    """
    training_only = bool(training_only and jacobian)
    if training_only and model != 31:
        raise ValueError("Training-only sensitivities are available for CaRT+ (model 31).")
    if active_tangents_only and (model != 31 or resolution != 1):
        raise ValueError("Active-only tangents are experimental for daily CaRT+.")
    weather, elevations, areas, physical = checked_inputs(weather, elevations, areas, physical, model)
    if resolution != 1 and (model != 31 or resolution not in (24, 96) or len(weather) % resolution):
        raise ValueError("CaRT+ subdaily ODE forcing must cover complete days.")
    from cart_cpu_selection import selected_cart_library, eligible_ode
    library = CART27_ODE_LIBRARY if model == 31 else ODE_LIBRARY
    path = selected_cart_library(library, jacobian, model == 31 and
        eligible_ode(resolution, solver, rtol, atol, refinement, max_step, min_step))
    if training_only:
        split_eligible = not active_tangents_only and eligible_ode(
            resolution, solver, rtol, atol, refinement, max_step, min_step)
        path = CART27_ODE_LIBRARY.with_name("cart27_training_only_v2.dll")
    codes = dict(dop853=0, rk2=1, rk23=2, rk45=9, heun_fixed=10, euler=11, analytic_routing=1)
    if max_step is None:
        max_step = 1 / 96 if codes[solver] >= 9 else 1e100
    packed = pack_ode_parameters(physical, model)
    columns = CART27_COLUMNS if model == 31 else COLUMNS
    n = len(weather)
    durations, seed = np.full(n, 1. / resolution), np.ones(42)
    if active_tangents_only and jacobian:
        # Fixed internal coordinates cannot contribute to the Jacobian
        # with respect to the 37 external SAGE model coordinates.
        seed.fill(0.)
        seed[CART27_COLUMNS] = 1.
    options = np.array([rtol, atol, 0., .02, .01])
    q, balance = np.empty(n), np.empty(n)
    jac = np.empty((n, 42)) if jacobian else None

    def address(array):
        return None if array is None else array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    extra = ()
    if training_only:
        tail_solver = "dop853" if tail_solver is None else tail_solver
        tail_rtol = min(rtol, 1e-8) if tail_rtol is None else float(tail_rtol)
        tail_atol = min(atol, 1e-10) if tail_atol is None else float(tail_atol)
        if tail_solver not in codes or not all(np.isfinite(v) and v > 0 for v in (tail_rtol,tail_atol)):
            raise ValueError("Invalid tail solver or tolerances.")
        extra = (codes[tail_solver],tail_rtol,tail_atol)
        from cart_cpu_selection import selected_training_library
        path = selected_training_library(library, path, split_eligible,
            solver, tail_solver, tail_rtol, tail_atol)
    if solver == "analytic_routing":
        if model != 31:
            raise ValueError("Analytic routing requires CaRT+.")
        path = CART27_ODE_LIBRARY.with_name("cartaplus_ode.dll")
        if not path.is_file():
            raise RuntimeError("CaRT+ analytic-routing native library is missing.")
    elif training_only and tail_solver == "analytic_routing":
        raise ValueError("An analytic-routing tail requires analytic routing during CaRT+ training.")
    # Preserve the dense scalar evaluation tail and full native seed.
    # Dispatch only to the configurations covered by the exactness campaign.
    candidate = path.with_name("cartaplus_static_ode.dll")
    use_static = (solver == "analytic_routing" and model == 31 and jacobian
        and not active_tangents_only and resolution in (1, 24)
        and refinement == 16 and rtol == atol and rtol in (1e-3, 3e-4)
        and max_step == 1e100 and min_step == 0
        and (not training_only or (tail_solver in ("rk2", "analytic_routing")
             and tail_rtol == rtol and tail_atol == atol))
        and candidate.is_file())
    args = (n, *map(address, (weather, elevations, areas, packed, durations, None)),
        refinement, *map(address, (options, seed, q, jac, balance)),
        codes[solver], max_step, min_step, *extra)
    status = 1
    if use_static:
        try:
            status = ode_entrypoint(model, candidate, training_only)(*args)
            if not all(np.isfinite(v).all() for v in (q, jac, balance)
                       if v is not None):
                status = 1
        except (OSError, RuntimeError, AttributeError):
            status = 1
    if status:
        status = ode_entrypoint(model, path, training_only)(*args)
    if status or not all(np.isfinite(v).all() for v in (q, jac, balance) if v is not None):
        name = "CaRT+" if model == 31 else "CaRT24"
        from simulation_failure import IntegrationFailure
        raise IntegrationFailure(
            f"{name} ODE integration failed. Check solver step limits and tolerances.")
    if jac is not None:
        exchange = jac[:, 35].copy()
        jac = jac[:, columns]
        jac[:, 5] *= (4. / 9.) ** 4
        jac[:, 4] *= (30. / packed[34]) ** 3.5
        jac[:, 2] -= exchange * 3.5 * packed[35] / packed[34]
    return q, jac, balance


# Slot 12 is free because CaRT27 has constant infiltration capacity.
CART27_COLUMNS = np.array([*COLUMNS[:24], 25,26,30,5,27,28,29,37,38,12,22,23,24], dtype=np.int32)


def cuda_inputs(theta, forcing, options, dtype, model=24):
    config = options.get("model_config") or {}
    resolution = config.get("resolution", 1)
    weather, z, area, p, seeds = model_inputs(theta, forcing, config, model)
    packed = np.zeros(42)
    columns = CART27_COLUMNS if model == 31 else COLUMNS
    packed[columns] = p
    packed[9] *= (4./9.)**4
    seeds[5] *= (4./9.)**4
    # The CaRT24 snow sublimation (3) and depression seepage (18) slots stay zero.
    packed[17] = 1. if model == 31 else .99999976
    train = weather[:, 3].astype(bool)
    meta = np.array([*z, *area, resolution, 0, 1, 1, train.sum(), weather[train, 1].mean()], dtype=dtype)
    inputs = [np.ascontiguousarray(x, dtype=dtype) for x in (weather, packed, seeds)]
    if not all(np.isfinite(x).all() for x in (*inputs, meta)):
        raise ValueError("CaRT inputs exceed the selected device precision.")
    routes = [int(np.ceil(p[1]*factor*resolution)) + 1 for factor in (1, 2)]
    return (*inputs, columns, meta, routes)


def cuda_batch(requests, device, precision, stop, chunk, model=24):
    from public_cuda import runtime
    from cartplus_cuda import run_batches
    instance = runtime(model, device, precision=precision)
    dtype = np.float32 if precision == "float32" else np.float64
    inputs = [cuda_inputs(*request, dtype, model) for request in requests]
    return run_batches(inputs, instance, dtype, stop, chunk)[0]
