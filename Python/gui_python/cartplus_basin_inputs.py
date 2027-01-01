"""Attach shared CaRT+ inputs during basin preparation."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


@lru_cache(maxsize=3)
def _load_module(source):
    spec = spec_from_file_location("_cartplus_inputs", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def infiltration_floor(region):
    """Return Xia's fixed regional infiltration capacity floor in mm/d."""
    return 1e-4 if region == "CAMELS_AU" else 0.0


def uses_elevation_bands(config):
    return config.get("model") in (18, 19, 20, 24, 25, 26, 27, 28, 29, 31)


def _daily_terrain_file(config):
    root = config.get("data_root")
    return config.get("model") in (24, 31) and root and (Path(root) / "cartplus_terrain_bands.csv").is_file()


def _terrain_root(data_root, region, sage_root=None):
    root = Path(data_root)
    if region in ("CAMELS_RU", "CABRA") and not (root / "cartplus_terrain_bands.csv").is_file():
        from dataset_install import packaged_elevation_band_path

        bundled = packaged_elevation_band_path(region, sage_root)
        if bundled is not None:
            return bundled.parent
    return root


def prepare_cartplus_bands(config, gauge, dat):
    """Attach elevation bands for the selected CaRT+ basin."""
    if not uses_elevation_bands(config):
        return
    region = config.get("region", "CAMELS_US")
    inputs = _load_module(_source_root() / "cartplus_inputs.py")
    validate_band_region(config)
    from xia_camels_us import gb_bands, project_region

    terrain = inputs.terrain_bands(config["data_root"]) if _daily_terrain_file(config) else {}
    if str(gauge) in terrain:
        heights, fractions, _ = terrain[str(gauge)]
        dat["cartplus_elevation_bands"] = dict(elevation_m=heights, area_fraction=fractions)
    elif region == "CAMELS_GB" and project_region(config["data_root"]) == region:
        import numpy as np

        dat["cartplus_elevation_bands"] = dict(
            elevation_m=gb_bands(config["data_root"], gauge),
            area_fraction=np.full(5, .2),
        )
    elif region in inputs.ATTRIBUTE_REGIONS:
        import numpy as np
        from regional_maps import identifier

        rows = _attribute_rows(config["data_root"], region, config["sage_root"])
        key = identifier(gauge, region)
        if region == "CAMELS_CZ":
            key = key.lower()
        row = rows.get(str(gauge)) or rows.get(key, {})
        elevation = inputs.bands_from_attributes(region, row)
        if elevation is None:
            raise ValueError(f"Missing usable basin elevation data for {region} basin {gauge}.")
        dat["cartplus_elevation_bands"] = dict(
            elevation_m=elevation, area_fraction=np.full(5, .2)
        )
    else:
        root = _terrain_root(config["data_root"], region, config.get("sage_root"))
        inputs.attach_elevation_bands(dat, root, gauge, region)
    dat["cartplus_infiltration_floor"] = infiltration_floor(region)
    if config.get("model") == 29:
        from carn3 import soil_offsets

        dat["carn3_soil_offsets"] = soil_offsets(config["data_root"])[str(gauge)]


def validate_band_region(config, *, metadata_only=False):
    inputs = _load_module(_source_root() / "cartplus_inputs.py")
    region = config.get("region", "CAMELS_US")
    if config.get("model") in (24, 31):
        allowed = (1, 24, 96) if config["model"] == 31 else (1,)
        if config.get("resolution", 1) not in allowed:
            raise ValueError("CaRT27 supports daily, hourly and 15-minute forcing. CaRT24 is daily only.")
        if _daily_terrain_file(config):
            return
    if metadata_only and region in inputs.SUBDAILY_REGIONS:
        return
    if config.get("resolution", 1) not in (1, 24, 96):
        raise ValueError("CaRT+ supports daily, hourly and 15-minute forcing.")
    if region in inputs.TERRAIN_REGIONS:
        root = config.get("data_root")
        if root and (_terrain_root(root, region, config.get("sage_root")) / "cartplus_terrain_bands.csv").is_file():
            return
        raise ValueError(f"Terrain elevation bands are missing for {region}.")
    if region not in inputs.REGIONS and region not in inputs.ATTRIBUTE_REGIONS and region not in inputs.SOURCES:
        raise ValueError(f"No CaRT+ elevation-band source is configured for {region}.")


def band_installation_error(config):
    """Read the elevation source and check band data for selected basins."""
    if not uses_elevation_bands(config):
        return ""
    from csv import Error as CSVError
    from zipfile import BadZipFile

    region = config["region"]
    root = config["data_root"]
    try:
        validate_band_region(config)
        inputs = _load_module(_source_root() / "cartplus_inputs.py")
        from xia_camels_us import project_region, ready

        if _daily_terrain_file(config):
            if not inputs.terrain_bands(root):
                raise ValueError("The terrain elevation band file contains no basins.")
        elif region == "CAMELS_GB" and project_region(root) == region:
            if not ready(root):
                return "Install Xia’s CAMELS-GB files from Project 6."
        elif region == "CAMELS_US":
            inputs.camels_us_band_data(root)
        elif region in inputs.TERRAIN_REGIONS:
            if not inputs.terrain_bands(_terrain_root(root, region, config.get("sage_root"))):
                raise ValueError("The terrain elevation band file contains no basins.")
        elif region in inputs.ATTRIBUTE_REGIONS:
            if not _attribute_rows(root, region, config["sage_root"]):
                raise ValueError("The regional attribute files contain no basins.")
        elif region in inputs.SOURCES and not inputs.regional_bands(root, region):
            raise ValueError("No usable elevation attributes were found.")
        for gauge in config.get("gauges", ()):
            prepare_cartplus_bands(config, gauge, {})
    except (OSError, ValueError, KeyError, IndexError, TypeError,
            EOFError, BadZipFile, CSVError) as error:
        return f"Cannot read elevation bands for {region}. {error}"
    return ""


@lru_cache(maxsize=8)
def _attribute_rows(data_root, region, sage_root):
    from sage_attribute_reader import read

    return read(dict(data_root=data_root, region=region, sage_root=sage_root, resolution=1))


def band_status(data_root, region, resolution, sage_root=None, model=None):
    from xia_camels_us import catalogue, project_region, ready

    if _daily_terrain_file(dict(model=model, data_root=data_root)):
        inputs = _load_module(_source_root() / "cartplus_inputs.py")
        return f"{len(inputs.terrain_bands(data_root)):,} basins in the installed five-band terrain table."
    if region == "CAMELS_GB" and project_region(data_root) == region:
        if not ready(data_root):
            return "Install Xia’s CAMELS-GB files from Project 6."
        count = len(catalogue(data_root))
        return f"{count:,} basins with Xia’s CAMELS-GB elevation bands."
    source = _source_root() / "cartplus_inputs.py"
    if not source.is_file():
        return "CaRT+ support is unavailable in this installation."
    inputs = _load_module(source)
    if region in inputs.SUBDAILY_REGIONS:
        try:
            if region in inputs.SOURCES:
                count = inputs.regional_band_count(data_root, region)
            else:
                rows = _attribute_rows.__wrapped__(data_root, region, sage_root)
                count = sum(inputs.elevation_summary(region, row) is not None for row in rows.values())
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            return f"Elevation coverage unavailable: {error}"
        return f"{count:,} basins with elevation bands."
    if region in inputs.TERRAIN_REGIONS:
        try:
            records = inputs.terrain_bands(_terrain_root(data_root, region, sage_root))
        except (OSError, ValueError, KeyError) as error:
            return f"Terrain elevation bands unavailable: {error}"
        sources = ", ".join(sorted({item[2] for item in records.values()}))
        folder = Path(data_root) / "daily" / "timeseries"
        if region == "HYDRO_CIS":
            daily = {file.stem for file in folder.glob("*.nc")}
        elif region == "HYD_RESPONSES":
            daily = {file.stem.rsplit("_", 1)[-1] for file in folder.glob("HYDRESPONSES_basevars_catchment_*.csv")}
        else:
            from regional_data import catalogue

            try:
                daily = {gauge for gauge, *_ in catalogue(data_root, region, sage_root, resolution=1)}
            except (OSError, ValueError, TypeError, KeyError):
                daily = set()
        message = f"{len(records):,} basins with five terrain bands. Source: {sources}."
        if daily:
            message += f" Daily files and bands found for {len(daily.intersection(records)):,} of {len(daily):,} basins."
            missing = sorted(daily.difference(records))
            if 0 < len(missing) <= 5:
                message += " Missing bands: " + ", ".join(missing) + "."
        return message
    if region in inputs.ATTRIBUTE_REGIONS and sage_root:
        try:
            rows = _attribute_rows.__wrapped__(data_root, region, sage_root)
        except (OSError, ValueError, RuntimeError) as error:
            return f"Elevation coverage unavailable: {error}"
        count = sum(inputs.elevation_summary(region, row) is not None for row in rows.values())
        method = ("elevation percentiles where available, otherwise basin elevation summaries"
                  if region in ("CAMELS_CH", "CAMELS_KR")
                  else "approximation from basin minimum, mean and maximum elevations")
        if region in inputs.SPREAD_REGIONS:
            method = "approximation from basin mean and elevation standard deviation"
        coverage = f"{count:,} of {len(rows):,} attribute basins have elevation data ({method})."
        if region == "CAMELS_DK":
            files = (Path(data_root) / "daily" / "timeseries").glob("CAMELS_DK_obs_based_*.csv")
            local_count = sum(file.is_file() for file in files)
            return f"{coverage} Daily files found for {local_count:,} basins."
        return coverage + " Daily forcing is checked separately."
    if region in inputs.SOURCES:
        try:
            count = inputs.regional_band_count(data_root, region)
        except (OSError, ValueError, RuntimeError) as error:
            return f"Elevation coverage unavailable: {error}"
        return f"{count:,} basins with five bands. " + inputs.band_status(data_root, region, resolution)
    if region == "CAMELS_US":
        import numpy as np

        path = Path(data_root) / "elev_bands671.npz"
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as data:
                    return f"{len(data['ids']):,} basins with installed CAMELS-US elevation data."
            except (OSError, ValueError, KeyError) as error:
                return f"Elevation coverage unavailable: {error}"
        return inputs.band_status(data_root, region, 1)
    if region in ("CAMELS_BR", "CAMELS_COL", "CAMELS_NZ", "HYDRO_CIS", "CAMELS_SE"):
        return "Basin elevation spread is missing. The installed elevation fields cannot define five bands."
    if region in ("CAMELS_IS", "LAMAH_AT", "LAMAH_CE"):
        return "Basin elevation percentiles or minimum and maximum elevations are needed. The installed summary statistics lack these inputs."
    return "Missing a usable basin elevation distribution. Supply elevation percentiles or basin boundaries and a DEM."


def elevation_method_details(config):
    """Explain how the selected dataset supplies CaRT+ snow bands."""
    region = config["region"]
    try:
        validate_band_region(dict(config, resolution=1), metadata_only=True)
    except (OSError, ValueError) as error:
        return f"{region}\n\n{error}"
    inputs = _load_module(_source_root() / "cartplus_inputs.py")
    quantiles = (
        "The 10th, 30th, 50th, 70th and 90th elevation percentiles "
        "represent the centers of five bands. Each band covers 20% of the basin."
    )
    approximation = (
        "A truncated normal distribution uses the basin minimum and maximum "
        "as limits. Its location is adjusted to match the basin mean, capped "
        "at 2% inside either limit. Its scale is 17% of the elevation range. "
        "This approximates the terrain distribution. " + quantiles
    )
    if _daily_terrain_file(config):
        method = "Installed terrain bands are used when available for a basin, with regional elevation data used for other basins."
    elif region == "CAMELS_US":
        method = (
            "The source file provides elevation classes and area fractions. "
            "CaRT+ sorts the classes by elevation and assigns them to five groups "
            "using Xia’s cumulative-area rule. Each group uses the area-weighted "
            "mean elevation and the sum of its class fractions. Fractions sum "
            "to one and can differ from 20%. Empty groups have zero area."
        )
    elif region in inputs.TERRAIN_REGIONS:
        method = (
            "Elevation cells inside each basin boundary are weighted by their "
            "ground area to obtain elevation percentiles. " + quantiles
            + " The raster source is listed in the coverage box and CSV."
        )
    elif region == "CAMELS_AU":
        method = approximation + (
            " If the reported mean is at or below the minimum, Xia’s method "
            "sets the lower limit to the mean minus half the distance from "
            "the mean to the maximum."
        )
    elif region == "CAMELS_FR":
        method = "The five center elevations are read directly from published percentiles. " + quantiles
    elif region == "CAMELSH_US":
        method = approximation
    elif region in inputs.SOURCES:
        anchors = "5th, 50th and 95th" if region in (
            "CAMELS_DE", "CAMELS_DEH", "CAMELS_PL", "CHAMELLION"
        ) else "10th, 50th and 90th"
        method = (
            f"The elevation curve is interpolated from the minimum, {anchors} "
            "percentiles, and maximum. " + quantiles
        )
    elif region in ("CAMELS_CH", "CAMELS_KR"):
        anchors = "10th, 25th, 50th, 75th and 90th" if region == "CAMELS_CH" else "5th and 95th"
        method = (
            f"Where valid, the minimum, {anchors} percentiles, and maximum "
            "are used for linear interpolation. " + quantiles
            + "\n\nIf those percentiles are unavailable or invalid: " + approximation
        )
    elif region in inputs.SPREAD_REGIONS:
        method = (
            "A normal distribution uses the published basin mean elevation "
            "and elevation standard deviation. The reported range checks the "
            "spread but does not set the distribution limits. The resulting "
            "elevations are estimates and can lie outside the true basin range. "
            + quantiles
        )
    else:
        method = approximation
    if region in inputs.ATTRIBUTE_REGIONS - inputs.SPREAD_REGIONS:
        method += " A basin with identical minimum and maximum elevations uses that elevation in all five bands."
    return (
        f"{region}\n\n{method}\n\n"
        "CaRT+ adjusts air temperature by band elevation, simulates "
        "snow processes in each band, and combines the fluxes using the area fractions. "
        "The CSV records the source method used for each basin. "
        "The bands are the same for daily and subdaily forcing when the "
        "basin boundary is unchanged. CaRT+ supports daily, hourly and "
        "15-minute forcing."
    )


def export_elevation_bands(config, destination):
    """Export the actual model inputs, with a source method for each basin."""
    import csv
    from tempfile import NamedTemporaryFile

    import numpy as np

    validate_band_region(dict(config, resolution=1), metadata_only=True)
    inputs = _load_module(_source_root() / "cartplus_inputs.py")
    root, region = config["data_root"], config["region"]
    from xia_camels_us import catalogue, gb_bands, project_region

    if _daily_terrain_file(config):
        terrain = inputs.terrain_bands(root)
        def records_for_selection():
            for gauge in dict.fromkeys([*terrain, *config.get("gauges", ())]):
                if gauge in terrain:
                    yield (gauge, *terrain[gauge])
                else:
                    dat = {}
                    prepare_cartplus_bands(config, gauge, dat)
                    band = dat["cartplus_elevation_bands"]
                    yield gauge, band["elevation_m"], band["area_fraction"], f"{region} elevation data"
        records = records_for_selection()
    elif region == "CAMELS_GB" and project_region(root) == region:
        records = (
            (gauge, gb_bands(root, gauge), np.full(5, .2),
             "Xia’s CAMELS-GB elevation quantiles")
            for gauge, _, _ in catalogue(root)
        )
    elif region == "CAMELS_US":
        with np.load(Path(root) / "elev_bands671.npz", allow_pickle=False) as data:
            gauges = np.char.zfill(data["ids"].astype(str), 8)
        records = (
            (gauge, *inputs.elevation_bands(root, gauge), "CAMELS-US hypsometry grouped using Xia's method")
            for gauge in gauges
        )
    elif region in inputs.TERRAIN_REGIONS:
        records = (
            (gauge, heights, fractions, method)
            for gauge, (heights, fractions, method) in
            inputs.terrain_bands(_terrain_root(root, region, config.get("sage_root"))).items()
        )
    elif region in inputs.SOURCES:
        method = {
            "CAMELS_AU": "Truncated-normal approximation from basin minimum, mean and maximum elevations",
            "CAMELSH_US": "Truncated-normal approximation from basin minimum, mean and maximum elevations",
            "CAMELS_FR": "Published elevation percentiles at the five band centres",
        }.get(region, "Interpolation of published basin elevation percentiles")
        records = (
            (gauge, heights, np.full(5, .2), method)
            for gauge, heights in inputs.regional_bands(root, region).items()
        )
    else:
        rows = _attribute_rows.__wrapped__(root, region, config["sage_root"])
        records = (
            (gauge, heights, np.full(5, .2), method)
            for gauge, row in rows.items()
            for heights, method in [inputs.bands_from_attributes(region, row, with_method=True)]
            if heights is not None
        )
    destination = Path(destination)
    count = 0
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                            dir=destination.parent, suffix=".csv", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(["dataset", "basin_id", "band", "elevation_m",
                             "area_fraction", "source_method"])
            for gauge, heights, fractions, method in records:
                writer.writerows(
                    (region, gauge, band, height, fraction, method)
                    for band, (height, fraction) in enumerate(zip(heights, fractions), 1)
                )
                count += 1
            if not count:
                raise ValueError("No usable elevation bands were found for this dataset.")
        except Exception:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return count


# Bounds for entries marked ln are stored in log coordinates.
PARAMETER_LABELS = {
    "lC": (r"\ln C", "Root-zone capacity", "mm"),
    "X4": (r"X_{4}", "Unit hydrograph time base", "d"),
    "lX3": (r"\ln X_{3}", "Quick-store scale", "mm"),
    "ltau": (r"\ln \tau", "Groundwater residence time", "d"),
    "X2": (r"X_{2}", "Exchange loss coefficient", "mm/d"),
    "rKp": (r"\ln r_{\mathrm{Kp}}", "Relative percolation scale", "–"),
    "TTs": (r"T_{\mathrm{snow}}", "Rain–snow threshold", "°C"),
    "lCF": (r"\ln c_{\mathrm{m}}", "Degree-day melt factor", "mm/d/°C"),
    "SFCF": (r"f_{\mathrm{sc}}", "Snowfall correction factor", "–"),
    "lGam": (r"\ln \mathit{Γ}", "Temperature lapse rate", "°C/km"),
    "wz": (r"w_{\mathrm{z}}", "Near-stream area fraction", "–"),
    "lCz": (r"\ln C_{\mathrm{z}}", "Near-stream capacity", "mm"),
    "ltz": (r"\ln \tau_{\mathrm{z}}", "Near-stream drainage time", "d"),
    "kv": (r"\kappa_{\mathrm{v}}", "Vegetation demand suppression", "–"),
    "lamE": (r"\lambda_{\mathrm{E}}", "Groundwater uptake fraction", "–"),
    "lbP": (r"\ln b", "Root-zone Pareto shape", "–"),
    "lCu": (r"\ln C_{\mathrm{u}}", "Surface layer capacity", "mm"),
    "ltu": (r"\ln \tau_{\mathrm{u}}", "Surface drainage time", "d"),
    "lLc": (r"\ln L_{\mathrm{c}}", "Channel loss capacity", "mm/d"),
    "lCd": (r"\ln C_{\mathrm{d}}", "Mean depression capacity", "mm"),
    "lbd": (r"\ln b_{\mathrm{d}}", "Depression Pareto shape", "–"),
    "lkd": (r"\ln k_{\mathrm{d}}", "Depression seepage coefficient", "1/d"),
    "gR": (r"\gamma", "Connected-area bypass fraction", "–"),
    "lJin": (r"\ln J", "External aquifer inflow", "mm/d"),
    "lks": (r"\ln \kappa_{\mathrm{s}}", "Snow sublimation fraction", "–"),
    "lrfa": (r"\ln r_{\mathrm{p}}", "Snowmelt per unit PET", "–"),
    "lPs": (r"\ln p^{*}", "Reference infiltration capacity", "mm/d"),
    "gie": (r"g_{\mathrm{F}}", "Infiltration sensitivity to wetness", "–"),
    "aF": (r"a_{\mathrm{f}}", "Frost effect on quick release", "–"),
    "k": (r"k", "Quick release shape exponent", "–"),
    "Amin": (r"c_{\mathrm{min}}", "Minimum connected fraction", "–"),
    "lCt": (r"\ln C_{\theta}", "Wetness index capacity", "mm"),
    "ltt": (r"\ln \tau_{\theta}", "Wetness index loss time", "d"),
    "lams": (r"\lambda", "Root-zone connectivity effect", "–"),
    "lamW": (r"\lambda_{\mathrm{W}}", "Groundwater connectivity effect", "–"),
}


def display_parameter(parameter):
    """Resolve internal keys and the two labels saved by older builds."""
    symbol = parameter["symbol"]
    key = symbol
    bounds = (parameter.get("lower"), parameter.get("upper"))
    if symbol == r"g_{\mathrm{F}}" and bounds == (0, 1):
        key = "gR"
    elif symbol == r"\gamma" and bounds == (0, 4):
        key = "gie"
    if key == "k" or key not in PARAMETER_LABELS:
        # CaRT+ and CaRN share this symbol but describe different release laws.
        return parameter
    symbol, description, _ = PARAMETER_LABELS[key]
    return dict(parameter, symbol=symbol, description=description)


def catalogue(resolution=1, *, available_only=False):
    """Return model metadata, optionally limited to installed backends."""
    if resolution not in (1, 24, 96) or not (_source_root() / "parameters.json").is_file():
        return {}
    spec = _parameter_spec()
    parameters = [
        dict(
            symbol=symbol,
            description=description,
            unit=f"log of {unit}" if symbol.startswith(r"\ln ") and unit != "–" else unit,
            lower=1.0 / 24 if name == "X4" else bounds[0],
            upper=bounds[1],
        )
        for group in ("static", "law")
        for name, bounds in spec[group].items()
        for symbol, description, unit in (PARAMETER_LABELS[name],)
    ]
    result = {"18": dict(name="CaRT+ (35 parameters)", states=0,
                         initial_states=[], parameters=parameters)}
    if not available_only or any(
        (cart_root() / name).is_file() for name in ("cart_daily_v2.dll",)
    ):
        from math import log

        bounds = dict(
            lC=(log(25), log(1600)), X4=(1.0 / 24, 6),
            lX3=(log(5), log(1000)), ltau=(log(3), log(1460)),
            X2=(-20, 0), rKp=(log(1/30), log(30)), TTs=(-2.5, 2.5),
            lCF=(log(.5), log(10)), SFCF=(.5, 1.5),
            lGam=(log(3), log(9)),
        )
        cart_symbols = {
            "lC": r"\ln S_{\mathrm{cap}}",
            "ltau": r"\ln \tau_{\mathrm{G}}",
            "rKp": r"\ln r_{\mathrm{kp}}", "TTs": r"T_{0}",
            "lCF": r"\ln f_{\mathrm{dd}}", "SFCF": r"s_{\mathrm{cf}}",
            "lGam": r"\ln \gamma",
        }
        # Physical parameter names follow Table 1 of the numerics paper.
        cart_descriptions = {
            "lC": "Soil capacity", "X4": "Primary hydrograph time base",
            "lX3": "Quick-store storage scale", "ltau": "Groundwater residence time",
            "X2": "Signed exchange coefficient", "rKp": "Percolation multiplier",
            "TTs": "Rain-snow threshold", "lCF": "Degree-day melt factor",
            "SFCF": "Snowfall correction factor", "lGam": "Elevation temperature lapse rate",
        }
        result["19"] = dict(
            name="CaRT", states=0, initial_states=[],
            parameters=[
                dict(symbol=cart_symbols.get(name, symbol), description=cart_descriptions[name],
                     unit=f"log of {unit}" if symbol.startswith(r"\ln ") and unit != "–" else unit,
                     lower=lo, upper=hi)
                for name, (lo, hi) in bounds.items()
                for symbol, description, old_unit in (PARAMETER_LABELS[name],)
                for unit in ("mm/(d °C)" if name == "lCF" else old_unit,)
            ],
        )
    if False:  # Experimental CaRTsplit is archived with private models.
        from copy import deepcopy
        result["20"] = deepcopy(result["19"])
        result["20"]["name"] = "CaRTsplit"
        result["20"]["parameters"].append(dict(
            symbol="f", description="UH1 / quick-store routing fraction",
            unit="-", lower=0.0, upper=1.0,
        ))

    if resolution in (1, 24):
        import cart24_native
        if not available_only or cart24_native.CART27_LIBRARY.is_file():
            result["31"] = cart24_native.catalogue_entry(31)
        if resolution == 1 and (not available_only or cart24_native.LIBRARY.is_file()):
            result["24"] = cart24_native.catalogue_entry()
    return result


def carn4_blend_library():
    from private_features import private_root

    return private_root() / "Models/CARN4/blend.dll"


def carn_library(model=27):
    """Find the optional CARN kernel in a local source installation."""
    from private_features import private_root
    root = private_root()
    if root is None:
        return None
    relative = ("Models/CARN2/carn2_daily.dll" if model == 28
                else "Models/CARN/carn_daily_35.dll")
    path = root / relative
    return path if path.is_file() else None


def cart_root():
    """Return the public baseline model source directory."""
    return _source_root().with_name("cart")


def cart_ode_tolerances(solver):
    """Return the default relative and absolute tolerance for a method."""
    if solver == "analytic_routing":
        return 3e-5, 3e-5  # Experimental; compare with RK2 before calibration.
    return (1e-3, 1e-3) if solver == "rk2" else (1e-8, 1e-10)


def cart_ode_options(config):
    """Validate the settings shared by the GUI and standalone runs."""
    import math
    from numbers import Real

    refinement = config.get("cart_refinement", 16)
    solver = config.get("cart_solver", "dop853")
    default_rtol, default_atol = cart_ode_tolerances(solver)
    rtol = float(config.get("cart_rtol", default_rtol))
    atol = float(config.get("cart_atol", default_atol))
    if (isinstance(refinement, bool) or not isinstance(refinement, Real)
            or not math.isfinite(refinement) or not 1 <= refinement <= (2**31 - 20) // 3
            or int(refinement) != refinement):
        raise ValueError("UH1 cascade stages must be a positive integer.")
    if solver not in ("rk2", "rk23", "dop853", "rk45", "heun_fixed", "euler", "analytic_routing"):
        raise ValueError("Unknown CaRT ODE solver.")
    if not all(math.isfinite(v) and v > 0 for v in (rtol, atol)):
        raise ValueError("ODE tolerances must be finite and positive.")
    options = dict(refinement=int(refinement), solver=solver, rtol=rtol, atol=atol)
    maximum = config.get("cart_max_step")
    minimum = float(config.get("cart_min_step", 0))
    if maximum is None and solver in ("rk45", "heun_fixed", "euler"):
        maximum = 1/96
    if maximum is not None:
        maximum = float(maximum)
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("Maximum/fixed step must be positive, in days.")
        options["max_step"] = maximum
    if not math.isfinite(minimum) or minimum < 0 or (maximum is not None and minimum > maximum):
        raise ValueError("Require 0 <= minimum step <= maximum step.")
    if minimum:
        options["min_step"] = minimum
    return options


@lru_cache(maxsize=2)
def _ode_module(source):
    import sys

    sys.path.insert(0, str(source.parent))
    try:
        return _load_module(source)
    finally:
        sys.path.pop(0)


def simulate_cart(theta, forcing, config, *, sensitivities=True, history_steps=None):
    """Run the baseline with the selected analytic backend."""
    import numpy as np

    if np.shape(theta) != (10,):
        raise ValueError("CaRT requires ten parameters without snow sublimation.")
    model = _load_module(cart_root() / "cart_python.py")
    bands = config["cartplus_bands"]
    weather = np.column_stack(
        (forcing[:, 0], forcing[:, 2], forcing[:, 1],
         config["cartplus_training"])
    )
    if config.get("cart_formulation") == "ode":
        ode = _ode_module(cart_root() / "cart_ode_cpu.py")
        return ode.simulate(
            weather, bands["elevation_m"], bands["area_fraction"], theta,
            jacobian=sensitivities, resolution=config.get("resolution", 1),
            training_only=config.get("cart_training_only", False),
            tail_solver=config.get("cart_tail_solver"),
            tail_rtol=config.get("cart_tail_rtol"),
            tail_atol=config.get("cart_tail_atol"),
            **cart_ode_options(config),
        )
    options = dict(
        mcode=config.get("mcode", 4), resolution=config.get("resolution", 1),
        uniform_input=config.get("cart_uniform_input", False),
    )
    initial = None
    if history_steps is not None:
        if sensitivities or not 0 < history_steps <= len(weather):
            raise ValueError("CaRT historical initialization requires a valid prefix and discharge-only simulation.")
        _, _, initial = model.simulate(
            weather[:history_steps], bands["elevation_m"], bands["area_fraction"],
            theta, return_initial=True, **options,
        )
    return model.simulate(
        weather, bands["elevation_m"], bands["area_fraction"], theta,
        jacobian=sensitivities, initial=initial, **options,
    )



def simulate_cartsplit(theta, forcing, config, *, sensitivities=True):
    """Run 12-parameter CaRT with a fitted routing/exchange fraction."""
    import numpy as np
    native = _ode_module(cart_root() / "cartsplit_cpu.py")
    bands = config["cartplus_bands"]
    weather = np.column_stack((forcing[:, 0], forcing[:, 2], forcing[:, 1],
                               config["cartplus_training"]))
    common = dict(jacobian=sensitivities, resolution=config.get("resolution", 1))
    if config.get("cart_formulation") == "ode":
        return native.simulate_ode(weather, bands["elevation_m"], bands["area_fraction"],
                                   theta, **common, **cart_ode_options(config))
    if config.get("mcode", 4) != 4:
        raise ValueError("CaRTsplit requires the native C++ backend (mcode=4).")
    return native.simulate(weather, bands["elevation_m"], bands["area_fraction"],
                           theta, uniform_input=config.get("cart_uniform_input", True),
                           **common)


def _source_root():
    import sys

    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "cart_runtime" / "CaRTPlus"
    return Path(__file__).resolve().parents[2] / "Native/models/CaRTPlus"


@lru_cache(maxsize=1)
def _parameter_spec():
    import json

    return json.loads((_source_root() / "parameters.json").read_text())


def simulator_inputs(dat):
    config = dict(cartplus_bands=dat["cartplus_elevation_bands"],
                  cartplus_training=dat["train"],
                  cartplus_infiltration_floor=dat.get("cartplus_infiltration_floor", 0.0))
    if "carn3_soil_offsets" in dat:
        config["carn3_soil_offsets"] = dat["carn3_soil_offsets"]
    return config


def simulate(theta, forcing, config, *, sensitivities=True, keep_tangents=False,
             history_steps=None, uniform_library=None, aquifer_blend=None, named=False):
    import numpy as np

    if named and (
        not sensitivities or config.get("mcode", 4) != 4
        or config.get("cart_formulation") == "ode"
        or config.get("_carn") or config.get("_carn_model") is not None
    ):
        raise ValueError("CaRT+ named outputs require the native sequential CPU solver.")

    root = _source_root()
    cpu = _load_module(root / "cartplus_cpu.py")
    inputs = _load_module(root / "cartplus_inputs.py")
    spec = _parameter_spec()
    names = [*spec["static"], *spec["law"]]
    carn_model = config.get("_carn_model", 27 if config.get("_carn") else None)
    carn2 = carn_model == 28
    if carn2:
        names.extend(("aquifer_blend", "aquifer_threshold"))
    values = dict(zip(names, theta, strict=True))

    # CaRN-2 reuses the residence-time slot for ln(k_g).
    parameters = inputs.physical_parameters(values, values, spec["shared"])
    if carn2:
        parameters = np.append(parameters, [values[name] for name in names[-2:]])
    if aquifer_blend is not None:
        if not 0 <= aquifer_blend <= 1:
            raise ValueError("Aquifer quadratic fraction must be between zero and one.")
        parameters = np.append(parameters, aquifer_blend)
    bands = config["cartplus_bands"]
    weather = np.column_stack(
        (forcing[:, 0], forcing[:, 2], forcing[:, 1],
         config["cartplus_training"])
    )
    if carn_model is not None:
        library = carn_library(carn_model)
        if library is None or config.get("resolution", 1) != 1:
            raise ValueError("CaRN and CaRN-2 require their private native library and daily forcing.")
        calibrated_only = not carn2
        output, jac = cpu.simulate(
            library, weather, bands["elevation_m"], bands["area_fraction"],
            parameters, jacobian=sensitivities, calibrated_only=calibrated_only,
            physical_count=44 if carn2 else 42,
            infiltration_floor=config.get("cartplus_infiltration_floor", 0.0),
            history_steps=history_steps,
        )
        q = output[:, 0]
    elif config.get("cart_formulation") == "ode":
        ode = _ode_module(root / "cartplus_continuous_cpu.py")
        calibrated_only = True
        q, jac = ode.simulate(
            weather, bands["elevation_m"], bands["area_fraction"], parameters,
            jacobian=sensitivities, resolution=config.get("resolution", 1),
            infiltration_floor=config.get("cartplus_infiltration_floor", 0.0),
            calibrated_only=True, keep_tangents=keep_tangents,
            **cart_ode_options(config),
        )
    else:
        mcode = config.get("mcode", 4)
        uniform = config.get("cart_uniform_input", False)
        calibrated_library = uniform_library or root / (
            "cartplus_uniform_f986af2_stable_35.dll" if uniform
            else "cartplus_cpu_calibrated.dll"
        )
        if uniform and mcode == 4 and not calibrated_library.is_file():
            raise FileNotFoundError(
                "Build the Xia uniform-input library with CaRTPlus/build_uniform.py."
            )
        calibrated_only = (mcode == 4 and calibrated_library.is_file()
                           and aquifer_blend is None)
        library = (
            calibrated_library if calibrated_only or aquifer_blend is not None
            else root / "cartplus_cpu_optimized.dll"
        )
        if not library.is_file():
            library = root / "cartplus_cpu.dll"
        output, jac = cpu.simulate(
            library, weather, bands["elevation_m"],
            bands["area_fraction"], parameters, jacobian=sensitivities,
            infiltration_floor=config.get("cartplus_infiltration_floor", 0.0),
            resolution=config.get("resolution", 1),
            mcode=mcode, calibrated_only=calibrated_only,
            uniform_input=uniform, history_steps=history_steps,
            physical_count=len(parameters),
            differentiate_spinup=uniform and mcode == 4 and uniform_library is None,
        )
        q = output[:, 0]
    if jac is None:
        return q, None
    columns = {}
    column = 0
    for index, (group, name, multiplier) in enumerate(inputs.PARAMETER_MAP):
        if group != 2:
            scale = 1.0 if multiplier is None else parameters[index]
            columns[name] = jac[:, column if calibrated_only else index] * scale
            column += 1
    if carn2:
        columns.update(zip(names[-2:], jac[:, -2:].T))
    ordered = [columns[name] for name in names]
    if aquifer_blend is not None:
        ordered.append(jac[:, -1])
    q_jac = np.column_stack(ordered)
    if not named:
        return q, q_jac
    swe, slopes = _sequential_swe(
        weather, bands, parameters[:6], config.get("resolution", 1), uniform
    )
    swe_jac = np.zeros_like(q_jac)
    for index, (group, name, multiplier) in enumerate(inputs.PARAMETER_MAP[:6]):
        if group != 2:
            scale = 1.0 if multiplier is None else parameters[index]
            swe_jac[:, names.index(name)] = slopes[:, index] * scale
    return {"Q": q, "SWE": swe}, {"Q": q_jac, "SWE": swe_jac}


def _sequential_swe(weather, bands, parameters, resolution, uniform):
    """Replay the sequential snow balance and its six physical tangents."""
    import numpy as np

    threshold, degree_day, correction, sublimation, pet_melt, lapse = parameters
    degree_day /= resolution
    area = np.asarray(bands["area_fraction"])
    elevation = np.asarray(bands["elevation_m"])
    height = (elevation - area @ elevation) / 1000.0
    swe = np.zeros(len(weather))
    slopes = np.zeros((len(weather), 6))
    precip, temperature, pet = weather[:, :3].T
    for fraction, offset in zip(area, height, strict=True):
        warm = temperature - lapse * offset - threshold
        cold = warm < 0
        snowfall = np.where(cold, correction * precip, 0)
        sub = sublimation * pet
        melt = np.where(cold, 0, degree_day * warm + pet_melt * pet)
        inputs = np.column_stack((
            np.where(cold, 0, degree_day),
            np.where(cold, 0, -warm / resolution),
            np.where(cold, precip, 0),
            -pet,
            np.where(cold, 0, -pet),
            np.where(cold, 0, degree_day * offset),
        ))
        snow = 0.0
        tangent = np.zeros(6)
        for day in range(len(weather)):
            snow += snowfall[day]
            if uniform:
                demand = sub[day] + melt[day]
                depleted = demand > snow
                snow = max(snow - demand, 0)
            else:
                snow -= min(sub[day], snow)
                depleted = melt[day] >= snow
                snow -= min(melt[day], snow)
            if depleted:
                tangent.fill(0)
            else:
                tangent += inputs[day]
            swe[day] += fraction * snow
            slopes[day] += fraction * tangent
    return swe, slopes


def implementation_record(config):
    """Identify the actual native library used by this run."""
    import hashlib
    model = config["model"]
    settings = config.get("model_config", {})
    if (model in (19, 31) and settings.get("cart_formulation") == "ode"
            and settings.get("cart_solver") == "analytic_routing"):
        if model == 19:
            path = cart_root() / "carta_ode.dll"
        else:
            from cart24_native import CART27_ODE_LIBRARY
            path = CART27_ODE_LIBRARY.with_name("cartaplus_ode.dll")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        options = cart_ode_options(settings)
        rt, at = options["rtol"], options["atol"]
        candidate = path.with_name(path.name.replace("_ode.dll", "_static_ode.dll"))
        split = bool(settings.get("cart_training_only"))
        tail_solver = settings.get("cart_tail_solver") or "dop853"
        tail_rt = settings.get("cart_tail_rtol") or min(rt, 1e-8)
        tail_at = settings.get("cart_tail_atol") or min(at, 1e-10)
        use_static = (candidate.is_file() and config.get("resolution", 1) in (1, 24)
            and options["refinement"] == 16 and rt == at and rt in (1e-3, 3e-4)
            and options.get("max_step", 1e100) == 1e100
            and options.get("min_step", 0) == 0
            and not settings.get("cart_active_tangents_only", False)
            and (not split or (tail_solver in ("rk2", "analytic_routing")
                and tail_rt == rt and tail_at == at)))
        joint = candidate if use_static else path
        joint_digest = hashlib.sha256(joint.read_bytes()).hexdigest()
        return dict(library=joint.name, sha256=joint_digest, joint_sha256=joint_digest,
                    discharge_sha256=digest, method="analytic_routing",
                    discharge_library=path.name, dense_fallback_library=path.name,
                    dense_fallback_sha256=digest,
                    joint_dispatch="fixed_size_with_dense_fallback" if use_static else "dense",
                    variant="CaRTA" if model == 19 else "CaRTA+",
                    training_only=split,
                    derivative="analytic forward sensitivities",
                    sensitivity_scope=("through_last_training_interval"
                        if settings.get("cart_training_only") else "full_record"),
                    **(dict(tail_solver=settings.get("cart_tail_solver") or "dop853",
                            tail_rtol=settings.get("cart_tail_rtol") or min(cart_ode_options(settings)["rtol"], 1e-8),
                            tail_atol=settings.get("cart_tail_atol") or min(cart_ode_options(settings)["atol"], 1e-10))
                       if settings.get("cart_training_only") else {}))
    if (model in (19, 31) and settings.get("cart_formulation") == "ode"
            and settings.get("cart_training_only")):
        from cart_cpu_selection import (selected_cart_library,
                                        selected_training_library, eligible_ode, sha)
        if model == 19:
            portable = cart_root() / "cart_numerics_v1.dll"
            joint = portable.with_name("cart_training_only_v2.dll")
        else:
            from cart24_native import CART27_ODE_LIBRARY
            portable = CART27_ODE_LIBRARY
            joint = portable.with_name("cart27_training_only_v2.dll")
        options = cart_ode_options(settings)
        eligible = eligible_ode(config.get("resolution", 1), options["solver"],
            options["rtol"], options["atol"], options["refinement"],
            options.get("max_step"), options.get("min_step", 0))
        discharge = selected_cart_library(portable, False, eligible)
        tail_solver = settings.get("cart_tail_solver") or "dop853"
        tail_rtol = settings.get("cart_tail_rtol") or min(options["rtol"], 1e-8)
        tail_atol = settings.get("cart_tail_atol") or min(options["atol"], 1e-10)
        joint = selected_training_library(portable, joint, eligible,
            options["solver"], tail_solver, tail_rtol, tail_atol)
        return dict(library=joint.name, sha256=sha(joint), joint_sha256=sha(joint),
                    discharge_sha256=sha(discharge), method=options["solver"],
                    sensitivity_scope="through_last_training_interval",
                    tail_solver=settings.get("cart_tail_solver") or "dop853",
                    tail_rtol=settings.get("cart_tail_rtol") or min(options["rtol"], 1e-8),
                    tail_atol=settings.get("cart_tail_atol") or min(options["atol"], 1e-10))
    if model == 31:
        from cart24_native import CART27_LIBRARY, CART27_ODE_LIBRARY

        ode = settings.get("cart_formulation") == "ode"
        library = CART27_ODE_LIBRARY if ode else CART27_LIBRARY
        record = dict(library=library.name, sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                      method=cart_ode_options(settings)["solver"] if ode else "uniform",
                      parameterization="CaRT27", connectivity="theta",
                      steps_per_day=config.get("resolution", 1))
        return _cpu_implementation_record(record, library, config, settings, ode, True)
    if model == 24 and settings.get("cart_formulation") == "ode":
        from cart24_native import ODE_LIBRARY

        return dict(library=ODE_LIBRARY.name, sha256=hashlib.sha256(ODE_LIBRARY.read_bytes()).hexdigest(),
                    method=cart_ode_options(settings)["solver"], parameterization="CaRT24")
    if model in (25, 26):
        from carn3 import linear_library

        path = linear_library() if model == 25 else carn4_blend_library()
        return dict(library=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    method="uniform", parameterization="CaRN-4 full 35" if model == 25 else "CaRN-4",
                    groundwater="linear" if model == 25 else "linear–quadratic blend")
    if model == 29:
        if settings.get("carn3_linear_aquifer"):
            import carn3

            path = carn3.linear_library()
            return dict(library=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        method="uniform", parameterization="CaRN-3 soil-anchored 25",
                        groundwater="linear")
        record = implementation_record(dict(config, model=18, mcode=4,
                                            model_config={"cart_uniform_input": True}))
        scaling = "soil-anchored" if settings.get("carn3_soil_scaling", True) else "unanchored"
        allocation = "revised" if settings.get("carn3_revised_allocation") else "initial"
        return dict(record, parameterization=f"CaRN-3 {scaling} 25",
                    allocation=allocation)
    if model in (27, 28):
        path = carn_library(model)
        if path is None:
            raise FileNotFoundError("The selected private CaRN library is missing.")
        return dict(library=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    method="daily sequential", derivative="analytic forward sensitivities")
    if model == 20:
        name = ("cartsplit_ode.dll" if settings.get("cart_formulation") == "ode"
                else "cartsplit_daily.dll")
        path = cart_root() / name
        return dict(library=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    method=(settings.get("cart_solver", "dop853")
                            if settings.get("cart_formulation") == "ode"
                            else ("uniform" if settings.get("cart_uniform_input", True) else "legacy")),
                    derivative="CaRTsplit: fitted routing and exchange fraction")
    configured = False
    root = cart_root() if model == 19 else _source_root()
    if settings.get("cart_formulation") == "ode":
        options = cart_ode_options(settings)
        configured = "max_step" in options or options.get("min_step",0) != 0
        if model == 19:
            name = fallback = "cart_numerics_v1.dll"
        else:
            name = "cartplus_numerics_v1_35.dll" if configured else "cartplus_continuous_cpu_35_v3.dll"
            fallback = "cartplus_continuous_cpu_35.dll"
        entry = options["solver"]
    elif config.get("mcode",4) != 4:
        return dict(backend="Python reference",scheme=settings.get("cart_uniform_input",False))
    elif model == 19:
        name = fallback = "cart_daily_v2.dll"
        entry = "cart_uniform" if settings.get("cart_uniform_input",False) else "cart_daily"
    else:
        name = "cartplus_uniform_f986af2_stable_35.dll" if settings.get("cart_uniform_input",False) else "cartplus_cpu_calibrated.dll"
        fallback = "cartplus_cpu_optimized.dll"
        entry = "uniform" if settings.get("cart_uniform_input",False) else "legacy"
    path = root/name
    if not path.is_file() and not configured and not settings.get("cart_uniform_input", False):
        path = root/fallback
    if not path.is_file() and settings.get("cart_formulation") == "ode":
        name = "cart_numerics_v1.dll" if model == 19 else "cartplus_numerics_v1_35.dll"
        path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"CaRT native library missing: {path.name}")
    record = dict(library=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),method=entry)
    if model == 19:
        return _cpu_implementation_record(record, path, config, settings,
            settings.get("cart_formulation") == "ode", settings.get("cart_uniform_input",False))
    return record


def _cpu_implementation_record(record, portable, config, settings, ode, uniform):
    """Record distinct native hashes for discharge-only and joint workloads."""
    from cart_cpu_selection import selected_cart_library, eligible_ode, sha
    resolution = settings.get("resolution", config.get("resolution", 1))
    if ode:
        options = cart_ode_options(settings)
        eligible = eligible_ode(resolution, options['solver'], options['rtol'], options['atol'],
                                options['refinement'], options.get('max_step'), options.get('min_step',0))
    else:
        eligible = resolution == 1 and uniform
    joint = selected_cart_library(portable, True, eligible)
    discharge = selected_cart_library(portable, False, eligible)
    if joint != portable or discharge != portable:
        record.update(joint_sha256=sha(joint), discharge_sha256=sha(discharge),
                      joint_cpu_profile=joint.parent.name if joint != portable else 'portable',
                      discharge_cpu_profile=discharge.parent.name if discharge != portable else 'portable')
    return record
