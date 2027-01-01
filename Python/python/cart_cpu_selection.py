"""Local CaRT CPU selection, deliberately limited to validated solver modes."""
from functools import lru_cache
import json
from pathlib import Path
import os
import sys
from native_cpu_selection import fingerprint, sha
from native_sources import library_directory

ROOT = Path(__file__).resolve().parents[2]
PATHS = {'cart_daily_v2.dll':'cart/cart_daily_v2.dll',
         'cart_numerics_v1.dll':'cart/cart_numerics_v1.dll',
         'cart27_daily.dll':'CaRTPlus/cart27_daily.dll',
         'cart27_ode.dll':'CaRTPlus/cart27_ode.dll'}

@lru_cache(maxsize=1)
def selection():
    root = library_directory().resolve()
    try:
        m = json.loads((root/'cart_cpu_profile_selection.json').read_text(encoding='utf-8'))
        if m['version'] != 1 or m['machine'] != fingerprint(): return {}
        result = {}
        for name, modes in m['selected'].items():
            if name not in PATHS: continue
            portable = ROOT/'Native/models'/PATHS[name]
            if sha(portable) != m['baseline'][name]: continue
            for mode, profile in modes.items():
                if profile not in ('o3','avx2_strict','native_strict',
                                   'ode_exact_avx2','ode_exact_native'): continue
                candidate = root/'cart_cpu_profiles'/profile/name
                if sha(candidate) == m['profiles'][profile][name]:
                    result[name, mode] = candidate
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return {}

def selected_cart_library(portable, jacobian, eligible=True):
    portable = Path(portable)
    if (not eligible or sys.platform != 'win32' or getattr(sys,'frozen',False)
            or os.environ.get('SAGE_PORTABLE_BACKEND') == '1'): return portable
    if portable.name not in PATHS or portable.resolve() != (ROOT/'Native/models'/PATHS[portable.name]).resolve():
        return portable
    mode = 'joint' if jacobian else 'q'
    if isinstance(eligible, str):
        mode = f'{eligible}:{mode}'
    return selection().get((portable.name, mode), portable)

def eligible_ode(resolution, solver, rtol, atol, refinement, max_step, min_step):
    if refinement != 16 or max_step is not None:
        return False
    if resolution == 24:
        if solver == 'rk2' and rtol == 1e-3 and atol == 1e-3 and min_step == 0:
            return 'rk2_hourly_0'
        return False
    if resolution != 1:
        return False
    if solver == 'dop853' and rtol == 1e-8 and atol == 1e-10 and min_step == 0:
        return True
    if solver == 'rk2' and rtol == 1e-3 and atol == 1e-3:
        if min_step == 0: return 'rk2_0'
        if min_step == 1e-6: return 'rk2_1e-6'
    # The stricter daily CaRT+ training mode has its own validation
    # record. Do not select this build for untested step limits.
    if solver == 'rk2' and rtol == 1e-4 and atol == 1e-4:
        if min_step == 0: return 'rk2_1e-4_0'
    return False


def selected_training_library(portable, fallback, eligible, solver,
                              tail_solver, tail_rtol, tail_atol):
    """Use a verified local split ABI for validated tail settings."""
    strict_tail = (tail_solver, tail_rtol, tail_atol) == ('dop853', 1e-8, 1e-10)
    rk2_tail = (solver == 'rk2' and
                (tail_solver, tail_rtol, tail_atol) == ('rk2', 1e-3, 1e-3))
    if eligible == 'rk2_hourly_0':
        if not rk2_tail:
            return fallback
        candidate = selected_cart_library(portable, True, 'split_hourly_rk2')
        return fallback if candidate == portable else candidate
    if (eligible not in (True, 'rk2_0') or solver not in ('dop853','rk2')
            or not (strict_tail or rk2_tail)):
        return fallback
    candidate = selected_cart_library(portable, True, 'split_'+solver)
    return fallback if candidate == portable else candidate
