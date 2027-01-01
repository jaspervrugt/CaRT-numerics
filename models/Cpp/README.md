# C++: CaRT and CaRT+

Ten CaRT parameters; 27 catchment plus ten shared CaRT+ parameters.
The sequential and RK2-AR implementations are those of the paper.
See ../../docs/LANGUAGE_IMPLEMENTATIONS.md for coordinate details.
Use tests/prepare_replay.py from the archive root for the original
experiment drivers; input forcing data are not redistributed.

## Entry points

Use the sequential exports `cart_uniform` and `cart27_daily`.
The latter returns four flux columns; its first column is discharge.
The coupled exports are `cart_configured_run` and
`cartplus_configured_run`. See the file headers and source-level ABI.

For Windows MinGW-w64, the measured sparse build uses C++17, -O3,
-march=x86-64-v3, -ffp-contract=off, CART_FAST_SCALAR,
CART_REUSE_STAGES, CART_UNINIT_CHAIN, CART_UNROLL_DOP,
CART_ANALYTIC_MODEL and CART_STATIC_HYBRID. Also use CART_STAGE_MAJOR
for CaRT and CART27_ODE and CART_PRECOMPUTE_EXACT for CaRT+.
The build_hybrid.py driver in the generated replay workspace records
these flags. Use build_all_solvers.py for fully numerical routing.

## Files

- `CaRT/cart_sequential.cpp`
- `CaRT/cart_ode.cpp`
- `CaRT/LICENSE`
- `CaRTPlus/cartplus_sequential.cpp`
- `CaRTPlus/cart27.json`
- `CaRTPlus/cart27_uniform.hpp`
- `CaRTPlus/cart_analytic_routing.hpp`
- `CaRTPlus/cartplus_catchment.hpp`
- `CaRTPlus/cartplus_continuous.cpp`
- `CaRTPlus/cartplus_dop853.hpp`
- `CaRTPlus/cartplus_routing.hpp`
- `CaRTPlus/cartplus_runge_kutta.hpp`
- `CaRTPlus/cartplus_snow.hpp`
- `CaRTPlus/cartplus_stores.hpp`
- `CaRTPlus/cartplus_tangent.hpp`
- `CaRTPlus/cartplus_zone.hpp`
- `CaRTPlus/LICENSE`
- `diagnostic_hooks.hpp`
- `rk2_ar/cart_rk2_ar.cpp`
- `rk2_ar/cartplus_rk2_ar.cpp`
- `rk2_ar/sparse_runge_kutta.hpp`
- `rk2_ar/static_jet.hpp`
