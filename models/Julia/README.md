# Julia: CaRT and CaRT+

Ten CaRT parameters; 27 catchment plus ten shared CaRT+ parameters.
The sequential and RK2-AR implementations are those of the paper.
See ../../docs/LANGUAGE_IMPLEMENTATIONS.md for coordinate details.
Use tests/prepare_replay.py from the archive root for the original
experiment drivers; input forcing data are not redistributed.

## Entry points

Include sequential/cart_sequential.jl for the sequential module.
Include rk2_ar/cart_rk2_ar.jl for SparseCaRT.simulate_cart and
SparseCaRT.simulate_cartplus. Both use Julia-native numerical routines.
See the entry point docstrings for seeds and integration options.

## Files

- `rk2_ar/analytic_cascade.jl`
- `rk2_ar/cart_ode.jl`
- `rk2_ar/cartplus_ode.jl`
- `rk2_ar/cart_rk2_ar.jl`
- `rk2_ar/dop853_coefficients.jl`
- `rk2_ar/integration.jl`
- `rk2_ar/rk2_ar.jl`
- `rk2_ar/sparse_jet.jl`
- `sequential/benchmark_sequential.jl`
- `sequential/integration.jl`
- `sequential/cart_sequential.jl`
