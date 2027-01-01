# Fortran: CaRT and CaRT+

Ten CaRT parameters; 27 catchment plus ten shared CaRT+ parameters.
The sequential and RK2-AR implementations are those of the paper.
See ../../docs/LANGUAGE_IMPLEMENTATIONS.md for coordinate details.
Use tests/prepare_replay.py from the archive root for the original
experiment drivers; input forcing data are not redistributed.

## Entry points

Each coupled model has its own RK2-AR source, dop853.inc and benchmark.f90.
Compile within the respective directory with gfortran, -O3,
-march=x86-64-v3, -ffp-contract=off, -cpp, -ffree-line-length-none.
Use the compile-time NLANE value 10 or 42 for joint runs, zero for
primal-only builds. See the run scripts and benchmark headers.
The sequential driver links three instantiations with NLANE=0,10,37
and SEQ_MOD=seq_primal,seq_tangent10,seq_tangent37 respectively.

## Files

- `rk2_ar/cart/benchmark.f90`
- `rk2_ar/cart/dop853.inc`
- `rk2_ar/cart/cart_rk2_ar.f90`
- `rk2_ar/cartplus/benchmark.f90`
- `rk2_ar/cartplus/dop853.inc`
- `rk2_ar/cartplus/cartplus_rk2_ar.f90`
- `sequential/benchmark_sequential.f90`
- `sequential/cart_sequential.f90`
