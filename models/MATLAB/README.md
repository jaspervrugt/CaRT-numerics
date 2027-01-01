# MATLAB: CaRT and CaRT+

Ten CaRT parameters; 27 catchment plus ten shared CaRT+ parameters.
The sequential and RK2-AR implementations are those of the paper.
See ../../docs/LANGUAGE_IMPLEMENTATIONS.md for coordinate details.
Use tests/prepare_replay.py from the archive root for the original
experiment drivers; input forcing data are not redistributed.

## Entry points

Add sequential/ and rk2_ar/ to the MATLAB path. Call
`[q,J] = cart_sequential(f,z,a,par,true,seed)` for sequential maps or
`[q,J] = cart_matrix_sim(f,z,a,p,plus,0.001,0.001,true)`.
Use plus=false for CaRT; true for CaRT+. See function headers.

## Files

- `rk2_ar/bench_matrix_matlab.m`
- `rk2_ar/cart_matrix_sim.m`
- `rk2_ar/cart_vector_ar.m`
- `rk2_ar/cartplus_vector_ar.m`
- `rk2_ar/integrate_vector_ar.m`
- `rk2_ar/test_matrix_matlab_ar.m`
- `sequential/benchmark_sequential.m`
- `sequential/cart_sequential.m`
- `sequential/SeqDual.m`
