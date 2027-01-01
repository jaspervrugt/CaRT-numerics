# R: CaRT and CaRT+

Ten CaRT parameters; 27 catchment plus ten shared CaRT+ parameters.
The sequential and RK2-AR implementations are those of the paper.
See ../../docs/LANGUAGE_IMPLEMENTATIONS.md for coordinate details.
Use tests/prepare_replay.py from the archive root for the original
experiment drivers; input forcing data are not redistributed.

## Entry points

Source sequential/cart_sequential.R and call simulate_sequential.
Source rk2_ar/cart_rk2_ar.R and call cart_matrix_sim with
joint=TRUE for sensitivities. Both are base-R models with no native
binding. The coupled solver detects the model from parameter count.

## Files

- `rk2_ar/cart_rk2_ar.R`
- `sequential/benchmark_sequential.R`
- `sequential/cart_sequential.R`
