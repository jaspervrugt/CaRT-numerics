# Python: CaRT and CaRT+

Ten CaRT parameters; 27 catchment plus ten shared CaRT+ parameters.
The sequential and RK2-AR implementations are those of the paper.
See ../../docs/LANGUAGE_IMPLEMENTATIONS.md for coordinate details.
Use tests/prepare_replay.py from the archive root for the original
experiment drivers; input forcing data are not redistributed.

## Entry points

Requires NumPy and SciPy. Add sequential/ or rk2_ar/ to sys.path.
Call current_sequential_python.simulate(model, f, z, a, p,
jacobian=True) for the sequential maps (model is CaRT or CaRTplus).
Call cart_rk2_ar.simulate(f, z, a, p, plus=True, jacobian=True)
for the optimized vector-routing kernel. Use plus=False for CaRT.

## Files

- `rk2_ar/cart_rk2_ar.py`
- `rk2_ar/python_sparse_ar.py`
- `rk2_ar/python_vector_route.py`
- `sequential/cartplus_python.py`
- `sequential/cartplus_uniform_python.py`
- `sequential/current_sequential_python.py`
