# Canonical model implementations

The release uses ten CaRT parameters and 27 catchment plus ten shared
CaRT+ parameters. The coupled CaRT+ kernel uses 42 native lanes mapped
to 37 public coordinates. This is not a 42-parameter calibrated model.

Daily inputs: N rows of P (mm), T (deg C), PET (mm), and training mask;
five band elevations (m), area fractions and packed model coordinates.
CaRT returns 10 native analytical columns, CaRT+ sequential 37 and
CaRT+ RK2-AR 42 native columns. The required external parameter
transformation maps the native CaRT+ columns to the 37 model parameters.

All paths below are relative to the archive root. Set
B = benchmarks/cart_numerics and A = B/cart_sparse_languages/rk2_ar.

| Language | Sequential CaRT / CaRT+ | RK2-AR CaRT / CaRT+ |
| --- | --- | --- |
| C++ | Native/models/cart/cart_daily.cpp; Native/models/CaRT24/cart27.cpp (-DCART27) | B/cart_static/cart_static.cpp and cartplus_static.cpp, native primal kernels in Native/models |
| Python | B/current_sequential_python.py | A/python_sparse_ar.py with A/python_vector_route.py |
| MATLAB | B/current_matlab/cart_sequential.m and SeqDual.m | A/matlab/cart_matrix_sim.m, cart_vector_ar.m, cartplus_vector_ar.m and integrate_vector_ar.m |
| Julia | B/current_julia/SequentialCaRT.jl | A/julia/coupled_cart.jl and included kernels |
| Fortran | B/current_fortran/cart_sequential.f90 | A/fortran/cart/sparse.f90 and A/fortran/cartplus/sparse.f90 |
| R | B/current_r/sequential.R | A/r_matrix_ar.r |

C++ uses fixed structural supports and separate discharge-only primal
and tangent-enabled builds. Julia and Fortran use compact sensitivities.
Python uses compact supports with a vectorized routing operator. MATLAB
and R use vectorized numerical matrices, not identical sparse storage.

Use RK2-AR with equal tolerances of 0.001, 16 primary and 32 symmetric
cascade stages for the language comparison. Keep original packed
coordinates and seed maps; do not decode them twice. Driver inputs
and output layouts are documented by their headers and paper SI.

The historical queue scripts expect SAGEhydrology dependencies and
original CAMELS fixtures. The data are not redistributed. Use new
output directories and do not overwrite published timing records.
Only one canonical implementation of each model/formulation/language
is included; shared helper modules are retained. Earlier comparative
or educational source variants and duplicate snapshots are omitted.
Some analysis scripts refer to separate SAGE experiments and may need
the original research environment. See data/DATA_LICENSES.md.

The six-language saved output verification is independent of the code
formatting and is available at language_comparison/verify_table4.py.
