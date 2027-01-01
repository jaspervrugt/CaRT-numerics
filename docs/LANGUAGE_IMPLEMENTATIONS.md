# Canonical model implementations

Only the ten-parameter CaRT and 27+10-parameter CaRT+ models of the
paper are distributed. The coupled CaRT+ internal layout has 42 native
slots; the five fixed slots are not extra fitted parameters. The
parameter/seed transformation maps native derivatives to 37 public
coordinates.

The six language folders contain the standalone model kernels. Both
sequential and coupled ODE forms are retained, and the C++ coupled
solver supports the other numerical routing modes studied in the paper.

| Language | Sequential | Coupled RK2-AR |
| --- | --- | --- |
| [C++](../models/Cpp/README.md) | CaRT/cart_sequential.cpp, CaRTPlus/cartplus_sequential.cpp | rk2_ar/cart_rk2_ar.cpp, cartplus_rk2_ar.cpp |
| [Python](../models/Python/README.md) | sequential/cart_sequential.py | rk2_ar/cart_rk2_ar.py |
| [MATLAB](../models/MATLAB/README.md) | sequential/cart_sequential.m | rk2_ar/cart_rk2_ar.m |
| [Julia](../models/Julia/README.md) | sequential/cart_sequential.jl | rk2_ar/cart_rk2_ar.jl |
| [Fortran](../models/Fortran/README.md) | sequential/cart_sequential.f90 | rk2_ar/cart/cart_rk2_ar.f90, rk2_ar/cartplus/cartplus_rk2_ar.f90 |
| [R](../models/R/README.md) | sequential/cart_sequential.R | rk2_ar/cart_rk2_ar.R |

Daily forcing: N rows of P (mm), T (deg C), PET (mm), and training mask;
five band elevations (m), area weights, and packed model coordinates.
CaRT returns ten derivative columns, CaRT+ sequential 37 and CaRT+
RK2-AR 42 native columns before applying the public coordinate map.

Use RK2-AR with equal tolerances of 0.001 and 16 primary and 32
symmetric routing stages for the measured language comparison.
C++ uses fixed structural supports and separate primal/tangent builds.
Julia and Fortran use compact sensitivities. Python uses compact
supports with vectorized routing. MATLAB and R use vectorized matrices.

For paper experiment replay create a separate local workspace:

    python tests/prepare_replay.py C:/workspace/cart-replay

The generated workspace reconstructs the recorded paths from the one
canonical source tree; no source snapshots are shipped. This is a
Windows-oriented replay aid, not a fully portable runner. Install the
matching SAGEhydrology software and expose its Python/python,
Python/gui_python, Native/models/cart and Native/models/CaRTPlus
directories on PYTHONPATH. Dataset loaders, GUI wrappers, SITE training
infrastructure, and private tracking support are external dependencies.
The original CAMELS input data are not redistributed. Read data/README.md
and docs/ENVIRONMENT.md before running the experiment drivers.

Use new outputs to avoid overwriting the archived numerical results.
The independent saved-result verifier is
language_comparison/verify_table4.py.
