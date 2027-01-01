# Model implementations

- [C++](Cpp/README.md)
- [Python](Python/README.md)
- [MATLAB](MATLAB/README.md)
- [Julia](Julia/README.md)
- [Fortran](Fortran/README.md)
- [R](R/README.md)

Each directory contains the paper model algorithms, not legacy models.

Primary filenames are `cart_sequential` and `cart_rk2_ar`, with
`cartplus_sequential` and `cartplus_rk2_ar` where separate model
sources are needed. Extensions follow each language.
Support routines retain descriptive filenames. The paper
replay helper reconstructs recorded driver paths.
