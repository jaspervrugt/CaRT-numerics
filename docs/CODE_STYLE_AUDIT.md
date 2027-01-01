# Source readability audit, 31 December 2026

The canonical model source and selected benchmark drivers were formatted
to a maximum of 76 characters per line, with expanded compact statements
and revised argument documentation in the principal entry points.
A full manual review of every internal helper and every historical
analysis script is not represented by this audit.

The saved 144 language workloads and 432 warmed repetitions were not
rerun. Short before/after tests used identical local benchmark inputs
and exact array equality, not a tolerance.

| Language | RK2-AR | Sequential |
| --- | --- | --- |
| C++ | Both models exact Q and J after rebuild | CaRT exact Q/J; CaRT+ compiled and preprocessed tokens identical; direct replay incomplete |
| Python | Both models exact Q and J | Both models exact Q and J |
| MATLAB | Both models exact Q and J (author's desktop) | Both models exact Q and J (author's desktop) |
| Julia | Both models exact Q and J | Both models exact Q and J |
| R | Both models exact Q and J | Both models exact Q and J |
| Fortran | Both models exact Q and J after rebuild | Compiled; preprocessed tokens identical; fresh executable blocked by Windows access-denied |

RK2-AR tests used 12 days (8 for Fortran); sequential tests used 30
days. The author ran the MATLAB before/after checks in the open MATLAB
desktop; all four model/formulation combinations reported exact
equality. C++ and Fortran sequential token checks provide source-level
equivalence evidence, not substitutes for missing fresh output tests.
Some source line-number effects cause object binaries to differ.
See CODE_STYLE_AUDIT.json for the exact reviewed file inventory.

The old illustrative source collection and duplicate measured source
snapshots were removed from the candidate as requested. Historical
result arrays and timing records have not been changed. Archived
benchmarks are not claims of intrinsic language performance.
