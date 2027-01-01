# Source readability and numerical regression audit

31 December 2026

The release includes a single canonical implementation of the paper's
CaRT and CaRT+ in each of C++, Python, MATLAB, Julia, Fortran and R.
Every model source file was checked against a 76-character limit.

This review expanded remaining compact statements in C++ and R,
expanded multi-expression Julia operator definitions, and improved
function and program contracts (especially the sparse jet and dual
arithmetic routines, model-rate functions, and MATLAB helpers).
Conventional single-expression functions and statements such as C++
for-loop headers retain their language-native syntax. Comments and
argument documentation distinguish primal values, native-coordinate
sensitivities, physical state variables, and routing rates. The review
covers the model implementations and language-specific drivers; it is
not a claim that every historical experiment or plotting driver is
formatted to the same standard.

## Exact numerical regression

Tests used the archived CAMELS-GB basin 10002 nominal fixtures. The
sequential interval tests used 30 daily observations; RK2-AR used 12
(8 for Fortran). No tolerance was used in the equality comparisons.

| Language | Sequential CaRT and CaRT+ | RK2-AR CaRT and CaRT+ |
| --- | --- | --- |
| C++ | Fresh builds: exact Q/J | Fresh builds: exact Q/J |
| Python | Exact Q/J | Exact Q/J |
| Julia | Exact Q/J | Exact Q/J |
| R | Exact Q/J | Exact Q/J |
| Fortran | Fresh builds: exact Q/J | Fresh builds: exact Q/J |
| MATLAB | Executable source lines unchanged | Executable source lines unchanged |

C++ analytical-routing and fully numerical routing translation units
also have identical preprocessed token sequences before/after the last
formatting pass. R model files have identical parsed expressions before
and after the review. Python comment additions and docstring refinements
preserve the executable AST. MATLAB source changes in the last pass are
comments only; all executable lines match the previous regression-tested
sources. The author's prior MATLAB desktop regression reported exact Q
and J for all four combinations. A fresh MATLAB batch regression could
not run because the local MathWorks service returned error 5202.
The final source inventory and maximum lengths are in
`CODE_STYLE_AUDIT.json`.

No numerical algorithm, coordinate definition, forcing, archived value,
or measured timing record was changed in the final formatting pass.
The saved 144 language workloads and 432 warmed timing repetitions
were verified, rather than rerun. These short regression checks are
not a new full CAMELS timing/accuracy campaign or end-to-end rerun of
every paper experiment. See `RELEASE_CHECKLIST.md` for replay limitations.
