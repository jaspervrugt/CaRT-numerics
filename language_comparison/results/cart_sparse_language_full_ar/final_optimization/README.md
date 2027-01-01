# Final Table 4 optimization

The production SAGE libraries are unchanged. The new comparison uses
independent adaptive RK2-AR with equal tolerances of 0.001, 16 primary
routing stages, the same six 3,652-day fixtures and three warmed trials.
Report medians of basin medians; retain both process CPU and elapsed time
(the former is coarse for subsecond Windows timings). The single-thread
configuration is enforced for the numerical libraries; MATLAB restores
its prior thread preference when finished.

C++, Julia and Fortran retain the existing compiled compact/static
sensitivity implementations. Python uses vectorized exact cascade
maps. R uses a matrix sensitivity representation with analytical routing;
MATLAB uses its vectorized matrix formulation. The aim is comparable
schemes and accuracy, not identical storage layouts or syntax. R and
MATLAB matrix storage is dense, unlike the compiled static sparse C++
implementation. No language calls another language's hydrology kernel.

The 30-day Python and R regressions passed on all six fixtures. The 12
C++ timing rows and tight-reference comparisons are complete. No final
six-language claim is justified until all 72 rows are present. Reference
caches are copied from the exact same fixture/tolerance campaign. Final
runs use a separate directory; no prior result has been overwritten.

Run `resume_final_table4` from the licensed MATLAB desktop after adding
`benchmarks/cart_numerics/cart_sparse_languages/rk2_ar/matlab` to its path.
The desktop queue runs the other languages serially; MATLAB starts only
once their completion marker exists. Each long Python, R and MATLAB
trial is checkpointed. `comparison.csv` and `tight_reference_comparison.json`
are the final numerical audit inputs. Do not run competing timing jobs.
