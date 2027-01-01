# Fixed-size, state-specific CaRT+ forward sensitivities

This experimental implementation is deliberately separate from the SAGE
model library. It is not a new hydrological model or numerical method.
It evaluates the current CaRT+ equations using the same RK2-AR integrator
and analytical routing, but changes the representation of sensitivities.

## Design

A compile-time parameter mask defines each derivative array's support.
`Jet<M>` stores a primal and exactly `popcount(M)` doubles. The compiler
resolves all local coordinate maps; same-support chains use contiguous
loops. A mixed-support expression creates a type with the union of both
supports. Assigning to a smaller support is forbidden by `static_assert`.
The masks are conservative across *all* active model branches and are
never inferred from small derivative values at runtime.

The pilot is represented by 13 heterogeneous state rows. The main state
has 62 native rows (one is a reserved legacy slot) and seven cumulative
flux rows. Snow stores, surface, soil, near-stream, hillslope wetness,
depression, vegetation memory and groundwater each have their own type.
Primary and secondary cascade states share the routing support because
all cascade stages can inherit the upstream parameter dependencies.

The native 42-coordinate derivative seed includes five coordinates fixed
at the public interface; these are retained to preserve the error norm.
The exported native 42-column Jacobian is transformed to 37 public
parameter coordinates using the existing SAGE chain rule.

| State representation | Dense | Fixed size | Reduction |
|---|---:|---:|---:|
| Native 62-row model sensitivity capacity | 2604 | 1615 | 38.0% |
| Public 37-coordinate structural capacity | 2294 | 1452 | 36.7% |
| Native 13-row recharge pilot sensitivity capacity | 546 | 135 | 75.3% |

The original RMS denominator retains all dense state and derivative
coordinates, including zero lanes. Nonzero terms are accumulated in
original native order. Accepted-step counts, rejected-step counts, and
an accepted-step fingerprint are recorded for comparison. Thus a change
of adaptive mesh is not silently accepted as successful optimization.

The same implementation also uses stack-based route coefficient arrays
and pointer swapping of the accepted state. The measured speedup is for
the entire candidate, not an isolated sensitivity-storage-only effect.

## Scope and limitations

Daily forcing, fixed cascade refinement m9=16 (m1=32), joint Q/J, RK2-AR.
The experimental DLL rejects other solver IDs and refinement values. Its
interfaces are not ready for general SAGE GUI use: hourly, alternative
solvers, Q-only, arbitrary refinement, and widened parameter domains
need explicit implementation and testing. The finite-arithmetic support
analysis is not a promise that pathological 0*Inf cases behave the same
as dense arithmetic. All output lanes are checked for finiteness by the
regression harness. No production DLL is replaced by these experiments.

## Reproduction

Run in the SAGEhydrology root using the existing Python environment and
MinGW g++ (the actual hashes and compiler version are saved in results).

```powershell
python benchmarks/cart_numerics/cart_static/build.py
python benchmarks/cart_numerics/cart_static/benchmark_static.py
python benchmarks/cart_numerics/cart_static/followup_static.py --group fixtures
python benchmarks/cart_numerics/cart_static/followup_static.py --group australia
python benchmarks/cart_numerics/cart_static/report.py
```

The main benchmark uses the existing cross-language fixtures from
CAMELS-AU, CAMELS-GB and CAMELS-US. All 3652 dates are treated as training
in the primary performance runs to exercise full tangent propagation
and the recharge pilot. Two tolerances and two routing-time parameter
vectors are considered for each basin. Each test comprises a warm-up,
an instrumented comparison and three paired serial CPU/wall timings.

The follow-ups retain the archived training mask, perturb bounded model
coordinates deterministically, compare against a tighter DOP853
reference, and exercise saved SAGE iteration-9 basin parameter vectors.
The Australian cohort preserves real training/evaluation splits. Some
cases contain the full 40-year forcing sequence. These are isolated
native solves, not a complete optimizer iteration or a parallel scaling
benchmark. The original SAGE run and its checkpoint are read-only.

Raw data, logs and summary: `results/cart_static_experimental/`.
`run_followups.py` queues the extended tests behind the primary campaign
so benchmark timing is not affected by another competing solver run.

## Sparse numerical routing for the remaining solvers

`CART_STATIC_NUMERIC` selects a separate experimental kernel that
propagates the statically sized sensitivity rows through RK2, RK23,
RK45, DOP853, fixed Euler and fixed Heun with numerical cascade routing.
The existing RK2-AR binary is unchanged. The dense error-norm denominator,
step-control conventions, snow-depletion corrections and initialization
are preserved. Fixed-step methods differentiate the event subinterval.

Build and run the paired decade-long comparison:

```powershell
python benchmarks/cart_numerics/cart_static/build_all_solvers.py
python benchmarks/cart_numerics/cart_static/benchmark_all_solvers.py --days 3652 --repeats 2 --tol 0.001 0.0003 --tag decade --reference
```

Use `--resume` to retain completed cases and retry sparse-only failures.
The results are checkpointed in `results/cart_sparse_all_solvers/`.
Every case compares discharge, native Jacobian, water-balance residual,
and normalized-coordinate Jacobian against its dense counterpart. The
optional tight dense DOP853 reference measures same-equation accuracy.
All dates are training dates for this full-tangent workload. The fixed
solvers use a 15-minute maximum step; adaptive solvers have no imposed
maximum. Divergent and nonfinite cases are reported, not excluded silently.
The benchmark does not test the training-only tangent and scalar suffix,
initial states supplied by callers, or arbitrary cascade refinements.
The new DLLs remain outside SAGE's production dispatch until these paths
and the wider parameter domain have been validated.
