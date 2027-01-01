# CaRT-numerics

**Towards a unified theory of catchment hydrology: Numerical fidelity,
sensitivity accuracy, and computational performance**

Jasper A. Vrugt, Xilin Xia and Jonathan M. Frame

Version 1.0.0 — local Zenodo release candidate, 31 December 2026.
Reserved Zenodo DOI: [10.5281/zenodo.25857483](https://doi.org/10.5281/zenodo.25857483).
The DOI will resolve upon publication; the deposit is not yet published.
No new simulation timings were generated.

## Scope

The archive accompanies the study of the ten-parameter CaRT and the CaRT+
model (27 local parameters plus ten shared coordinates). It separates the
sequential and coupled ODE forms, exact structural sparsity, and the numerical
approximation from RK2 with analytical routing (RK2-AR). The operational
coupled setting uses equal relative and absolute tolerances of 0.001 and
16 primary routing stages (32 symmetric stages); this is not a guarantee
of global Jacobian accuracy for every parameter vector.

## Layout and three levels of reproduction

| Location | Purpose |
|---|---|
| `models/` | Six independent language implementations, each with a README. |
| `language_comparison/` | Saved simulated outputs and elapsed timings; includes an input-independent verifier for the main language table. |
| `benchmarks/cart_numerics/` | Paper experiment, diagnostic and reporting scripts. |
| `results/` | Publication summaries and ZIPs preserving original result paths: numerical campaign, work precision/stress, gradient and all-solver accuracy, SITE refits, parameter transfer, event water-budget results and available simulated output arrays. |
| `figures/` | Selected available figure exports and plotting scripts. |
| `data/` | Input provenance and access instructions; no original CAMELS forcing or observed-discharge arrays intentionally included. |
| `docs/` | Evidence mapping, software and release notes. |
| `tests/` | Saved-result verification (no integration). |

**Level 1 — verify reported numbers.** With Python 3 and NumPy installed,
run from the archive root:

    python language_comparison/verify_table4.py
    python tests/verify_paper_records.py

The first command verifies 144 workloads (72 sequential and 72 coupled),
432 warmed timing repetitions, and recomputes discharge and Jacobian
numerical discrepancies. Its historical filename refers to Table 4 in an
earlier manuscript numbering; the table in the final manuscript is Table 5.
The second verifies the complete calibrated basin and matched-prior cohorts.
Neither command reruns the ODE models. A [paper index](PAPER_INDEX.md) and source inventory in
`docs/FIGURE_TABLE_MAP.csv` identify every item; every item is
listed, but not every underlying numerical source/printed value is verified.
See `data/DATA_LICENSES.md` and `docs/RELEASE_CHECKLIST.md`.

**Level 2 - numerical model regression.** See
`docs/LANGUAGE_IMPLEMENTATIONS.md` and `docs/CODE_STYLE_AUDIT.md`.
The canonical sources are the measured algorithms with a readability
revision and inactive legacy model branches removed. No duplicate
source snapshots are distributed.

**Level 3 — replay paper experiments.** Extract the ZIPs under `results/`
into the archive root (each ZIP carries original `results/...` paths;
extracting them into `results/` itself would duplicate that prefix).
Use `python tests/prepare_replay.py C:/workspace/cart-replay` to recreate
recorded paths locally. The research scripts were written for the SAGE
checkout on Windows.
They may need the public SAGEhydrology installation, an original data layout,
compiler/runtime dependencies and adjustment of absolute paths. The complete
local benchmark archive also contains input fixtures and compiled binaries;
these are withheld from this upload candidate pending review of data and
source redistribution terms. Do not run historical resume queues against the
archived results. Use new output directories. The portable reproduction of
every experiment from a clean installation has not been validated.

## Data and software access

SAGEhydrology: https://github.com/jaspervrugt/SAGEhydrology

Related software release: https://doi.org/10.5281/zenodo.18488836

This DOI is for the SAGE software, not this paper-specific archive. See
`data/README.md` for benchmark/input provenance and `docs/RELEASE_CHECKLIST.md`
for remaining publication checks. The current material is a local candidate,
not a representation of an already public reproducibility archive.

## License

Existing source license notices are retained (including the MIT licenses
included in the six-language source package). They apply to their respective
files. A blanket license for third-party datasets or all derived files is not
asserted; the authors must confirm the Zenodo record license(s) before deposit.

## Citation

See `CITATION.cff`. Cite the archive using the reserved DOI:
https://doi.org/10.5281/zenodo.25857483 (active upon publication). The authors retain the original experiment outputs separately.
