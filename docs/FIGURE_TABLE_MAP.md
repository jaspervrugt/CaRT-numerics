# Figure and table provenance map

Inventory from the live Overleaf main, Appendix and SI source inspected 30 December 2026, with numbered figure labels updated on 31 December. Archived/commented displays were excluded. Source-line locators refer to the 30 December inspection; labels match the 31 December rename. printed numbers are based on the active source ordering, with four notation-table parts sharing one counter. If the PDF renumbers a float, use the label rather than the number.

The CSV has one row per display (four notation-table parts are recorded separately). `Associated` = experimental archive and related report script identified, but the exact printed values/PGFPlots coordinates have not been independently reproduced. `Named export present` = local PDF filename matches the live includegraphics filename, not independently hash-matched. `Verified saved results` / `Verified cohort` = archive-level verification, not a new simulation. `Source-only` = theoretical or literature table / schematic generated in LaTeX. `Partial` / `Missing local artifact` = an explicit gap.

All paths are relative to the release root unless prefixed `Overleaf:`. ZIP members preserve original paths. No historical 11-parameter CaRT result is intentionally substituted for the 10-parameter experiment. Scripts in the map are generator or supporting analysis candidates, not a promise of portable execution. Inline plots and theoretical tables need the final manuscript source export; the source download was requested through Overleaf but the current file was not available on the local filesystem at audit time. Do not substitute an older project snapshot.


| Item | Label | Description | Status |
|---|---|---|---|
| Main Figure 1 | fig:1 | Conceptual 3D artwork, both models | Named export present |
| Main Figure 2 | fig:2 | Two-store sequential vs coupled demonstration | Source-only |
| Main Figure 3 | fig:3 | Sequential CaRT workflow | Source-only |
| Main Figure 4 | fig:4 | CaRT ODE schematic, including generic B snow bands | Source-only |
| Main Figure 5 | fig:5 | CaRT+ ODE schematic | Source-only |
| Main Figure 6 | fig:6 | Baseline work-precision, 76 forcing records/model | Associated |
| Main Figure 7 | fig:7 | RK2, RK2-AR and DOP853 work-precision | Associated |
| Main Figure 8 | fig:8 | Median and 95th percentile sequential/ODE differences | Associated |
| Main Figure 9 | fig:9 | CaRT+ event aligned discharge and cumulative difference | Associated |
| Main Figure 10 | fig:10 | Signed water budget contributions | Associated |
| Main Figure 11 | fig:11 | 668 matched normalized calibration estimates | Named export present |
| Main Figure 12 | fig:12 | Four transfer-metric ECDFs, 3,000 matched pairs | Named export present |
| Main Table 1 | tab:cart-parameters | 10 local CaRT parameters and bounds | Source-only |
| Main Table 2 | tab:mathematical-system-counts | Full, sparse, numerical and analytical equation counts | Source-only |
| Main Table 3 | tab:expanded-fd | Daily/hourly GB 10002 finite-difference Jacobian checks | Associated |
| Main Table 4 | tab:expanded-rk2 | Nine-vector RK2 timing and error percentiles | Associated |
| Main Table 5 | tab:language-runtime-main | Six-language decade timing and accuracy | Verified saved results |
| Appendix Table A.1 | tab:cart27-parameters | 27 local CaRT+ coefficients | Source-only |
| Appendix Table A.2 | tab:cart27-shared | 10 shared regional coefficients | Source-only |
| SI Figure S1 | fig:S1 | Routing cascades | Source-only |
| SI Figure S2 | fig:S2 | Daily discharge work-precision | Associated |
| SI Figure S3 | fig:S3 | Daily Jacobian and angle work-precision | Associated |
| SI Figure S4 | fig:S4 | Stress ECDF / quantiles | Associated |
| SI Figure S5 | fig:S5 | Three daily normalized Jacobian columns around GB 10002 crest | Partial |
| SI Figure S6 | fig:S6 | Measured forcing resolution RMSE | Partial |
| SI Figure S7 | fig:S7 | Three daily matched-vector CaRT+ hydrographs | Named export present |
| SI Figure S8 | fig:S8 | Baseline native-model verification | Associated |
| SI Figure S9 | fig:S9 | Event-aligned hydrographs, both models | Associated |
| SI Figure S10 | fig:S10 | Discrepancy by flow percentile | Associated |
| SI Figure S11 | fig:S11 | Pre-, crest and post-crest sensitivity differences | Associated |
| SI Figure S12 | fig:S12 | Cumulative signed event budget components | Associated |
| SI Figure S13 | fig:S13 | Nine-vector solver work-precision | Associated |
| SI Figure S14 | fig:S14 | Prior discharge RMSE ECDFs | Named export present |
| SI Figure S15 | fig:S15 | SITE native and transferred NSE ECDFs | Named export present |
| SI Table S1 (part 1/4) | (unlabelled longtable) | Hydrologic variables and fluxes | Source-only |
| SI Table S1 (part 2/4) | (unlabelled longtable) | State space, parameters and sensitivities | Source-only |
| SI Table S1 (part 3/4) | (unlabelled longtable) | Time, routing and numerical integration | Source-only |
| SI Table S1 (part 4/4) | (unlabelled longtable) | Modifiers and operators | Source-only |
| SI Table S2 | tab:numerical-literature | Numerical literature precedents | Source-only |
| SI Table S3 | tab:cart-additional | CaRT catchment inputs and derived quantities | Source-only |
| SI Table S4 | tab:cart-initial | CaRT initial states | Source-only |
| SI Table S5 | tab:cart27-parameters | CaRT+ local parameter table | Source-only |
| SI Table S6 | tab:cart27-shared | CaRT+ shared regional parameters | Source-only |
| SI Table S7 | tab:si-sparse-support | CaRT+ structural sensitivity support | Source-only |
| SI Table S8 | tab:fixed27 | Controlled fixed-step tests | Associated |
| SI Table S9 | tab:daily27 | Daily joint work-precision, 300 pairs/model | Associated |
| SI Table S10 | tab:gradient-transfer-direction | Sequential gradient transfer direction | Verified saved results |
| SI Table S11 | tab:stress27 | Independent parameter-space stress test | Associated |
| SI Table S12 | tab:decade27 | Six-basin decade-long solver assessment | Associated |
| SI Table S13 | si:tab:ar-work-precision | Serial three-solver timing and worst errors | Associated |
| SI Table S14 | tab:final-isolated-cpu | Serial process timing final campaign | Associated |
| SI Table S15 | tab:final-archive | Dense-sparse accuracy and tight reference | Associated |
| SI Table S16 | tab:final-decade-adaptive | Independently adaptive native decade benchmarks | Associated |
| SI Table S17 | tab:formulation27 | CaRT+ decade formulation RMSE and Jacobian | Associated |
| SI Table S18 | tab:lux27 | Measured forcing resolution, two gauges and 16 vectors | Partial |
| SI Table S19 | tab:current-baseline | Native kernels baseline across three daily records | Associated |
| SI Table S20 | tab:current-event-peaks | Matched parameter event peaks | Associated |
| SI Table S21 | tab:event-water-budget | Event-volume water-budget components | Associated |
| SI Table S22 | tab:expanded-baseline | Baseline medians across forcing resolutions | Associated |
| SI Table S23 | tab:expanded-formulation | Discrepancies across nine vectors and resolutions | Associated |
| SI Table S24 | tab:site-cart-nse | 668 calibrated catchments: training/evaluation NSE | Verified cohort |
| SI Table S25 | tab:cartplus-prior | CaRT+ matched 1,000-vector per region evaluation discrepancies | Verified cohort |
| SI Table S26 | tab:final-gb-replay | Fixed-vector GB replay vs archived fully numerical RK2 | Associated |
| SI Table S27 | tab:language-cart-basin | Basin-level CaRT ODE elapsed, CPU, accuracy | Verified saved results |
| SI Table S28 | tab:language-plus-basin | Basin-level CaRT+ ODE elapsed, CPU, accuracy | Verified saved results |
| SI Table S29 | tab:language-tight-basin | Cross-language worst errors against tight DOP853 | Verified saved results |
