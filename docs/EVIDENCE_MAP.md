# Experiment-to-evidence crosswalk

| Paper topic | Evidence location |
|---|---|
| Three-resolution comparison and solver assessment (1,368 cases) | `results/numerical_campaign_1368.zip` |
| Controlled, adaptive and fixed-mesh verification; work precision and stress | `results/work_precision_and_stress.zip`, `results/cart10_gradient_and_all_solver_verification.zip`; experiment scripts under `benchmarks/cart_numerics/`; canonical sources under `Native/models/` and `benchmarks/cart_numerics/` |
| Extended dense–sparse and 252-setting isolated timings | `results/work_precision_and_stress.zip`, `results/cart_numerics_final_20261225/publication/` |
| Discharge and Jacobian output comparisons | `results/model_output_arrays.zip`, `language_comparison/` |
| Event water-balance comparison | `results/event_water_budget.zip`, `results/model_output_arrays.zip`, publication summary and selected figure PDFs |
| SITE calibration, transfer and fixed-vector replay | `results/CAMELS_GB_SITE.zip`, `results/cart_numerics_final_20261225/publication/site_refit/` |
| Uncalibrated CaRT+ transfer and four metrics | `results/CaRTplus_prior_transfer_3000.zip` and directly accessible summary/statistics files |
| Six-language runtime and Jacobian accuracy | `language_comparison/Table4.csv`, `accuracy.json` and verifiable saved outputs/canonical formatted source |

For provenance, result ZIP members retain the original research paths. A row
indicates the principal evidence source, not a guarantee that every plotted
curve, historical diagnostic, or exact final SI layout is reproduced by one
command. Scripts and source have been staged without rerunning simulations.

The item-level inventory supersedes this broad map for the final manuscript:
`FIGURE_TABLE_MAP.csv` and `FIGURE_TABLE_MAP.md`. See source labels (not old
figure/table numbers) and the qualifications on each item.
