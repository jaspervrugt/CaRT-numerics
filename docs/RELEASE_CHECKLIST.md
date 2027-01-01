# Release checklist — before public upload

- [x] Preserve the measured language implementations (source reorganization and inactive branch removal) and original result arrays.
- [x] Recompute language timing medians and cross-language/reference errors.
- [x] Preserve the 668-basin calibration records and 3,000 matched prior pairs.
- [x] Include publication result summaries, selected figure exports, and available experiment/report scripts.
- [x] Review dataset-specific license sources and local installation-version evidence; keep raw data external (`data/DATA_LICENSES.md`).
- [ ] Resolve unknown historical dataset versions/remaining license fields and test reconstruction before claiming full replay.
- [ ] Confirm licensing of all source and derived results across authors and third-party components; choose deposit license accordingly.
- [ ] Review historical scripts for absolute machine paths, dependencies and release suitability; the benchmark archive is not a portable installer.
- [x] Inventory every active main/Appendix/SI figure and table; locate related numerical archives/scripts and report unresolved provenance (`docs/FIGURE_TABLE_MAP.csv`).
- [ ] Export and include final numerics-only LaTeX source and exact Fig. 1 PDF; compare external PDF hashes and verify the remaining nonmatching CAMELS-LUX table/figure and exact crest Jacobian extraction. Recompute remaining associated table/figure summaries as needed.
- [ ] Verify complete experiment replay from a fresh checkout if desired (substantially more expensive than archive verification).
- [ ] Confirm Zenodo metadata, affiliations, version, license, and any authors' ORCIDs; upload candidate after author approval and add the assigned DOI to manuscript and SI.

Do not upload the local full Table 4 reproducibility ZIP or held input index
until reviewed. Original raw sources have not been removed or overwritten.
