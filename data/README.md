# Input provenance and redistribution

The experiments use the CAMELS-AUS (Fowler et al.), CAMELS-GB (Coxon et al.),
CAMELS-US (Newman et al.; Addor et al.), CAMELS-LUX (Nijzink et al.) and
additional regional records identified in the campaign cohort metadata.
Consult the article and SI for the precise dataset citations and resolutions.

- The language benchmark uses 3,652 daily intervals in AU 912101A, GB 10002
  and US 01022500, with the original packed model-specific inputs. The
  `language_comparison/case_metadata.json` provides the model, input names,
  number of intervals and derivative width without meteorological arrays.
- The SITE paired cohort consists of 668 eligible CAMELS-GB basins; 54022 was
  excluded. The training period is 1989–2008, testing 2009–2010, evaluation
  2011–2019; the original experiment uses a 364-day spin-up. Parameter values,
  performance and restart configuration are included as result records.
- The 3,000-pair transfer experiment uses 1,000 common 37-coordinate vectors
  in each of CAMELS-AU, CAMELS-GB and CAMELS-US. The design and per-pair records
  retain basin assignments, seed, native and normalized parameter vectors.
- The three-resolution numerical cohort is recorded in the `cohort.json`
  member of `results/numerical_campaign_1368.zip`; it includes basin identifiers
  and the original experimental configuration. See the paper and scripts for
  aggregation, scaling and thermal conventions.

The original files remain in the authors' SAGEhydrology research workspace.
Raw input/observed series and mixed input-output arrays are withheld from
this candidate. Before a public deposit, verify the dataset versions,
licensing, attribution and permission for redistribution or provide a tested
fixture generation workflow. The local sibling `LOCAL-INPUTS-REVIEW.json`
indexes held files; it is not a member of this public candidate.

See `DATA_LICENSES.md` for the dataset-by-dataset source/license review and
`installation_version_evidence.json` for local version evidence. The current
installer URLs are not proof of the historical installed releases.
