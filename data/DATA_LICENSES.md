# Dataset license and redistribution review (30 December 2026)

## Release decision

Depositing author-owned code, simulation outputs, fitted parameter vectors,
aggregate performance statistics, result summaries and analysis scripts is
preferable to redistributing the multi-provider raw datasets. No raw CAMELS
forcing or observed discharge should be added to this candidate until its
exact source version and terms are verified. A source being free to download
or a data paper being CC BY does not itself establish the data license.
This is a research-release audit, not a legal opinion.

Local SAGE data installation metadata identify CAMELS-AUS v2.03 and the
LamaH-CE source record 5153305 (Austrian subset). Most other regions have
`installedVersion: unknown` and no original download archive hash. The local
US attributes README identifies attribute version 2.0 only, not the hourly
forcing source or version. The records are summarized in
`installation_version_evidence.json`; they cannot establish the exact version
of all historical SAGE-processed datasets. Do not silently substitute a newer
version when trying to reproduce the study.

## Dataset-specific findings

| Dataset / resolution used | Public source and license evidence | Release decision |
|---|---|---|
| CAMELS-AUS (AU), daily; local v2.03 | Fowler et al. v2 concept DOI https://doi.org/10.5281/zenodo.12575680 ; v2.03 https://doi.org/10.5281/zenodo.14289037. Data paper, section on availability, explicitly says the dataset and underlying datasets use CC BY: https://doi.org/10.5194/essd-17-4079-2025 | CC BY attribution, identify modifications and version if redistributing. Keep raw files external for this release. |
| CAMELS-GB, daily (SITE, timing, priors, campaign) | v1 https://doi.org/10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9 ; EIDC Open Government Licence; local daily version is unknown. | OGL v3 attribution (below); do not assume v1 vs v2 solely from gauge count. |
| CAMELS-GB, hourly | v2 https://doi.org/10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955 ; EIDC explicitly specifies Open Government Licence and provider notices; 2026 update concerns attributes. | Preserve exact version and multi-provider attributions; leave raw files external. |
| CAMELS-US, daily | Newman time series https://doi.org/10.5065/D6MW2F4D and Addor attributes https://doi.org/10.5065/D6G73C3Q ; Current SAGE installer points to NCAR mirror https://doi.org/10.5281/zenodo.15529996 (time-series archive v1p2). NCAR download page identifies a required license and links to UCAR terms: https://ral.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-large-sample-studies-dataset-downloads ; https://www.ucar.edu/terms-of-use | Do not infer unrestricted redistribution or CC BY; link to sources and cite both. |
| CAMELS-US, hourly (distinct from CAMELSH-US) | Current SAGE installer points to Gauch et al. hourly NLDAS and USGS flow data https://doi.org/10.5281/zenodo.4072701 (v1); the historical installed version is not recorded and the license field was not retrieved. It is distinct from daily CAMELS and CAMELSH. | Hold raw hourly inputs until actual historical version and license are confirmed. |
| CAMELS-CH, daily | Höge et al. concept DOI https://doi.org/10.5281/zenodo.7784632 ; verified CC BY 4.0 on version 0.7 https://doi.org/10.5281/zenodo.10010004 (pre-release). Published source https://doi.org/10.5194/essd-15-5755-2023. | Actual installed version unknown; consult exact release and upstream source notices before sharing its processed records. |
| CAMELS-BR, daily | Chagas et al. concept DOI https://doi.org/10.5281/zenodo.3709337 ; v1.1 https://doi.org/10.5281/zenodo.3964745 ; v1.2 https://doi.org/10.5281/zenodo.15025488 is indexed as CC BY 4.0 (NLM https://datasetcatalog.nlm.nih.gov/dataset?q=0002276017). | Exact version and v1.1 license not confirmed in this audit. Leave raw inputs external. |
| CAMELS-DE, hourly | The relevant hourly product is CAMELS-DE-1h, Dolich et al., https://doi.org/10.5880/fidgeo.2026.045 ; daily CAMELS-DE is a different dataset. Exact license field for hourly record could not be retrieved. | Do not apply daily dataset CC BY automatically to hourly data. Verify the actual version and provider terms. |
| CAMELS-NZ, hourly | Bushra et al. https://doi.org/10.26021/canterburynz.28827644 ; data article section 8 https://doi.org/10.5194/essd-17-5745-2025 states 14 streamflow gauges require data-owner permission and additional limits are in README. | No raw redistribution; some records explicitly require permission. Verify exact NZ release and its time/meteorology processing (do not silently use later corrected files). |
| CAMELS-LUX, 15-minute (and aggregation to hourly/daily) | Nijzink et al. https://doi.org/10.5281/zenodo.14910359 v1.1; later record https://doi.org/10.5281/zenodo.17621594. Public records accessible but the specific license field was unavailable in this audit. | Confirm exact installed version and license, including measured discharge and other component sources; keep raw external. |
| CAMELSH-US, hourly | The current SAGE installer points to https://doi.org/10.5281/zenodo.15066778; this and https://doi.org/10.5281/zenodo.16729675 explicitly state CC BY 4.0. Other CAMELSH releases and forcing/observed components may differ, and SAGE version is unrecorded. | Cite and attribute the exact source records once identified. No raw input distribution in this release. |
| LamaH-AT, hourly Austrian subset of LamaH-CE | Klingler et al. local install metadata points to https://doi.org/10.5281/zenodo.5153305 version 1.0; third-party dataset index reports CC BY 4.0; publisher's license field could not be retrieved in this audit. Data paper https://doi.org/10.5194/essd-13-4529-2021. | Confirm source-record license and upstream restrictions before redistribution; attribute and describe country filter. |

GB attribution notices (retain in the archive and any redistributed dataset):

- CAMELS-GB v1: Contains data supplied by UK Centre for Ecology & Hydrology.
- CAMELS-GB v2: Contains data supplied by UK Centre for Ecology & Hydrology,
  British Geological Survey, Environment Agency, Natural Resources Wales and
  Scottish Environmental Protection Agency.

For OGL v3: https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/ .
For CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ .
Retain the source license, copyright/provider notices, attribution and
modification statement as applicable. The original version-specific README
and license are authoritative if the dataset is later included. A Zenodo
record-level license chosen for original software or results does not replace
third-party terms.

## Output ZIP inventory check

The 1,926 NPZ archives in `results/model_output_arrays.zip` were inspected
at the member-name level. 1,368 contain simulated reference/sequential
outputs, Jacobians, and model initial states; 540 contain paired simulated
sequential/ODE/reference outputs and Jacobians; 18 contain simulated q/J.
No raw meteorological/observed series keys appeared. These are not equivalent
to the raw input archives. The event water budget includes aggregates of
forcing-derived quantities; retain appropriate attribution and do not add
mixed source-array fixtures without reviewing license conditions. The
supplemental metadata archive was screened for common raw-array field names;
this is not a byte-by-byte legal review of every derived field.

## Before Zenodo deposit

1. Keep the original datasets on their provider sites and preserve the DOI
   list plus exact cohort, period, parameter and packing metadata.
2. Obtain or document the exact historical release and original download
   checklist for the unknown SAGE region installations; if unavailable,
   state this limitation rather than claim a fully bitwise raw-data replay.
3. Confirm author permissions and code/license notices (including third-party
   code and artwork), then select a license for original source and results.
4. Verify a fresh reconstruction workflow separately if promising full
   replay. The saved-result checks do not require access to third-party data.

No dataset was newly downloaded, redistributed, or uploaded during the audit.
