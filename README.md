# PreThesisS1

Alumni-derived job-title recommender notebook for thesis/pre-thesis work.

The repository intentionally excludes raw Excel/CSV datasets, generated model artifacts, and local virtual environments. Place the private workbook files in the project root when running locally:

- `data.xlsx`
- `CV.xlsx`
- `SoCS - Data Responden Calon W69 (2).xlsx`
- `SoCS - Data Responden Calon W70 (2).xlsx`
- `SoCS - Data Responden Calon W72.xlsx`

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Open `alumni_job_title_recommender.ipynb` and run the cells in order. Generated files are written under `artifacts/`, which is ignored by Git.

## Reproducible experiment runner

`run_experiment.py` runs the leakage-safe experiment end to end: data
preparation and auditing, comparable baselines, evaluation, and paper-ready
tables, LaTeX and figures. Everything is written under `artifacts/`, which is
git-ignored because outputs can contain student identifiers.

```bash
python run_experiment.py all             # prepare + experiment + report
python run_experiment.py prepare         # dataset tables only
python run_experiment.py experiment --split cohort
python run_experiment.py all --no-tune --quick   # fast smoke run
python run_experiment.py kappa           # taxonomy agreement, once annotators have filled the sheet
python run_experiment.py mask-dir --dir paper_results_v2          # pseudonymise an existing output folder
python run_experiment.py scrub-notebook --notebook notebook.ipynb # share-safe copy with outputs cleared
python -m unittest test_run_experiment -v        # tests
```

Each run writes its own directory, `artifacts/runs/<timestamp>-<code hash>/`, and
`artifacts/latest/` mirrors the newest one. `artifacts/runs/index.csv` records one
row per run (run id, git commit, code hash, seed, dataset fingerprints, headline
metrics, masking status, hardware), so any number in the paper can be traced to
the run that produced it.

**Privacy.** Identifiers in every exported table are replaced with salted SHA-256
pseudonyms (`ALM-...`, `STU-...`), and free-text fields are scrubbed of e-mail
addresses, links, phone numbers and handles. The salt and the re-identification
map stay in `artifacts/private/`, which must never be committed, published or
sent with results. After each run all written files are scanned for anything that
still looks like a student number; the result is recorded in the run manifest and
registry. `--no-mask` exists for local debugging only.

Key outputs (paths below are relative to a run directory):

| Path | Contents |
|---|---|
| `results_summary.md` | findings, claim support, limitations, output map |
| `tables/*.csv` | dataset, results, ablation, retrieval and error tables |
| `latex/*.tex` | IEEE two-column tables |
| `figures/*.png` | baseline, long-tail, retrieval and title-distribution figures |
| `run_manifest.json` | seeds, selected hyperparameters, feature audit, package versions |
| `tables/leakage_demonstration.csv` | measured inflation from each leakage source, same split and candidate budget |
| `annotation/taxonomy_sample.csv` | stratified title sample for two independent annotators |
| `annotation/taxonomy_codebook.csv` | role-family label definitions with example titles |
| `tables/taxonomy_agreement.csv` | raw agreement and Cohen's kappa, overall and per frequency stratum |
| `templates/*.csv` | instrumentation for studies with no data yet |
| `../../cache/` | SBERT embedding cache, shared across runs, keyed by model, preprocessing version and content |
| `../../private/` | pseudonymisation salt and re-identification map (never share) |

Evaluation protocol: the primary split is chronological (train on the earlier
graduation cohorts, test on the latest), with identity-grouped cross-validation
as a secondary check. Candidate catalogues, popularity, program priors, skill
IDF and TF-IDF vocabularies are fitted on training data only; hyperparameters
are tuned on a validation split carved out of the training cohorts. Metrics are
reported under two documented relevance policies (exact verified outcome, and a
graded policy that also credits related role families), for both full-vocabulary
ranking and two-stage retrieval plus re-ranking, with query-level bootstrap
confidence intervals.

### Taxonomy validation workflow

1. `python run_experiment.py prepare` writes `artifacts/annotation/taxonomy_sample.csv`
   (stratified by how often each title occurs) and the label codebook.
2. Two annotators independently fill `annotator_a_family` and `annotator_b_family`
   using only the codebook labels. The rules' own answer is in `model_family`;
   hide that column from the annotators to keep the labels independent.
3. `python run_experiment.py kappa` writes `artifacts/tables/taxonomy_agreement.csv`
   with annotator-vs-annotator and rules-vs-annotator agreement and Cohen's kappa,
   overall and per stratum.
