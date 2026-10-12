# Findings: alumni-derived career-role recommendation

## Research topic

This research explores how alumni career outcomes can support job-title
recommendations for IT fresh graduates. It considers graduates' academic
backgrounds, skills and career interests to identify career options for
exploration. Similar job titles are grouped into broader role families to
address inconsistent naming across employers.

## Methodology

The study combines alumni employment records with available pre-graduation
profile information. Sentence-BERT represents the meaning of profile and role
descriptions, while XGBRanker combines this information with other profile
characteristics to rank career roles.

The proposed approach is compared with simpler recommendation methods using
held-out alumni records. Recorded employment outcomes provide a reference for
evaluation, rather than proof that a role is the only suitable career choice.

## Main findings

Grouping job titles into role families reduces the problem of fragmented job
names and improves candidate coverage in this dataset. The hybrid approach
performs better than several simpler baselines, but does not show a clear
advantage over the structured-only model.

Recommendations remain limited by incomplete profile information and uneven
representation of career roles. The results do not establish improved user
satisfaction or employment outcomes.

## Conclusion and further research

Alumni-derived recommendation offers a promising basis for helping IT fresh
graduates explore career options. Further research should validate role
groupings with experts and examine the approach using more diverse graduate
profiles.

A questionnaire should be conducted in future research to assess perceived
relevance, usefulness and clarity of recommendations. It is not part of the
completed evaluation, and no questionnaire findings are claimed.

## Methodology figure

![Research methodology](artifacts/figures/research_methodology_simple.png)

*Figure: Overview of the alumni-derived career-role recommendation study.*

## Data protection

Raw workbooks are never published, and no exported result carries a real student
number. Every table written by the experiment passes through one masking step.
Identifiers become pseudonyms such as `ALM-Kc3f1a9b24e07` for alumni and
`STU-...` for current students, computed as a salted SHA-256 digest of the
identifier and prefixed with a letter so a pseudonym cannot be read as a student
number. Pseudonyms stay stable across runs that share a salt, so tables remain
joinable. The random salt and the re-identification map are kept in
`artifacts/private/`, which is git-ignored and is not shared; published files
carry only a fingerprint of the salt.

Students sometimes type contact details into the skill and plan fields, so
exports also replace e-mail addresses, links to personal sites, phone numbers and
social handles with placeholders. After each run every written file is scanned
for anything that still resembles a student number, and the outcome is recorded
in the run manifest. The latest run scanned clean, with 1,472 pseudonyms issued.

Suggested wording for the ethics or data-availability paragraph: student and
alumni identifiers were replaced with salted SHA-256 pseudonyms before any
analysis output was retained; the salt and the re-identification map were held
locally and were not published; free-text profile fields were scrubbed of contact
details; and only aggregate results and pseudonymous per-query records are
released.

## Run provenance

Each execution writes its own directory under `artifacts/runs/`, named by
timestamp and code hash, holding that run's tables, LaTeX, figures, summary,
annotation sheet and a manifest. The manifest records the git commit, code hash,
seed, input-file fingerprints, selected hyperparameters, package versions,
masking status and hardware. A single row per run is appended to
`artifacts/runs/index.csv`, and `artifacts/latest/` mirrors the newest run.

The current results come from run `20261012-141841-71f2db`: seed 42, 1,472 usable
labelled profiles, label digest `e3d3988a9bd5a626`, masking enabled, output scan
clean. Numbers quoted in the paper should cite a run id from the registry, so a
figure in the text can always be traced to the execution that produced it.

All runs were executed locally on Windows (build 10.0.26100) with Python 3.11.4,
8 logical CPUs, an `Intel64 Family 6 Model 158 Stepping 9` processor (Kaby Lake
generation), and PyTorch 2.12.0+cpu. No GPU was available and no Colab
environment was detected, so sentence encoding and ranking both ran on CPU. A
full run takes roughly five minutes once embeddings are cached.
