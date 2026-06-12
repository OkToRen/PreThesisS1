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
