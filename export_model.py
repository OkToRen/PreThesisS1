"""
Export the hybrid role-family ranker as a self-contained bundle for serving.

The thesis runner evaluates models but never keeps one. This script trains the
final hybrid XGBRanker (SBERT cosine + skills + desired position + structured +
title frequency) on every labelled alumni profile, at role-family granularity,
with the hyperparameters selected by the latest run, and writes what a serving
process needs to reproduce its features exactly:

    manifest.json               encoder, feature order, parameters, provenance
    ranker.json                 XGBoost booster
    catalogue.json              the role families with their prototype text and skills
    catalogue_embeddings.npy    SBERT vectors of the prototype texts
    priors.json                 popularity share and per-programme outcome priors
    idf.json                    skill IDF weights
    programs.json               programme names a user can pick from
    parity.json                 synthetic profiles with the scores this model gives them

Nothing record-level leaves this script. Every count, title, programme and skill
weight in the bundle comes from a group of at least RELEASE_K alumni; smaller
groups are dropped before training, so the served model and the trained model
see the same inputs. parity.json uses invented profiles only.

    python export_model.py                       # writes artifacts/export/career_model
    python export_model.py --out some/other/dir
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import run_experiment as rx

EXPORT_DIR = rx.ARTIFACTS / "export" / "career_model"
K = rx.RELEASE_K

# Invented profiles for the serving parity check. Not drawn from the data.
PARITY_PROFILES = [
    {"program": "Software Engineering", "gpa": 3.4, "skills": "Java, Spring, SQL, Git",
     "desired": "Back End Developer", "plan": "Work", "bootcamp": ""},
    {"program": "Computer Science", "gpa": 3.7, "skills": "Python, pandas, scikit-learn, SQL",
     "desired": "Data Scientist", "plan": "Work", "bootcamp": ""},
    {"program": "Interactive Multimedia", "gpa": 3.1, "skills": "Figma, Photoshop, Illustrator",
     "desired": "UI/UX Designer", "plan": "", "bootcamp": ""},
    {"program": "Cyber Security", "gpa": 3.2, "skills": "Linux, networking, burp suite",
     "desired": "", "plan": "", "bootcamp": "cyber"},
    {"program": "Game Application and Technology", "gpa": 2.9, "skills": "Unity, C#",
     "desired": "Game Programmer", "plan": "Work", "bootcamp": ""},
    {"program": "Computer Science", "gpa": 3.0, "skills": "", "desired": "", "plan": "", "bootcamp": ""},
]


def profile_query(profile: Dict[str, object], query_id: str, program_text: Dict[str, str]) -> Dict[str, object]:
    """
    One serving-time profile as a query row, built the way build_queries builds
    alumni rows. The programme goes into the text as the alumni workbooks spell
    it (the most common spelling for its key), because that is what the
    encoder saw in training.
    """
    key = rx.program_key(profile.get("program"))
    skills = str(profile.get("skills") or "")
    desired = str(profile.get("desired") or "")
    raw_bootcamp = rx.normalize_text(profile.get("bootcamp"))
    bootcamp = rx.BOOTCAMP_EXPANSION.get(raw_bootcamp.lower(), raw_bootcamp)
    skill_list = rx.parse_skills(skills)
    interests = rx.text_families(desired) | rx.text_families(bootcamp)
    gpa = profile.get("gpa")
    return {
        "QueryID": query_id,
        "ProgramKey": key,
        "GPA": float(gpa) if gpa not in (None, "") else 0.0,
        "SkillList": skill_list,
        "InterestFamilies": interests,
        "HasProfileEvidence": float(bool(skill_list) or bool(interests)),
        "ObservedFamily": "",
        "ObservedTitle": "",
        "ProfileText": rx.labelled_text({
            "Study program": program_text.get(key, profile.get("program")), "Skills": skills, "Desired role": desired,
            "Plan after graduation": profile.get("plan"), "Enrichment": rx.compact_join(["", bootcamp]),
        }),
    }


def k_safe_catalogue(queries: pd.DataFrame, family_skills: Dict[str, List[str]]) -> pd.DataFrame:
    """build_catalogue, with example titles limited to titles held by at least K alumni."""
    catalogue = rx.build_catalogue(queries, family_skills, "family")
    title_counts = queries["ObservedTitle"].value_counts()
    texts, examples = [], []
    for row in catalogue.itertuples(index=False):
        group = queries[queries["ObservedFamily"] == row.Candidate]
        titles = [t for t, n in group["ObservedTitle"].value_counts().items() if title_counts[t] >= K][:8]
        examples.append("; ".join(titles))
        texts.append(rx.labelled_text({
            "Role": row.Candidate,
            "Description": rx.FAMILY_DESCRIPTIONS.get(row.Family, ""),
            "Typical titles": ", ".join(titles),
            "Skills": ", ".join(list(row.PrototypeSkills)[:20]),
        }))
    catalogue["ExampleTitles"] = examples
    catalogue["PrototypeText"] = texts
    return catalogue


def k_safe_idf(skill_lists: List[List[str]]) -> Dict[str, float]:
    """skill_idf, keeping only skills listed by at least K profiles. Others fall back to 1.0."""
    df = Counter()
    for skills in skill_lists:
        df.update(set(skills))
    full = rx.skill_idf(skill_lists)
    return {s: v for s, v in full.items() if df[s] >= K}


def latest_params() -> Dict[str, object]:
    manifest = rx.ARTIFACTS / "latest" / "run_manifest.json"
    if manifest.exists():
        params = json.loads(manifest.read_text(encoding="utf-8")).get("selected_hyperparameters") or {}
        if params:
            return params
    rx.LOGGER.warning("no tuned parameters found; using the runner defaults")
    return {}


def export(out: Path) -> Dict[str, object]:
    cfg = rx.Config()
    rx.MASKER = rx.Pseudonymizer.load_or_create(enabled=True)
    started = time.time()

    alumni, _ = rx.load_alumni(cfg)
    survey = rx.load_survey(cfg)
    students = rx.load_students(cfg)
    titled = alumni[alumni["RawTitle"].ne("")].reset_index(drop=True)
    queries = rx.build_queries(titled, survey)
    queries = queries[queries["ObservedFamily"].ne(rx.UNSPECIFIED_FAMILY)].reset_index(drop=True)
    family_skills = rx.external_family_skills(students, set(alumni["AlumniID"]))

    catalogue = k_safe_catalogue(queries, family_skills)
    candidates = catalogue["Candidate"].tolist()
    idf = k_safe_idf(queries["SkillList"].tolist() + list(family_skills.values()))
    query_emb = rx.encode_texts(queries["ProfileText"].tolist(), cfg.encoder)
    cat_emb = rx.encode_texts(catalogue["PrototypeText"].tolist(), cfg.encoder)

    # Priors over all alumni, as build_features computes them at test time.
    # Programmes with fewer than K alumni are left out, so serving falls back
    # to the overall share for them, exactly as build_features does for a
    # programme it has not seen.
    share, prior_table = rx.outcome_statistics(queries, candidates, "family", cfg.prior_alpha)
    program_counts = queries["ProgramKey"].value_counts()
    kept_programs = [p for p in prior_table.index if program_counts.get(p, 0) >= K]
    prior_table = prior_table.loc[kept_programs]

    program_names = (
        queries.groupby(["ProgramKey", "ProgramText"]).size().reset_index(name="n")
        .query("n >= @K").sort_values(["ProgramKey", "n"], ascending=[True, False])
    )

    # Parity: score invented profiles with the runner's own feature code.
    program_text = {key: g["ProgramText"].iloc[0] for key, g in program_names.groupby("ProgramKey")}
    parity_rows = [profile_query(p, f"parity-{i}", program_text) for i, p in enumerate(PARITY_PROFILES)]
    parity_q = pd.DataFrame(parity_rows)
    assert parity_q["ProgramKey"].isin(kept_programs).all(), "parity profiles must use exported programmes"
    # One text per call, as the service encodes: batching pads inputs and moves
    # the vectors by ~1e-6, enough to flip a tree split now and then.
    # Encoded before XGBoost trains: its OpenMP setup changes how torch sums
    # afterwards, which a fresh serving process would not see.
    parity_emb = np.vstack([rx.encode_texts([t], cfg.encoder, use_cache=False) for t in parity_q["ProfileText"]])

    params = latest_params()
    X, y, qid, _ = rx.build_training_features(queries, catalogue, query_emb, cat_emb, idf, "family", cfg)
    model = rx.fit_ranker(X, y, qid, rx.HYBRID_FEATURES, cfg, params)

    # One profile per call too: a 6-row matrix product sums in a different order
    # from the 1-row product the service computes.
    parts = [
        rx.build_features(parity_q.iloc[[i]].reset_index(drop=True), catalogue, parity_emb[[i]], cat_emb,
                          queries, idf, "family", cfg)
        for i in range(len(parity_q))
    ]
    Xp = pd.concat([p[0] for p in parts], ignore_index=True)
    qp = pd.concat([p[2] for p in parts], ignore_index=True)
    meta_p = pd.concat([p[3] for p in parts], ignore_index=True)
    parity_scores = model.predict(Xp[rx.HYBRID_FEATURES])

    out.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(out / "ranker.json"))
    np.save(out / "catalogue_embeddings.npy", cat_emb.astype("float32"))
    write_json(out / "catalogue.json", [
        {
            "candidate": row.Candidate,
            "family": row.Family,
            "description": rx.FAMILY_DESCRIPTIONS.get(row.Family, ""),
            "example_titles": [t for t in row.ExampleTitles.split("; ") if t],
            "skills": list(row.PrototypeSkills),
            "train_freq": int(row.TrainFreq),
            "prototype_text": row.PrototypeText,
        }
        for row in catalogue.itertuples(index=False)
    ])
    write_json(out / "priors.json", {
        "alpha": cfg.prior_alpha,
        "share": dict(zip(candidates, map(float, share))),
        "programs": {p: {c: float(v) for c, v in prior_table.loc[p].items()} for p in kept_programs},
        "program_counts": {p: int(program_counts[p]) for p in kept_programs},
    })
    write_json(out / "idf.json", idf)
    write_json(out / "programs.json", [
        {"key": key, "names": group["ProgramText"].tolist()}
        for key, group in program_names.groupby("ProgramKey", sort=True)
    ])
    write_json(out / "parity.json", {
        "profiles": PARITY_PROFILES,
        "features": [
            {"query": q, "candidate": c, **{f: float(Xp.iloc[i][f]) for f in rx.HYBRID_FEATURES},
             "score": float(parity_scores[i])}
            for i, (q, c) in enumerate(zip(qp, meta_p["candidate"]))
        ],
    })
    manifest = {
        "kind": "hireScope career-match bundle",
        "granularity": "role family",
        "encoder": cfg.encoder,
        "preprocess_version": rx.PREPROCESS_VERSION,
        "feature_columns": rx.HYBRID_FEATURES,
        "xgb_params": dict(cfg.xgb_params, **params),
        "prior_alpha": cfg.prior_alpha,
        "k_threshold": K,
        "training_queries": int(len(queries)),
        "training_rows": int(len(X)),
        "families": len(candidates),
        "source_commit": rx.git_commit(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_seconds": round(time.time() - started, 1),
        "reference_metrics": "Hybrid XGBRanker, cohort split W69+W70 -> W72: NDCG@5 0.445, Hit@5 0.573",
    }
    write_json(out / "manifest.json", manifest)
    allowed = (
        set(candidates) | {s for skills in family_skills.values() for s in skills} | set(idf)
        | {str(v).lower() for v in kept_programs} | {str(v).lower() for v in program_names["ProgramText"]}
        | {str(v).lower() for p in PARITY_PROFILES for v in p.values()}
    )
    scan = scan_bundle(out, queries, allowed)
    rx.LOGGER.info("bundle written to %s (%d families, scan %s)", out, len(candidates), scan)
    return manifest


def scan_bundle(out: Path, queries: pd.DataFrame, allowed: set) -> str:
    """
    Fails if any alumni identifier or a title held by fewer than K alumni appears
    in the bundle. `allowed` holds taxonomy labels and aggregated skill names,
    programme names and the invented parity profiles, which can coincide with a
    rare title ("data engineer") without coming from it.
    """
    text = "\n".join(p.read_text(encoding="utf-8").lower() for p in out.glob("*.json") if p.name != "ranker.json")
    ids = {str(i).lower() for i in queries["QueryID"] if len(str(i)) >= 6}
    rare = queries["ObservedTitle"].value_counts()
    rare_titles = {t for t, n in rare.items() if n < K and len(t) >= 12 and t not in allowed}
    offenders = [i for i in ids if i in text] + [t for t in rare_titles if f'"{t}"' in text]
    if offenders:
        raise SystemExit(f"bundle scan failed: {len(offenders)} record-level values found")
    return "clean"


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, default=EXPORT_DIR)
    args = parser.parse_args(argv)
    rx.logging.basicConfig(level=rx.logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manifest = export(args.out)
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
