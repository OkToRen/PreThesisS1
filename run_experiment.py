"""
Leakage-safe experiment runner for the alumni-derived career-role recommender.

Produces the empirical evidence for the paper "Alumni-Derived Job-Title
Recommendation for IT Fresh Graduates Using Sentence-BERT and XGBRanker".

Design decisions that differ from the original notebook, and why:

* The observed job title is never used as an input feature. Alumni queries are
  built only from pre-outcome evidence (study program, GPA, programme notes and,
  where available, the pre-graduation survey: skills, desired role, bootcamp,
  post-graduation plan). Employer fields (industry, company, position text) are
  post-outcome and excluded.
* Alumni skills are never inferred from the observed title. Candidate-side skill
  profiles come from current students (a population with no identifier overlap
  with the alumni), and query-side skills come from the pre-graduation survey.
* Prototypes, popularity, program priors, skill IDF and TF-IDF vocabularies are
  fitted on training data only. Training rows get out-of-fold statistics,
  because a leave-one-out count encodes the label itself.
* The ground-truth candidate is inserted only into training candidate sets,
  never into test retrieval.
* Test outcomes missing from the training vocabulary are reported and scored as
  zero credit end-to-end, not silently dropped.
* Scores are ranking scores, not probabilities. Nothing is exported as a
  confidence.

Usage (see README):

    python run_experiment.py all
    python run_experiment.py prepare
    python run_experiment.py experiment --split cohort
    python run_experiment.py report
    python -m unittest test_run_experiment -v

All generated files are written under ./artifacts (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("experiment")

# Bump when query/candidate text construction changes, so cached embeddings
# from an older preprocessing version can never be reused.
PREPROCESS_VERSION = "v3.0"

# Declared before results are inspected; everything else is secondary.
PRIMARY_METRIC = "ndcg@5"

# Works as a script and inside the generated notebook, where __file__ is absent.
ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ARTIFACTS = ROOT / "artifacts"
RUNS = ARTIFACTS / "runs"
LATEST = ARTIFACTS / "latest"
CACHE = ARTIFACTS / "cache"          # content-keyed, shared across runs
PRIVATE = ARTIFACTS / "private"      # salt and re-identification map; never shared
# Per-run output paths, rebound by configure_output_paths() at the start of a run.
TABLES = ARTIFACTS / "tables"
FIGURES = ARTIFACTS / "figures"
LATEX = ARTIFACTS / "latex"
TEMPLATES = ARTIFACTS / "templates"
ANNOTATION = ARTIFACTS / "annotation"


def configure_output_paths(run_dir: Path) -> None:
    """Point every writer at this run's own directory."""
    global TABLES, FIGURES, LATEX, TEMPLATES, ANNOTATION
    TABLES, FIGURES, LATEX = run_dir / "tables", run_dir / "figures", run_dir / "latex"
    TEMPLATES, ANNOTATION = run_dir / "templates", run_dir / "annotation"
    for directory in (run_dir, TABLES, FIGURES, LATEX, TEMPLATES, ANNOTATION):
        directory.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Privacy: pseudonymous identifiers and text scrubbing
# ===========================================================================
# Exported tables must not carry real student numbers. Identifiers are replaced
# by salted-hash pseudonyms that are stable within and across runs (same salt),
# so tables remain joinable, while the salt and the re-identification map stay
# in artifacts/private, which is git-ignored and must not be published.

ID_COLUMN_KINDS = {
    "qid": "alumni", "alumniid": "alumni", "contributing_qid": "alumni",
    "studentid": "student", "student_id": "student", "respondent_id": "respondent",
}
ID_PREFIXES = {"alumni": "ALM", "student": "STU", "respondent": "RSP"}
# Recognises this scheme's own output, so masking is idempotent.
PSEUDONYM_RE = re.compile(r"(?:ALM|STU|RSP|ID)-[A-Z][0-9a-f]{12}")

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# Domain-like tokens, including personal sites such as "name-surname.carrd.co/home".
# ".net" is deliberately absent so skills like "asp.net" survive.
URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b(?:[\w-]+\.)+(?:com|co|id|org|io|me|dev|site|xyz)\b(?:/\S*)?", re.I)
# The lookbehind also excludes letters, so a digit run inside an existing
# pseudonym (for example ALM-A0612a4bf91c3) is never rewritten, so masking
# stays idempotent.
PHONE_RE = re.compile(r"(?<![A-Za-z0-9.])(?:\+?62|0)\d{8,13}(?!\d)")
HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{3,}")
# A standalone 9-11 digit run. The lookbehind keeps it from matching the
# fractional part of a float such as 0.037996862, and the lookahead keeps it
# from matching a slice of a longer number.
BARE_ID_RE = re.compile(r"(?<![A-Za-z0-9.])\d{9,11}(?!\d)")


def scrub_text(value: object) -> object:
    """Remove contact details and personal links that users typed into free-text fields."""
    if not isinstance(value, str) or not value:
        return value
    text = EMAIL_RE.sub("[email]", value)
    text = URL_RE.sub("[url]", text)
    text = PHONE_RE.sub("[phone]", text)
    return HANDLE_RE.sub("[handle]", text)


@dataclass
class Pseudonymizer:
    """Salted-hash pseudonymisation with a local, unpublished re-identification map."""
    salt: str
    enabled: bool = True
    mapping: Dict[Tuple[str, str], str] = field(default_factory=dict)

    @classmethod
    def load_or_create(cls, enabled: bool = True, path: Optional[Path] = None) -> "Pseudonymizer":
        import secrets

        path = path or (PRIVATE / "id_salt.txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            salt = path.read_text(encoding="utf-8").strip()
        else:
            salt = secrets.token_hex(16)
            path.write_text(salt, encoding="utf-8")
            LOGGER.info("created a new pseudonymisation salt at %s (keep it private)", path)
        return cls(salt=salt, enabled=enabled)

    def code(self, raw: object, kind: str = "alumni") -> object:
        text = normalize_text(raw)
        if not self.enabled or not text:
            return raw
        if PSEUDONYM_RE.fullmatch(text):
            return raw   # already pseudonymised; re-masking must not re-code it
        key = (kind, text)
        if key not in self.mapping:
            digest = hashlib.sha256(f"{self.salt}|{kind}|{text}".encode()).hexdigest()
            # A leading letter guarantees the pseudonym can never be read as, or
            # pattern-matched as, a student number.
            letter = "ABCDEFGHJKLMNPQRSTUVWXYZ"[int(digest[:2], 16) % 24]
            self.mapping[key] = f"{ID_PREFIXES.get(kind, 'ID')}-{letter}{digest[:12]}"
        return self.mapping[key]

    def mask_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Pseudonymise identifier columns, scrub free text, and catch stray identifiers."""
        if not self.enabled or df.empty:
            return df
        out = df.copy()
        for column in out.columns:
            kind = ID_COLUMN_KINDS.get(str(column).lower())
            if kind:
                out[column] = out[column].map(lambda v: self.code(v, kind))
                continue
            # Text columns are object dtype on pandas 2 and str dtype on pandas 3,
            # so test for "not numeric" rather than for a specific dtype.
            if pd.api.types.is_object_dtype(out[column]) or pd.api.types.is_string_dtype(out[column]):
                out[column] = out[column].map(scrub_text)
                # Safety net: identifiers embedded in text (e.g. "9000000001 -> role").
                out[column] = out[column].map(
                    lambda v: BARE_ID_RE.sub(lambda m: str(self.code(m.group(0), "alumni")), v)
                    if isinstance(v, str) else v
                )
        return out

    def collisions(self) -> List[str]:
        counts = Counter(self.mapping.values())
        return [code for code, n in counts.items() if n > 1]

    def save_map(self) -> Optional[Path]:
        if not self.enabled or not self.mapping:
            return None
        clashes = self.collisions()
        if clashes:   # 48 bits over a few thousand ids makes this effectively impossible
            raise RuntimeError(f"pseudonym collision for {len(clashes)} codes; change the salt")
        PRIVATE.mkdir(parents=True, exist_ok=True)
        path = PRIVATE / "id_map.csv"
        frame = pd.DataFrame(
            [{"kind": kind, "real_id": raw, "pseudonym": code} for (kind, raw), code in sorted(self.mapping.items())]
        )
        frame.to_csv(path, index=False)
        (PRIVATE / "README.txt").write_text(
            "This directory re-identifies pseudonymous IDs and must never be published,\n"
            "committed, or sent with results. id_salt.txt reproduces the pseudonyms;\n"
            "id_map.csv maps them back to real student numbers.\n",
            encoding="utf-8",
        )
        return path

    def fingerprint(self) -> str:
        return hashlib.sha256(self.salt.encode()).hexdigest()[:16]


MASKER = Pseudonymizer(salt="", enabled=False)   # replaced at run start


# ===========================================================================
# Configuration
# ===========================================================================

@dataclass
class Config:
    students_path: str = "data.xlsx"
    survey_path: str = "CV.xlsx"
    alumni_paths: Tuple[str, ...] = (
        "SoCS - Data Responden Calon W69 (2).xlsx",
        "SoCS - Data Responden Calon W70 (2).xlsx",
        "SoCS - Data Responden Calon W72.xlsx",
    )
    encoder: str = "sentence-transformers/all-mpnet-base-v2"
    random_state: int = 42
    cv_folds: int = 5
    oof_folds: int = 5
    validation_fraction: float = 0.2
    bootstrap_samples: int = 1000
    annotation_sample_size: int = 150
    random_baseline_seeds: int = 20
    tuning_trials: int = 12
    tune: bool = True
    prior_alpha: float = 10.0
    tail_weight_power: float = 0.5
    # Two-stage retrieval cutoffs per candidate granularity.
    retrieval_cutoffs_family: Tuple[int, ...] = (1, 3, 5, 10)
    retrieval_cutoffs_title: Tuple[int, ...] = (5, 10, 25, 50, 100)
    rerank_cutoff_family: int = 10
    rerank_cutoff_title: int = 50
    # Negative sampling for the large raw-title vocabulary.
    train_negatives: int = 30
    head_min_freq: int = 75
    mid_min_freq: int = 30
    xgb_params: Dict[str, object] = field(default_factory=lambda: {
        "objective": "rank:ndcg", "tree_method": "hist", "learning_rate": 0.05,
        "max_depth": 5, "n_estimators": 250, "subsample": 0.9,
        "colsample_bytree": 0.9, "reg_lambda": 1.0, "min_child_weight": 1,
        "gamma": 0.0, "reg_alpha": 0.0,
    })

    # Sensitive and post-outcome fields are never read as features. Asserted
    # in the self-tests and recorded in the run configuration.
    sensitive_fields: Tuple[str, ...] = ("Gender", "Nama", "Name", "Email", "Telepon", "STUDENT NAME")
    post_outcome_fields: Tuple[str, ...] = (
        "Posisi", "Industri", "Jenis usaha", "Nama Perusahaan/ Usaha", "Nama Perusahaan",
        "Level Jabatan", "Posisi Pekerjaan (Ex: Programmer, Developer, dll)",
        "Apakah sudah mendapatkan pekerjaan?", "Kriteria Usaha/ Omzet",
    )


# ===========================================================================
# Text normalisation
# ===========================================================================

PLACEHOLDERS = {"", "-", "--", "nan", "none", "null", "n/a", "na", "0", "0.0"}


def normalize_text(value: object) -> str:
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).replace("\u00a0", " ").replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text.replace("\n", " ").replace("\r", " ")).strip()
    return "" if text.lower() in PLACEHOLDERS else text


TITLE_SYNONYMS = {
    "fullstack developer": "full stack developer", "full-stack developer": "full stack developer",
    "software developer": "software engineer", "programmer": "software engineer",
    "backend developer": "backend engineer", "frontend developer": "front end developer",
    "penetration tester": "pentester", "cybersecurity analyst": "cyber security analyst",
    "ui ux designer": "ui/ux designer", "uiux designer": "ui/ux designer",
}


def normalize_title(title: object) -> str:
    text = normalize_text(title).lower().replace("&", " and ")
    text = re.sub(r"[()\[\]{}]", " ", text)
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"[^a-z0-9/+\- ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return TITLE_SYNONYMS.get(text, text)


def norm_id(value: object) -> str:
    """Identifiers stay strings; trailing float artefacts are removed."""
    return re.sub(r"\s+", "", re.sub(r"\.0$", "", normalize_text(value)))


def compact_join(values: Iterable[object]) -> str:
    return " ".join(v for v in (normalize_text(x) for x in values) if v)


def labelled_text(sections: Dict[str, object]) -> str:
    return " ".join(f"{k}: {normalize_text(v)}." for k, v in sections.items() if normalize_text(v))


SKILL_ALIASES = {
    "js": "javascript", "java script": "javascript", "reactjs": "react", "react js": "react",
    "react.js": "react", "nodejs": "node.js", "node js": "node.js", "node": "node.js",
    "nextjs": "next.js", "next js": "next.js", "phyton": "python", "pyhton": "python",
    "phtyon": "python", "pyton": "python", "postgres": "postgresql", "postgre": "postgresql",
    "tailwindcss": "tailwind", "tailwind css": "tailwind", "html5": "html", "css3": "css",
    "c language": "c", "csharp": "c#", "c sharp": "c#", "asp.net": ".net", "dotnet": ".net",
    "golang": "go", "microsoft excel": "excel", "ms excel": "excel", "burpsuite": "burp suite",
    "burpsuit": "burp suite", "adobe photoshop": "photoshop", "r studio": "rstudio",
    "scikit learn": "scikit-learn", "sklearn": "scikit-learn", "tensor flow": "tensorflow",
    "ux design": "ui/ux design", "ui design": "ui/ux design", "ui/ux": "ui/ux design",
    "pentesting": "penetration testing", "pen testing": "penetration testing",
}
SKILL_STOPWORDS = {"dll", "etc", "basic", "it", "programming", "coding", "soft skill", "soft skills", "and", "dan", "-"}


def normalize_skill(token: str) -> str:
    text = normalize_text(token).lower().strip(" .")
    text = re.sub(r"\(.*?\)", " ", text)
    text = re.sub(r"^(basic|advanced|intermediate)\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" .:")
    if not text or len(text) > 40 or "http" in text or ":" in text:
        return ""
    text = SKILL_ALIASES.get(text, text)
    return "" if text in SKILL_STOPWORDS else text


def parse_skills(value: object) -> List[str]:
    parts = re.split(r"[;,|/&]+|\s+\bdan\b\s+|\s+\band\b\s+", normalize_text(value))
    return sorted({s for s in (normalize_skill(p) for p in parts) if s})


def parse_title_candidates(value: object) -> List[str]:
    parts = re.split(r"\s*(?:,|;|\||\bor\b|\bdan\b)\s*", normalize_text(value), flags=re.IGNORECASE)
    out: List[str] = []
    for part in parts:
        title = normalize_title(part)
        if title and title not in out:
            out.append(title)
    return out


# ===========================================================================
# Role-family taxonomy (deterministic, auditable)
# ===========================================================================

TITLE_TYPOS = {
    "develover": "developer", "develope": "developer", "progammer": "programmer",
    "programer": "programmer", "assosiate": "associate", "associated": "associate",
    "stacj": "stack", "engineee": "engineer", "bussiness": "business", "busines": "business",
    "inteligence": "intelligence", "analysist": "analyst", "analys": "analyst",
    "consultatnt": "consultant", "consultan": "consultant", "technichal": "technical",
    "spesialist": "specialist", "ataff": "staff", "stafg": "staff", "staf": "staff",
    "freelence": "freelance", "artchitect": "architect", "projek": "project",
    "aplication": "application", "exective": "executive", "assitant": "assistant",
    "assitance": "assistant", "recources": "resources", "prodcution": "production",
    "wesbite": "website", "restarurant": "restaurant", "fullstack": "full stack",
    "frontend": "front end", "backend": "back end",
}

ROLE_FAMILY_RULES: List[Tuple[str, str]] = [
    ("entrepreneur / business owner", r"(?<!product )owner|pemilik|founder|\bceo\b|\bcto\b|\bcoo\b|chief (technology|technical|executive|operating)|pengusaha|wirausaha|komisaris|shareholder|self employed|family business|bisnis|orang tua|penerus|^anak$|pengelola|usaha"),
    ("cyber security", r"secur|devsecops|pentest|penetration|\bsoc\b|cyber|red team|blue team|forensic|vapt|offensive|\bdlp\b|\bt1 analyst\b"),
    ("qa / software tester", r"\bqa\b|quality assurance|quality control|\bqc\b|tester|testing|\bsdet\b|test engineer|quality engineer|\buat\b|in test"),
    ("ui/ux designer", r"\bui\b|\bux\b|product design|user experience|experience design"),
    ("business operations / management", r"data entry|people|human resources|\bhr\b|resources and development|trader|stock"),
    ("data scientist / ml engineer", r"data scien|machine learning|\bml\b|\bai\b|artificial intelligence|\bllm\b|bioinformatics|quantitative"),
    ("data engineer", r"data engineer|\betl\b|data warehouse|database|data center|data management|enterprise data"),
    ("data / bi analyst", r"data analy|data analis|business intel|\bbi\b|data intelligence|analytic|data annotation|product data|\bdata\b"),
    ("business / system analyst", r"business analy|system analy|functional analy|business architecture|it analyst|technology strategy|project analyst|\bit bus"),
    ("devops / cloud / infrastructure", r"devops|cloud|site reliability|\bsre\b|infrastructure|network|sysadmin|system admin|\bnoc\b|deployment engineer|system engineer|oss engineer|on premise|storage"),
    ("game developer", r"game|unity|simulator"),
    ("creative / multimedia", r"artist|\b2d\b|\b3d\b|graphic|desainer|video|editor|editing|photograph|fotograf|content creator|youtuber|streamer|streaming|art director|drafter|pixel|creative|modeler|musician|aktris|camera|\bdesign\b"),
    ("mobile developer", r"\bios\b|android|mobile|flutter|swift|kotlin"),
    ("full stack developer", r"full ?stack|front and back end|full developer"),
    ("front end developer", r"front ?end"),
    ("back end engineer", r"back ?end"),
    ("web developer", r"\bweb|website"),
    ("educator", r"teacher|\bguru\b|pengajar|tutor|instructor|lecturer|dosen|coach|mentor|subject coordinator|kepala sekolah|\bles\b|tentor"),
    ("management trainee", r"management trainee|\bodp\b|development program|future leader|graduate trainee|\bbflp\b|banking academy|leader program"),
    ("product / project manager", r"product manag|product owner|project manag|\bpm\b|\bpmo\b|scrum|product specialist|project officer|project staff|product intern|team product|delivery lead"),
    ("it consultant", r"consult|\bsap\b|\berp\b|oracle|\bd365\b|solution architect|solution engineer|solutions? specialist|presales?|technical analyst|\brpa\b|odoo"),
    ("software engineer", r"software|developer|programmer|programming|coding|\bdev\b|engineer|\bapp\b|application|apps|java|python|\bnet\b|automation|prodev|\biot\b|development"),
    ("it support", r"\bit\b|\bict\b|helpdesk|technical support|support|\bmis\b|computer|teknisi|instalasi|\bite\b"),
    ("marketing / sales", r"marketing|sales|pemasaran|account executive|seller|e commerce|online shop|marketplace|social media|influencer|\bagen\b|agency|relationship officer|ambassador|brand|merchant|asuransi"),
    ("business operations / management", r"admin|finance|financial|accountant|accounting|purchasing|procurement|hris|logistic|supply chain|operation|operasional|budget|risk|audit|kasir|teller|barista|koki|gudang|inventory|warehouse|material controller|planner|impor|bendahara|translator|customer service|cust experience|transport|restaurant|produksi|strateg|resources|assistant|asisten|verifikator"),
    ("entrepreneur / business owner", r"direktur|direksi|dirut|\bdirector\b|general manager"),
    ("business operations / management", r"manager|manajer|supervisor|\bhead\b|kepala"),
]
UNSPECIFIED_FAMILY = "unspecified"

RELATED_FAMILY_GROUPS = [
    {"software engineer", "back end engineer", "front end developer", "full stack developer", "web developer", "mobile developer"},
    {"data / bi analyst", "data engineer", "data scientist / ml engineer", "business / system analyst"},
    {"devops / cloud / infrastructure", "it support"},
    {"ui/ux designer", "creative / multimedia"},
    {"game developer", "creative / multimedia"},
    {"game developer", "software engineer"},
    {"qa / software tester", "software engineer"},
    {"it consultant", "business / system analyst"},
    {"product / project manager", "business / system analyst"},
    {"marketing / sales", "business operations / management"},
]

FAMILY_DESCRIPTIONS = {
    "software engineer": "builds software applications; programming, algorithms, java, python, c#, .net",
    "back end engineer": "server-side development; apis, databases, node.js, golang, laravel, spring",
    "front end developer": "web user interfaces; html, css, javascript, react, vue, angular",
    "full stack developer": "front end and back end web application development",
    "web developer": "websites and web applications; php, laravel, wordpress, javascript",
    "mobile developer": "ios and android apps; swift, kotlin, flutter, react native",
    "game developer": "video game programming and design; unity, unreal, c#, game design",
    "data / bi analyst": "data analysis, dashboards, reporting; sql, excel, tableau, power bi",
    "data engineer": "data pipelines, etl, data warehouses, databases; sql, spark, airflow",
    "data scientist / ml engineer": "machine learning, statistics, artificial intelligence; python, tensorflow, pytorch",
    "business / system analyst": "requirements analysis, business processes, system design documentation",
    "qa / software tester": "software testing, quality assurance, test automation, selenium",
    "devops / cloud / infrastructure": "cloud, servers, networking, ci/cd, docker, kubernetes, linux, aws",
    "cyber security": "penetration testing, security operations, vulnerability assessment, network security",
    "ui/ux designer": "user interface and user experience design; figma, prototyping, user research",
    "creative / multimedia": "graphic design, 2d/3d art, video editing, content creation",
    "it consultant": "technical consulting, erp and sap implementation, solution architecture",
    "it support": "it helpdesk, hardware and software support, troubleshooting",
    "product / project manager": "product and project management, agile, scrum, planning",
    "entrepreneur / business owner": "running a startup or family business, entrepreneurship",
    "educator": "teaching, tutoring, coding instruction",
    "marketing / sales": "marketing, sales, digital marketing, e-commerce, social media",
    "business operations / management": "administration, finance, operations, human resources, management",
    "management trainee": "corporate management development and graduate trainee programmes",
}


def clean_title_text(title: object) -> str:
    text = normalize_title(title).replace("-", " ").replace("/", " ")
    return re.sub(r"\s+", " ", " ".join(TITLE_TYPOS.get(w, w) for w in text.split())).strip()


def title_family_reason(title: object) -> Tuple[str, int, str]:
    text = clean_title_text(title)
    if not text:
        return UNSPECIFIED_FAMILY, -1, "empty title"
    for rule_no, (family, pattern) in enumerate(ROLE_FAMILY_RULES):
        match = re.search(pattern, text)
        if match:
            return family, rule_no, match.group(0)
    return UNSPECIFIED_FAMILY, -1, "no rule matched"


def title_family(title: object) -> str:
    return title_family_reason(title)[0]


def title_seniority(title: object) -> str:
    text = clean_title_text(title)
    if re.search(r"\b(intern|internship|magang|trainee|apprentice)\b", text):
        return "intern/trainee"
    if re.search(r"\b(junior|jr)\b", text):
        return "junior"
    if re.search(r"\b(senior|sr|lead|head|principal)\b", text):
        return "senior/lead"
    return "unspecified"


def family_relatedness(candidate: str, observed: str) -> int:
    """Relevance policy: 3 = verified exact outcome, 2 = documented related family, 0 = other."""
    if not observed or not candidate:
        return 0
    if candidate == observed:
        return 3
    return 2 if any(candidate in g and observed in g for g in RELATED_FAMILY_GROUPS) else 0


def title_relatedness(candidate_title: str, observed_title: str) -> int:
    if not observed_title or not candidate_title:
        return 0
    if candidate_title == observed_title:
        return 3
    cf, of = title_family(candidate_title), title_family(observed_title)
    if cf == UNSPECIFIED_FAMILY or of == UNSPECIFIED_FAMILY:
        return 0
    return 2 if cf == of or family_relatedness(cf, of) == 2 else 0


PROGRAM_RULES = [
    ("cyber security", r"cyber"), ("game technology", r"game"), ("mobile application", r"mobile"),
    ("data science", r"data science"), ("database technology", r"database"),
    ("intelligent system", r"intelligent"), ("interactive multimedia", r"multimedia"),
    ("internet of things", r"internet of things|\biot\b"), ("digital creative", r"digital creative"),
    ("network technology", r"network"), ("software engineering", r"software engineering"),
    ("cs mathematics/statistics", r"mathematics|statistics"),
]


def program_key(text: object) -> str:
    value = normalize_text(text).lower()
    for key, pattern in PROGRAM_RULES:
        if re.search(pattern, value):
            return key
    return "computer science"


def text_families(value: object) -> set:
    families = {title_family(t) for t in parse_title_candidates(value)}
    return {f for f in families if f != UNSPECIFIED_FAMILY}


# ===========================================================================
# Data preparation
# ===========================================================================

ALUMNI_COLUMNS = {
    "id": ["NIM"], "secondary_id": ["Binusian ID"], "title": ["Posisi"],
    "program": ["Peminatan", "Programs", "Study Program "], "gpa": ["IPK"],
    "programme_note": ["Keterangan Program"], "wave": ["Wisuda"],
}
SURVEY_COLUMNS = {
    "id": ["Student ID"], "status": ["Apakah sudah mendapatkan pekerjaan?"],
    "skills": ["Skill yang dikuasai (Laravel, Pyhton, dll)"],
    "desired": ["Posisi yang diminati (Ex: Programmer, Developer, dll)"],
    "bootcamp": ["Bootcamp"], "plan": ["Rencana setelah wisuda"], "wave": ["Wisuda"],
}
STUDENT_COLUMNS = {
    "id": ["STUDENT ID"], "program": ["PEMINATAN", "ACADEMIC PROGRAM"], "gpa": ["GPA"],
    "desired": ["DESIRED JOB POSITION"], "internship_role": ["POSITION/TOPIC"],
    "skills": ["Skill"], "track": ["TRACK ID"],
}
BOOTCAMP_EXPANSION = {"be": "back end", "fe": "front end", "qa": "quality assurance", "cyber": "cyber security"}


def header_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_text(value).lower())


def pick_column(df: pd.DataFrame, aliases: Sequence[str]) -> Optional[str]:
    lookup = {}
    for column in df.columns:
        lookup.setdefault(header_key(column), column)
    for alias in aliases:
        if header_key(alias) in lookup:
            return lookup[header_key(alias)]
    return None


def coalesce(df: pd.DataFrame, aliases: Sequence[str]) -> pd.Series:
    result = pd.Series([""] * len(df), index=df.index, dtype="object")
    for alias in aliases:
        column = pick_column(df, [alias])
        if column is None:
            continue
        values = df[column].map(normalize_text)
        result = result.mask(result.eq("") & values.ne(""), values)
    return result


def read_sheet(path: Path, preferred_sheet: str = "SoCS") -> pd.DataFrame:
    excel = pd.ExcelFile(path)
    sheet = preferred_sheet if preferred_sheet in excel.sheet_names else excel.sheet_names[0]
    # Identifier-like columns are read as strings so joins never depend on float formatting.
    frame = pd.read_excel(path, sheet_name=sheet, dtype=object)
    frame["__source_file"] = path.name
    frame["__source_sheet"] = sheet
    return frame


def cohort_from_filename(name: str) -> str:
    match = re.search(r"W(\d+)", name)
    return f"W{match.group(1)}" if match else "unknown"


def load_alumni(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (alumni, conflicts). Identifiers stay strings; duplicates resolved by latest cohort."""
    frames = []
    for raw_path in cfg.alumni_paths:
        path = ROOT / raw_path
        if not path.exists():
            raise FileNotFoundError(f"missing alumni workbook: {path}")
        raw = read_sheet(path)
        frame = pd.DataFrame({
            "AlumniID": coalesce(raw, ALUMNI_COLUMNS["id"]).map(norm_id),
            "SecondaryID": coalesce(raw, ALUMNI_COLUMNS["secondary_id"]).map(norm_id),
            "RawTitle": coalesce(raw, ALUMNI_COLUMNS["title"]),
            "ProgramText": raw.apply(
                lambda r: compact_join([r.get(pick_column(raw, [a]), "") for a in ALUMNI_COLUMNS["program"]]), axis=1
            ),
            "GPA": pd.to_numeric(coalesce(raw, ALUMNI_COLUMNS["gpa"]), errors="coerce").fillna(0.0),
            "ProgrammeNote": coalesce(raw, ALUMNI_COLUMNS["programme_note"]),
            "Cohort": cohort_from_filename(path.name),
            "SourceFile": raw["__source_file"],
        })
        frames.append(frame)
    alumni = pd.concat(frames, ignore_index=True)

    # Deterministic duplicate resolution: keep the latest cohort per identity.
    alumni["CohortOrder"] = alumni["Cohort"].str.extract(r"(\d+)").astype(int)
    duplicated_ids = alumni.loc[alumni["AlumniID"].ne("") & alumni["AlumniID"].duplicated(keep=False), "AlumniID"]
    conflicts = []
    for alumni_id, group in alumni[alumni["AlumniID"].isin(set(duplicated_ids))].groupby("AlumniID"):
        titles = sorted({normalize_title(t) for t in group["RawTitle"] if normalize_text(t)})
        conflicts.append({
            "AlumniID_hash": hashlib.sha1(alumni_id.encode()).hexdigest()[:10],
            "records": len(group), "cohorts": ", ".join(sorted(group["Cohort"])),
            "distinct_normalized_titles": len(titles),
            "resolution": "kept latest cohort",
        })
    alumni = (
        alumni.sort_values(["AlumniID", "CohortOrder"], ascending=[True, False])
        .drop_duplicates(subset=["AlumniID"], keep="first")
        .reset_index(drop=True)
    )
    alumni["TitleNorm"] = alumni["RawTitle"].map(normalize_title)
    alumni["ObservedFamily"] = alumni["RawTitle"].map(title_family)
    alumni["Seniority"] = alumni["RawTitle"].map(title_seniority)
    alumni["ProgramKey"] = alumni["ProgramText"].map(program_key)
    return alumni, pd.DataFrame(conflicts)


def load_survey(cfg: Config) -> pd.DataFrame:
    """Pre-graduation survey, restricted to students without a job at survey time."""
    path = ROOT / cfg.survey_path
    if not path.exists():
        raise FileNotFoundError(f"missing survey workbook: {path}")
    raw = read_sheet(path, preferred_sheet="Sheet1")
    status = coalesce(raw, SURVEY_COLUMNS["status"]).str.lower()
    survey = pd.DataFrame({
        "AlumniID": coalesce(raw, SURVEY_COLUMNS["id"]).map(norm_id),
        "SurveySkills": coalesce(raw, SURVEY_COLUMNS["skills"]),
        "SurveyDesired": coalesce(raw, SURVEY_COLUMNS["desired"]),
        "SurveyBootcamp": coalesce(raw, SURVEY_COLUMNS["bootcamp"]).map(
            lambda v: BOOTCAMP_EXPANSION.get(normalize_text(v).lower(), normalize_text(v))
        ),
        "SurveyPlan": coalesce(raw, SURVEY_COLUMNS["plan"]),
        "SurveyWave": coalesce(raw, SURVEY_COLUMNS["wave"]),
        "JobAtSurvey": status,
    })
    survey = survey[survey["AlumniID"].ne("")]
    pre_outcome = survey[survey["JobAtSurvey"].eq("belum")].drop(columns=["JobAtSurvey"])
    return (
        pre_outcome.groupby("AlumniID", as_index=False)
        .agg(lambda s: "; ".join(sorted({normalize_text(v) for v in s if normalize_text(v)})))
    )


def load_students(cfg: Config) -> pd.DataFrame:
    path = ROOT / cfg.students_path
    if not path.exists():
        raise FileNotFoundError(f"missing student workbook: {path}")
    raw = read_sheet(path, preferred_sheet="Sheet1")
    students = pd.DataFrame({
        "StudentID": coalesce(raw, STUDENT_COLUMNS["id"]).map(norm_id),
        "ProgramText": raw.apply(
            lambda r: compact_join([r.get(pick_column(raw, [a]), "") for a in STUDENT_COLUMNS["program"]]), axis=1
        ),
        "GPA": pd.to_numeric(coalesce(raw, STUDENT_COLUMNS["gpa"]), errors="coerce").fillna(0.0),
        "Desired": coalesce(raw, STUDENT_COLUMNS["desired"]),
        "InternshipRole": coalesce(raw, STUDENT_COLUMNS["internship_role"]),
        "Skills": coalesce(raw, STUDENT_COLUMNS["skills"]),
        "Track": coalesce(raw, STUDENT_COLUMNS["track"]),
    })
    students = students[students["StudentID"].ne("")].drop_duplicates(subset=["StudentID"]).reset_index(drop=True)
    students["ProgramKey"] = students["ProgramText"].map(program_key)
    students["SkillList"] = students["Skills"].map(parse_skills)
    students["InterestFamilies"] = [
        text_families(d) | text_families(i) for d, i in zip(students["Desired"], students["InternshipRole"])
    ]
    students["ProfileText"] = [
        labelled_text({"Study program": p, "Skills": s, "Desired role": d, "Internship role": i})
        for p, s, d, i in zip(students["ProgramText"], students["Skills"], students["Desired"], students["InternshipRole"])
    ]
    students["HasProfileEvidence"] = [
        float(bool(s) or bool(f)) for s, f in zip(students["SkillList"], students["InterestFamilies"])
    ]
    return students


def build_queries(alumni: pd.DataFrame, survey: pd.DataFrame) -> pd.DataFrame:
    """Alumni queries built only from pre-outcome evidence."""
    merged = alumni.merge(survey, on="AlumniID", how="left").fillna({
        "SurveySkills": "", "SurveyDesired": "", "SurveyBootcamp": "", "SurveyPlan": "", "SurveyWave": "",
    })
    queries = pd.DataFrame({
        "QueryID": merged["AlumniID"],
        "Cohort": merged["Cohort"],
        "CohortOrder": merged["CohortOrder"],
        "ProgramKey": merged["ProgramKey"],
        "ProgramText": merged["ProgramText"],
        "GPA": merged["GPA"],
        "Skills": merged["SurveySkills"],
        "Desired": merged["SurveyDesired"],
        "Bootcamp": merged["SurveyBootcamp"],
        "Plan": merged["SurveyPlan"],
        "ProgrammeNote": merged["ProgrammeNote"],
        # Targets only - never used as features.
        "ObservedTitle": merged["TitleNorm"],
        "ObservedFamily": merged["ObservedFamily"],
        "Seniority": merged["Seniority"],
    })
    queries["HasSurvey"] = merged["SurveySkills"].ne("") | merged["SurveyDesired"].ne("") | merged["SurveyPlan"].ne("")
    queries["SkillList"] = queries["Skills"].map(parse_skills)
    queries["InterestFamilies"] = [
        text_families(d) | text_families(b) for d, b in zip(queries["Desired"], queries["Bootcamp"])
    ]
    queries["HasProfileEvidence"] = [
        float(bool(s) or bool(f)) for s, f in zip(queries["SkillList"], queries["InterestFamilies"])
    ]
    queries["ProfileText"] = [
        labelled_text({"Study program": p, "Skills": s, "Desired role": d,
                       "Plan after graduation": pl, "Enrichment": compact_join([n, b])})
        for p, s, d, pl, n, b in zip(queries["ProgramText"], queries["Skills"], queries["Desired"],
                                     queries["Plan"], queries["ProgrammeNote"], queries["Bootcamp"])
    ]
    return queries.reset_index(drop=True)


def external_family_skills(students: pd.DataFrame, alumni_ids: set, max_skills: int = 40, min_count: int = 2):
    """Family skill profiles from current students only (verified disjoint from alumni)."""
    usable = students[~students["StudentID"].isin(alumni_ids)]
    counts: Dict[str, Counter] = {}
    for skills, families in zip(usable["SkillList"], usable["InterestFamilies"]):
        if not skills:
            continue
        for family in families:
            counts.setdefault(family, Counter()).update(skills)
    return {
        family: [s for s, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])) if n >= min_count][:max_skills]
        for family, c in counts.items()
    }


# ===========================================================================
# Embedding cache
# ===========================================================================

_MODEL_CACHE: Dict[str, object] = {}


def embedding_cache_key(model_name: str, texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(model_name.encode())
    digest.update(PREPROCESS_VERSION.encode())
    digest.update(str(len(texts)).encode())
    for text in texts:
        digest.update(b"\x00")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()[:32]


def encode_texts(texts: Sequence[str], model_name: str, use_cache: bool = True) -> np.ndarray:
    """Encode with SBERT. Cache keys cover model, preprocessing version and exact content."""
    texts = list(texts)
    if not texts:
        return np.zeros((0, 768), dtype="float32")
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / f"emb_{embedding_cache_key(model_name, texts)}.npy"
    if use_cache and cache_file.exists():
        LOGGER.info("embedding cache hit (%d texts)", len(texts))
        return np.load(cache_file)
    from sentence_transformers import SentenceTransformer

    if model_name not in _MODEL_CACHE:
        LOGGER.info("loading encoder %s", model_name)
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    LOGGER.info("encoding %d texts", len(texts))
    vectors = _MODEL_CACHE[model_name].encode(
        texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    if use_cache:
        np.save(cache_file, vectors)
    return vectors


# ===========================================================================
# Candidate catalogue, statistics and features
# ===========================================================================

FEATURE_GROUPS = {
    "semantic": ["cosine_sim"],
    "skills": ["skill_overlap", "skill_jaccard", "skill_idf_coverage"],
    "desired_position": ["interest_match", "interest_related"],
    "structured": ["program_prior", "student_gpa", "has_profile_evidence"],
    "title_frequency": ["popularity_log_share"],
}
HYBRID_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
STRUCTURED_ONLY = ["program_prior", "popularity_log_share", "student_gpa"]
SEMANTIC_ONLY = ["cosine_sim"]


def skill_idf(skill_lists: Sequence[Sequence[str]]) -> Dict[str, float]:
    document_frequency = Counter()
    for skills in skill_lists:
        document_frequency.update(set(skills))
    n = max(len(skill_lists), 1)
    return {skill: math.log(n / (1.0 + df)) for skill, df in document_frequency.items()}


def build_catalogue(train_queries: pd.DataFrame, family_skills: Dict[str, List[str]], granularity: str) -> pd.DataFrame:
    """Candidate catalogue fitted on training queries only."""
    label_column = "ObservedFamily" if granularity == "family" else "ObservedTitle"
    rows = []
    for candidate, group in train_queries.groupby(label_column):
        if not candidate or candidate == UNSPECIFIED_FAMILY:
            continue
        family = candidate if granularity == "family" else title_family(candidate)
        skills = family_skills.get(family, [])
        titles = group["ObservedTitle"].value_counts().index[:8].tolist()
        rows.append({
            "Candidate": candidate,
            "Family": family,
            "TrainFreq": len(group),
            "PrototypeSkills": skills,
            "ExampleTitles": "; ".join(titles),
            "PrototypeText": labelled_text({
                "Role": candidate,
                "Description": FAMILY_DESCRIPTIONS.get(family, ""),
                "Typical titles": ", ".join(titles),
                "Skills": ", ".join(skills[:20]),
            }),
        })
    return pd.DataFrame(rows).sort_values("Candidate").reset_index(drop=True)


def outcome_statistics(stat_queries: pd.DataFrame, candidates: Sequence[str], granularity: str, alpha: float):
    label_column = "ObservedFamily" if granularity == "family" else "ObservedTitle"
    counts = stat_queries[label_column].value_counts().reindex(candidates, fill_value=0).to_numpy(dtype=float)
    share = (counts + 1.0) / (counts.sum() + len(candidates))
    crosstab = (
        pd.crosstab(stat_queries["ProgramKey"], stat_queries[label_column])
        .reindex(columns=candidates, fill_value=0)
    )
    prior = (crosstab.to_numpy(dtype=float) + alpha * share) / (crosstab.sum(axis=1).to_numpy()[:, None] + alpha)
    return share, pd.DataFrame(prior, index=crosstab.index, columns=candidates)


def relevance(candidate: str, observed: str, granularity: str) -> int:
    return family_relatedness(candidate, observed) if granularity == "family" else title_relatedness(candidate, observed)


def build_features(
    queries: pd.DataFrame,
    catalogue: pd.DataFrame,
    query_emb: np.ndarray,
    cat_emb: np.ndarray,
    stat_queries: pd.DataFrame,
    idf: Dict[str, float],
    granularity: str,
    cfg: Config,
    candidate_subsets: Optional[List[Sequence[int]]] = None,
):
    """
    Query x candidate features in query-major order.

    `candidate_subsets` restricts the candidates per query (used for training
    negative sampling and for shared-candidate reranking). Statistics come from
    `stat_queries`, which must never contain the queries being featurised.
    """
    candidates = catalogue["Candidate"].tolist()
    share, prior_table = outcome_statistics(stat_queries, candidates, granularity, cfg.prior_alpha)
    prior = prior_table.reindex(queries["ProgramKey"]).to_numpy(copy=True)
    missing = np.isnan(prior).any(axis=1)
    prior[missing] = share
    popularity = np.log(share)
    cosine = query_emb @ cat_emb.T
    catalogue_skills = [set(s) for s in catalogue["PrototypeSkills"]]

    rows, labels, qids, meta = [], [], [], []
    for qi, query in enumerate(queries.itertuples(index=False)):
        subset = range(len(candidates)) if candidate_subsets is None else candidate_subsets[qi]
        q_skills = set(query.SkillList)
        idf_total = sum(idf.get(s, 1.0) for s in q_skills)
        observed = getattr(query, "ObservedFamily" if granularity == "family" else "ObservedTitle", "")
        for ci in subset:
            candidate = candidates[ci]
            shared = q_skills & catalogue_skills[ci]
            union = q_skills | catalogue_skills[ci]
            family = catalogue["Family"].iloc[ci]
            rows.append((
                float(cosine[qi, ci]),
                float(len(shared)),
                len(shared) / max(len(union), 1),
                (sum(idf.get(s, 1.0) for s in shared) / idf_total) if idf_total > 0 else 0.0,
                float(family in query.InterestFamilies),
                float(any(family_relatedness(family, i) == 2 for i in query.InterestFamilies)),
                float(prior[qi, ci]),
                float(query.GPA or 0.0),
                float(query.HasProfileEvidence),
                float(popularity[ci]),
            ))
            labels.append(relevance(candidate, observed, granularity))
            qids.append(str(query.QueryID))
            meta.append((str(query.QueryID), candidate, family, observed, ";".join(sorted(shared))))

    columns = ["cosine_sim", "skill_overlap", "skill_jaccard", "skill_idf_coverage", "interest_match",
               "interest_related", "program_prior", "student_gpa", "has_profile_evidence", "popularity_log_share"]
    X = pd.DataFrame(rows, columns=columns)
    meta_df = pd.DataFrame(meta, columns=["qid", "candidate", "candidate_family", "observed", "matched_skills"])
    return X, pd.Series(labels, name="label"), pd.Series(qids, name="qid"), meta_df


def build_training_features(train_queries, catalogue, train_emb, cat_emb, idf, granularity, cfg,
                            candidate_subsets=None):
    """
    Out-of-fold features for training queries: popularity and program priors for
    each query come from the other inner folds, because a leave-one-out count
    would encode the query's own label.
    """
    from sklearn.model_selection import KFold

    parts = []
    inner = KFold(n_splits=min(cfg.oof_folds, len(train_queries)), shuffle=True, random_state=cfg.random_state)
    for stat_idx, feat_idx in inner.split(train_queries):
        subsets = None if candidate_subsets is None else [candidate_subsets[i] for i in feat_idx]
        parts.append(build_features(
            train_queries.iloc[feat_idx].reset_index(drop=True), catalogue, train_emb[feat_idx], cat_emb,
            train_queries.iloc[stat_idx], idf, granularity, cfg, subsets,
        ))
    return tuple(pd.concat([p[i] for p in parts], ignore_index=True) for i in range(4))


def sample_training_candidates(queries, catalogue, query_emb, cat_emb, granularity, cfg) -> List[List[int]]:
    """
    Training candidate sets: SBERT-retrieved candidates, the observed outcome
    (training only) and bounded random negatives. The loop is bounded, so a
    small vocabulary cannot hang it.
    """
    candidates = catalogue["Candidate"].tolist()
    index = {c: i for i, c in enumerate(candidates)}
    label_column = "ObservedFamily" if granularity == "family" else "ObservedTitle"
    n_candidates = len(candidates)
    wanted = min(n_candidates, cfg.rerank_cutoff_title + cfg.train_negatives)
    rng = random.Random(cfg.random_state)
    cosine = query_emb @ cat_emb.T
    retrieved = np.argsort(-cosine, axis=1)[:, : min(cfg.rerank_cutoff_title, n_candidates)]

    subsets = []
    for qi, observed in enumerate(queries[label_column]):
        chosen = list(dict.fromkeys(int(c) for c in retrieved[qi]))
        if observed in index and index[observed] not in chosen:
            chosen.append(index[observed])          # ground truth: training only
        pool = [i for i in range(n_candidates) if i not in set(chosen)]
        rng.shuffle(pool)
        chosen.extend(pool[: max(0, wanted - len(chosen))])
        subsets.append(sorted(set(chosen)))
    return subsets


# ===========================================================================
# Leakage demonstration (reproduces the original protocol defect by defect)
# ===========================================================================

@dataclass
class LeakFlags:
    """Each flag switches on one defect found in the original notebook."""
    name: str
    title_in_text: bool = False       # observed title copied into DesiredPosition / PositionTopic
    desired_match: bool = False       # desired_position_match feature derived from the observed title
    title_skills: bool = False        # missing query skills inferred from the observed title
    global_stats: bool = False        # catalogue, popularity and priors fitted before the split
    gt_insertion: bool = False        # observed candidate inserted into the test candidate set


LEAK_LADDER = [
    LeakFlags("corrected protocol"),
    LeakFlags("+ title in query text", title_in_text=True),
    LeakFlags("+ desired_position_match feature", title_in_text=True, desired_match=True),
    LeakFlags("+ skills inferred from the title", title_in_text=True, desired_match=True, title_skills=True),
    LeakFlags("+ statistics fitted before the split", title_in_text=True, desired_match=True, title_skills=True,
              global_stats=True),
    LeakFlags("naive protocol (+ ground truth inserted at test)", title_in_text=True, desired_match=True,
              title_skills=True, global_stats=True, gt_insertion=True),
]


def title_skill_map_from_students(students: pd.DataFrame, max_skills: int = 30) -> Dict[str, List[str]]:
    """Title -> skills, grouped by what current students say they want (the original notebook's map)."""
    counts: Dict[str, Counter] = {}
    for _, row in students.iterrows():
        if not row["SkillList"]:
            continue
        for field in ("Desired", "InternshipRole"):
            for title in parse_title_candidates(row[field]):
                counts.setdefault(title, Counter()).update(row["SkillList"])
    return {
        title: [s for s, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))][:max_skills]
        for title, c in counts.items()
    }


def leaky_profile_text(queries: pd.DataFrame) -> List[str]:
    """Query text with the observed title copied in, as `alumni_as_training_queries` did."""
    return [
        labelled_text({
            "Study program": row.ProgramText, "Skills": row.Skills,
            "Desired role": row.ObservedTitle, "Position topic": row.ObservedTitle,
            "Plan after graduation": row.Plan, "Enrichment": compact_join([row.ProgrammeNote, row.Bootcamp]),
        })
        for row in queries.itertuples(index=False)
    ]


def apply_title_derived_skills(queries: pd.DataFrame, title_skill_map: Dict[str, List[str]]) -> pd.DataFrame:
    """Fill empty skills from the observed title: a target-derived query feature."""
    out = queries.copy()
    filled = []
    for row in out.itertuples(index=False):
        if row.SkillList:
            filled.append(row.SkillList)
        else:
            filled.append(title_skill_map.get(row.ObservedTitle, []))
    out["SkillList"] = filled
    return out


def retrieval_subsets(query_emb: np.ndarray, cat_emb: np.ndarray, cutoff: int,
                      observed: Optional[Sequence[str]] = None,
                      candidates: Optional[Sequence[str]] = None,
                      insert_ground_truth: bool = False) -> List[List[int]]:
    """Top-`cutoff` retrieved candidates per query, optionally with the observed candidate inserted."""
    cosine = query_emb @ cat_emb.T
    cutoff = min(cutoff, cosine.shape[1])
    ranked = np.argsort(-cosine, axis=1)[:, :cutoff]
    index = {c: i for i, c in enumerate(candidates or [])}
    subsets = []
    for qi in range(cosine.shape[0]):
        chosen = [int(c) for c in ranked[qi]]
        if insert_ground_truth and observed is not None:
            target = index.get(observed[qi])
            if target is not None and target not in chosen:
                chosen.append(target)
        subsets.append(chosen)
    return subsets


def desired_match_feature(meta: pd.DataFrame, granularity: str) -> np.ndarray:
    """The original `desired_position_match`, where the desired position is the observed outcome."""
    return np.array([
        float(relevance(row.candidate, row.observed, granularity) > 0)
        for row in meta.itertuples(index=False)
    ])


def run_leakage_demonstration(
    all_queries: pd.DataFrame, train_q: pd.DataFrame, test_q: pd.DataFrame, students: pd.DataFrame,
    family_skills: Dict[str, List[str]], cfg: Config, embeddings: Dict[str, np.ndarray], granularity: str,
) -> pd.DataFrame:
    """
    Same split, same model, same metrics; only the protocol changes.

    Every configuration ranks a retrieved candidate set of the same size, so the
    differences isolate the leakage sources rather than the candidate budget.
    """
    label_column = "ObservedFamily" if granularity == "family" else "ObservedTitle"
    cutoff = cfg.rerank_cutoff_family if granularity == "family" else cfg.rerank_cutoff_title
    title_skill_map = title_skill_map_from_students(students)
    rows = []

    for flags in LEAK_LADDER:
        queries = apply_title_derived_skills(all_queries, title_skill_map) if flags.title_skills else all_queries
        train = queries[queries["QueryID"].isin(set(train_q["QueryID"]))].reset_index(drop=True)
        test = queries[queries["QueryID"].isin(set(test_q["QueryID"]))].reset_index(drop=True)

        emb_key = "leaky" if flags.title_in_text else "queries"
        train_emb = embeddings[emb_key][train["_row"].to_numpy()]
        test_emb = embeddings[emb_key][test["_row"].to_numpy()]

        source = queries if flags.global_stats else train
        catalogue = build_catalogue(source, family_skills, granularity)
        cat_emb = encode_texts(catalogue["PrototypeText"].tolist(), cfg.encoder)
        idf = skill_idf(source["SkillList"].tolist() + list(family_skills.values()))
        candidates = catalogue["Candidate"].tolist()

        # Training always inserts the observed candidate; that is legitimate.
        train_subsets = retrieval_subsets(train_emb, cat_emb, cutoff, train[label_column].tolist(),
                                          candidates, insert_ground_truth=True)
        test_subsets = retrieval_subsets(test_emb, cat_emb, cutoff, test[label_column].tolist(),
                                         candidates, insert_ground_truth=flags.gt_insertion)

        if flags.global_stats:
            X_tr, y_tr, qid_tr, meta_tr = build_features(train, catalogue, train_emb, cat_emb, queries, idf,
                                                         granularity, cfg, train_subsets)
        else:
            X_tr, y_tr, qid_tr, meta_tr = build_training_features(train, catalogue, train_emb, cat_emb, idf,
                                                                  granularity, cfg, train_subsets)
        X_te, y_te, qid_te, meta_te = build_features(test, catalogue, test_emb, cat_emb,
                                                     queries if flags.global_stats else train, idf,
                                                     granularity, cfg, test_subsets)

        columns = list(HYBRID_FEATURES)
        if flags.desired_match:
            X_tr = X_tr.assign(desired_position_match=desired_match_feature(meta_tr, granularity))
            X_te = X_te.assign(desired_position_match=desired_match_feature(meta_te, granularity))
            columns.append("desired_position_match")

        model = fit_ranker(X_tr, y_tr, qid_tr, columns, cfg)
        scores = model.predict(X_te[columns])
        for policy in ("exact", "graded"):
            metrics = evaluate(y_te, tiebreak(scores, X_te["cosine_sim"].to_numpy()), qid_te, policy)
            rows.append({
                "granularity": granularity, "protocol": flags.name, "policy": policy,
                **{m: metrics[m].mean() for m in METRIC_NAMES},
                "queries": len(metrics), "candidate_vocabulary": len(catalogue),
                "candidates_per_query": float(np.mean([len(s) for s in test_subsets])),
                **{f"leak_{k}": v for k, v in asdict(flags).items() if k != "name"},
            })
        LOGGER.info("leakage ladder [%s/%s] done", granularity, flags.name)

    table = pd.DataFrame(rows)
    baseline = table[table["protocol"].eq("corrected protocol")].set_index("policy")
    table["ndcg@5_inflation_vs_corrected"] = [
        row["ndcg@5"] - baseline.loc[row["policy"], "ndcg@5"] for _, row in table.iterrows()
    ]
    return table


# ===========================================================================
# Taxonomy annotation sample and agreement (experiment 4)
# ===========================================================================

FREQUENCY_STRATA = [("1", 1, 1), ("2-3", 2, 3), ("4-9", 4, 9), ("10+", 10, 10 ** 6)]


def make_annotation_sample(queries: pd.DataFrame, sample_size: int, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified title sample for two independent annotators.

    Stratified by occurrence count so rare titles - where the rules are least
    certain - are represented, not drowned out by the frequent ones.
    """
    counts = queries["ObservedTitle"].value_counts()
    frame = pd.DataFrame({"normalized_title": counts.index, "frequency": counts.to_numpy()})
    frame["stratum"] = frame["frequency"].map(
        lambda n: next(label for label, lo, hi in FREQUENCY_STRATA if lo <= n <= hi)
    )
    rng = np.random.default_rng(seed)
    parts = []
    for label, group in frame.groupby("stratum"):
        share = len(group) / len(frame)
        take = min(len(group), max(10, int(round(sample_size * share))))
        parts.append(group.sample(n=take, random_state=int(rng.integers(0, 2 ** 31))))
    sample = pd.concat(parts).sort_values(["stratum", "frequency"], ascending=[True, False]).reset_index(drop=True)

    mapped = [title_family_reason(t) for t in sample["normalized_title"]]
    sample["model_family"] = [m[0] for m in mapped]
    sample["matched_pattern"] = [m[2] for m in mapped]
    sample["seniority"] = sample["normalized_title"].map(title_seniority)
    # Blank columns for the human labels; the model's answer is kept in a
    # separate column so annotators can be asked to label independently.
    sample["annotator_a_family"] = ""
    sample["annotator_b_family"] = ""
    sample["annotator_a_confidence_1_5"] = ""
    sample["annotator_b_confidence_1_5"] = ""
    sample["notes"] = ""

    codebook = pd.DataFrame([
        {"family": family, "description": description,
         "example_titles": "; ".join(queries.loc[queries["ObservedFamily"].eq(family), "ObservedTitle"]
                                     .value_counts().index[:5])}
        for family, description in sorted(FAMILY_DESCRIPTIONS.items())
    ] + [{"family": UNSPECIFIED_FAMILY, "description": "the title names no identifiable role", "example_titles": "staff; karyawan; intern"}])
    return sample, codebook


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa for two raters over the same items."""
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum((count_a[l] / n) * (count_b[l] / n) for l in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def taxonomy_agreement(path: Path) -> pd.DataFrame:
    """Agreement report for a filled annotation sheet (annotator vs annotator, and vs the rules)."""
    sheet = pd.read_csv(path, dtype=str).fillna("")
    rows = []

    def add(name: str, left: pd.Series, right: pd.Series, subset: str) -> None:
        mask = left.ne("") & right.ne("")
        if not mask.any():
            return
        l, r = left[mask].str.strip().str.lower(), right[mask].str.strip().str.lower()
        rows.append({"comparison": name, "subset": subset, "items": int(mask.sum()),
                     "raw_agreement": float((l == r).mean()), "cohen_kappa": cohen_kappa(l, r)})

    for subset, frame in [("all", sheet)] + [(f"stratum {s}", g) for s, g in sheet.groupby("stratum")]:
        add("annotator A vs annotator B", frame["annotator_a_family"], frame["annotator_b_family"], subset)
        add("rules vs annotator A", frame["model_family"], frame["annotator_a_family"], subset)
        add("rules vs annotator B", frame["model_family"], frame["annotator_b_family"], subset)
    if not rows:
        return pd.DataFrame([{"comparison": "none", "subset": "all", "items": 0,
                              "raw_agreement": float("nan"), "cohen_kappa": float("nan"),
                              "note": "annotation sheet is still empty"}])
    return pd.DataFrame(rows)


# ===========================================================================
# Metrics
# ===========================================================================

METRIC_NAMES = ["ndcg@5", "ndcg@10", "map@5", "map@10", "mrr", "recall@5", "recall@10", "hit@1", "hit@5"]


def _dcg(gains: np.ndarray, k: int) -> float:
    gains = gains[:k]
    if gains.size == 0:
        return 0.0
    return float(np.sum(gains / np.log2(np.arange(2, gains.size + 2))))


def query_metrics(labels: np.ndarray, scores: np.ndarray, policy: str) -> Dict[str, float]:
    """
    Metrics for one query under a documented relevance policy.

    policy "exact":  only the verified employment outcome is relevant.
    policy "graded": exact outcome = 3, documented related family = 2.

    A query whose outcome is outside the candidate vocabulary has all-zero
    labels and therefore scores zero on every metric (end-to-end zero credit).
    """
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    relevances = (labels == 3).astype(float) if policy == "exact" else labels
    if relevances.sum() == 0:
        return {m: 0.0 for m in METRIC_NAMES}
    order = np.argsort(-scores, kind="stable")
    ranked = relevances[order]
    gains = np.power(2.0, ranked) - 1.0
    ideal = np.power(2.0, np.sort(relevances)[::-1]) - 1.0
    binary = (ranked > 0).astype(int)
    total_relevant = int((relevances > 0).sum())

    out = {}
    for k in (5, 10):
        ideal_dcg = _dcg(ideal, k)
        out[f"ndcg@{k}"] = _dcg(gains, k) / ideal_dcg if ideal_dcg > 0 else 0.0
        hits, precision_sum = 0, 0.0
        for rank, is_relevant in enumerate(binary[:k], start=1):
            if is_relevant:
                hits += 1
                precision_sum += hits / rank
        out[f"map@{k}"] = precision_sum / min(total_relevant, k)
        out[f"recall@{k}"] = float(binary[:k].sum()) / total_relevant
    first = np.flatnonzero(binary)
    out["mrr"] = 1.0 / (first[0] + 1) if first.size else 0.0
    exact_ranked = (labels[order] == 3).astype(int)
    exact_positions = np.flatnonzero(exact_ranked)
    out["hit@1"] = float(exact_positions.size > 0 and exact_positions[0] == 0)
    out["hit@5"] = float(exact_positions.size > 0 and exact_positions[0] < 5)
    return out


def evaluate(labels: pd.Series, scores: np.ndarray, qids: pd.Series, policy: str,
             missing_qids: Sequence[str] = ()) -> pd.DataFrame:
    """Per-query metrics, plus zero-credit rows for queries with no valid candidate."""
    frame = pd.DataFrame({"qid": qids.to_numpy(), "label": np.asarray(labels), "score": np.asarray(scores)})
    rows = []
    for qid, group in frame.groupby("qid", sort=False):
        rows.append({"qid": qid, **query_metrics(group["label"].to_numpy(), group["score"].to_numpy(), policy)})
    for qid in missing_qids:
        rows.append({"qid": qid, **{m: 0.0 for m in METRIC_NAMES}})
    return pd.DataFrame(rows)


def tiebreak(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Rank-preserving scores where exact ties in `primary` are broken by `secondary`."""
    order = np.lexsort((secondary, primary))
    out = np.empty(len(primary), dtype=float)
    out[order] = np.arange(len(primary), dtype=float)
    return out


def bootstrap_ci(values: Sequence[float], samples: int, seed: int, confidence: float = 0.95):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(samples, values.size))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [(1 - confidence) / 2, 0.5 + confidence / 2])
    return float(values.mean()), float(low), float(high)


def paired_test(reference: pd.Series, other: pd.Series):
    from scipy.stats import wilcoxon

    diff = (reference - other).dropna()
    nonzero = diff[diff != 0]
    if nonzero.empty:
        return float(diff.mean()), 1.0
    return float(diff.mean()), float(wilcoxon(nonzero).pvalue)


def holm_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    n, adjusted, running = len(items), {}, 0.0
    for i, (key, p) in enumerate(items):
        running = max(running, (n - i) * p)
        adjusted[key] = min(1.0, running)
    return adjusted


# ===========================================================================
# Models
# ===========================================================================

def fit_ranker(X, y, qid, columns, cfg, params=None, weights=None):
    import xgboost as xgb

    merged = dict(cfg.xgb_params)
    merged.update(params or {})
    merged["random_state"] = cfg.random_state
    order = np.lexsort((np.arange(len(qid)), qid.astype(str).to_numpy()))
    X_sorted = X[columns].iloc[order].reset_index(drop=True)
    y_sorted = y.iloc[order].reset_index(drop=True)
    q_sorted = qid.iloc[order].reset_index(drop=True)
    groups = q_sorted.groupby(q_sorted, sort=False).size().tolist()
    group_weights = None
    if weights is not None:  # XGBRanker takes one weight per query group
        group_weights = pd.Series(np.asarray(weights)[order]).groupby(q_sorted, sort=False).first().to_numpy()
    model = xgb.XGBRanker(**merged)
    model.fit(X_sorted, y_sorted, group=groups, sample_weight=group_weights, verbose=False)
    return model


def fit_classifier(X, y, columns, cfg):
    import xgboost as xgb

    params = {k: v for k, v in cfg.xgb_params.items() if k != "objective"}
    params.update({"objective": "binary:logistic", "eval_metric": "logloss", "random_state": cfg.random_state})
    model = xgb.XGBClassifier(**params)
    model.fit(X[columns], (np.asarray(y) > 0).astype(int))
    return model


TUNING_SPACE = {
    "max_depth": [3, 4, 5, 6, 8], "learning_rate": [0.03, 0.05, 0.1, 0.2],
    "n_estimators": [150, 250, 400, 600], "min_child_weight": [1, 3, 5, 10],
    "gamma": [0.0, 0.1, 0.5, 1.0], "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0], "reg_alpha": [0.0, 0.1, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
}


def tune_on_validation(X_tr, y_tr, qid_tr, X_val, y_val, qid_val, columns, cfg):
    """Random search scored on the validation split only."""
    rng = random.Random(cfg.random_state)
    trials = [{}] + [
        {k: rng.choice(v) for k, v in TUNING_SPACE.items()} for _ in range(max(0, cfg.tuning_trials - 1))
    ]
    records = []
    for trial, params in enumerate(trials):
        model = fit_ranker(X_tr, y_tr, qid_tr, columns, cfg, params)
        scores = model.predict(X_val[columns])
        metrics = evaluate(y_val, tiebreak(scores, X_val["cosine_sim"].to_numpy()), qid_val, "exact")
        records.append({"trial": trial, "validation_ndcg@5": metrics["ndcg@5"].mean(),
                        **dict(cfg.xgb_params, **params)})
    table = pd.DataFrame(records).sort_values("validation_ndcg@5", ascending=False).reset_index(drop=True)
    best = {k: table.iloc[0][k] for k in TUNING_SPACE}
    for key in ("max_depth", "n_estimators", "min_child_weight"):
        best[key] = int(best[key])
    return best, table


# ===========================================================================
# Experiment
# ===========================================================================

def model_scores(X_tr, y_tr, qid_tr, X_te, cfg, params, tail_weights=None) -> Dict[str, np.ndarray]:
    """All comparable methods, trained on the same features and splits."""
    cosine_te = X_te["cosine_sim"].to_numpy()
    keyword_te = X_te["skill_jaccard"].to_numpy() + 1e-4 * X_te["skill_overlap"].to_numpy()
    scores: Dict[str, np.ndarray] = {
        "Popularity (training frequency)": X_te["popularity_log_share"].to_numpy(),
        "Skill overlap": keyword_te,
        "SBERT cosine (frozen)": cosine_te,
    }
    specs = {
        "Structured-only XGBRanker": STRUCTURED_ONLY,
        "Semantic-only XGBRanker": SEMANTIC_ONLY,
        "Hybrid XGBRanker": HYBRID_FEATURES,
    }
    for group, columns in FEATURE_GROUPS.items():
        specs[f"Hybrid ablation: no {group}"] = [c for c in HYBRID_FEATURES if c not in columns]
    models = {}
    for name, columns in specs.items():
        models[name] = fit_ranker(X_tr, y_tr, qid_tr, columns, cfg, params)
        scores[name] = models[name].predict(X_te[columns])
    if tail_weights is not None:
        tail = fit_ranker(X_tr, y_tr, qid_tr, HYBRID_FEATURES, cfg, params, weights=tail_weights)
        scores["Hybrid XGBRanker + tail weighting"] = tail.predict(X_te[HYBRID_FEATURES])
    classifier = fit_classifier(X_tr, y_tr, HYBRID_FEATURES, cfg)
    scores["XGBoost classifier as scorer"] = classifier.predict_proba(X_te[HYBRID_FEATURES])[:, 1]
    return scores, models


def add_random_baseline(scores: Dict[str, np.ndarray], y_te, qid_te, policy, missing, cfg) -> pd.DataFrame:
    """Random ranking averaged over seeds, as the lower bound."""
    runs = []
    for seed in range(cfg.random_baseline_seeds):
        rng = np.random.default_rng(cfg.random_state + seed)
        runs.append(evaluate(y_te, rng.random(len(qid_te)), qid_te, policy, missing).set_index("qid"))
    averaged = sum(runs) / len(runs)
    return averaged.reset_index()


def run_single_split(
    name: str, train_q: pd.DataFrame, test_q: pd.DataFrame, students: pd.DataFrame,
    family_skills: Dict[str, List[str]], granularity: str, cfg: Config, params: Dict[str, object],
    embeddings: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """One train/test evaluation: full-vocabulary ranking plus two-stage retrieval and reranking."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    label_column = "ObservedFamily" if granularity == "family" else "ObservedTitle"
    catalogue = build_catalogue(train_q, family_skills, granularity)
    cat_emb = encode_texts(catalogue["PrototypeText"].tolist(), cfg.encoder)
    idf = skill_idf(train_q["SkillList"].tolist() + list(family_skills.values()))
    train_emb = embeddings["queries"][train_q["_row"].to_numpy()]
    test_emb = embeddings["queries"][test_q["_row"].to_numpy()]

    covered = test_q[label_column].isin(set(catalogue["Candidate"]))
    missing_qids = test_q.loc[~covered, "QueryID"].astype(str).tolist()
    test_eval = test_q[covered].reset_index(drop=True)
    test_eval_emb = test_emb[covered.to_numpy()]

    # Training rows: sampled candidates for the large title vocabulary, full catalogue for families.
    subsets = None
    if granularity != "family" and len(catalogue) > cfg.rerank_cutoff_title:
        subsets = sample_training_candidates(train_q, catalogue, train_emb, cat_emb, granularity, cfg)
    X_tr, y_tr, qid_tr, meta_tr = build_training_features(
        train_q, catalogue, train_emb, cat_emb, idf, granularity, cfg, subsets
    )
    X_te, y_te, qid_te, meta_te = build_features(
        test_eval, catalogue, test_eval_emb, cat_emb, train_q, idf, granularity, cfg
    )

    share = dict(zip(catalogue["Candidate"], catalogue["TrainFreq"] / catalogue["TrainFreq"].sum()))
    tail_weights = meta_tr["observed"].map(lambda c: share.get(c, 1.0) ** (-cfg.tail_weight_power)).to_numpy()
    tail_weights = tail_weights / tail_weights.mean()

    scores, models = model_scores(X_tr, y_tr, qid_tr, X_te, cfg, params, tail_weights)

    # TF-IDF baseline: vocabulary fitted on training text only.
    tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
    tfidf.fit(train_q["ProfileText"].tolist() + catalogue["PrototypeText"].tolist())
    scores["TF-IDF cosine"] = cosine_similarity(
        tfidf.transform(test_eval["ProfileText"]), tfidf.transform(catalogue["PrototypeText"])
    ).reshape(-1)

    cosine_te = X_te["cosine_sim"].to_numpy()
    results, per_query = [], []
    for policy in ("exact", "graded"):
        for model, raw in scores.items():
            pq = evaluate(y_te, tiebreak(raw, cosine_te), qid_te, policy, missing_qids)
            pq["model"], pq["policy"], pq["split"], pq["granularity"], pq["stage"] = \
                model, policy, name, granularity, "full-vocabulary ranking"
            per_query.append(pq)
        random_pq = add_random_baseline(scores, y_te, qid_te, policy, missing_qids, cfg)
        random_pq["model"], random_pq["policy"], random_pq["split"], random_pq["granularity"], random_pq["stage"] = \
            f"Random ranking ({cfg.random_baseline_seeds} seeds)", policy, name, granularity, "full-vocabulary ranking"
        per_query.append(random_pq)

    # ---- Two-stage: SBERT retrieval, then hybrid reranking of retrieved candidates ----
    cutoffs = cfg.retrieval_cutoffs_family if granularity == "family" else cfg.retrieval_cutoffs_title
    cutoffs = [c for c in cutoffs if c <= len(catalogue)]
    retrieval_rows = []
    frame = pd.DataFrame({"qid": qid_te.to_numpy(), "label": y_te.to_numpy(), "cosine": cosine_te})
    for cutoff in cutoffs:
        hits = [
            float((g["label"].to_numpy()[np.argsort(-g["cosine"].to_numpy())[:cutoff]] == 3).any())
            for _, g in frame.groupby("qid", sort=False)
        ]
        retrieval_rows.append({
            "split": name, "granularity": granularity, "cutoff_n": cutoff,
            "retrieval_recall_covered": float(np.mean(hits)),
            "retrieval_recall_end_to_end": float(np.sum(hits) / (len(hits) + len(missing_qids))),
        })

    rerank_cutoff = cfg.rerank_cutoff_family if granularity == "family" else cfg.rerank_cutoff_title
    rerank_cutoff = min(rerank_cutoff, len(catalogue))
    retrieved_mask = np.zeros(len(X_te), dtype=bool)
    offset = 0
    for _, group in frame.groupby("qid", sort=False):
        size = len(group)
        keep = np.argsort(-group["cosine"].to_numpy())[:rerank_cutoff]
        retrieved_mask[offset + keep] = True
        offset += size
    X_re, y_re, qid_re = X_te[retrieved_mask].reset_index(drop=True), y_te[retrieved_mask].reset_index(drop=True), \
        qid_te[retrieved_mask].reset_index(drop=True)
    cosine_re = X_re["cosine_sim"].to_numpy()
    for model in ("Hybrid XGBRanker", "SBERT cosine (frozen)", "Popularity (training frequency)"):
        raw = scores[model][retrieved_mask]
        for policy in ("exact", "graded"):
            pq = evaluate(y_re, tiebreak(raw, cosine_re), qid_re, policy, missing_qids)
            pq["model"], pq["policy"], pq["split"], pq["granularity"], pq["stage"] = \
                model, policy, name, granularity, f"rerank top-{rerank_cutoff} retrieved"
            per_query.append(pq)

    per_query_df = pd.concat(per_query, ignore_index=True)
    info = test_q.set_index(test_q["QueryID"].astype(str))
    per_query_df["observed_family"] = per_query_df["qid"].map(info["ObservedFamily"])
    per_query_df["program"] = per_query_df["qid"].map(info["ProgramKey"])
    per_query_df["has_survey"] = per_query_df["qid"].map(info["HasSurvey"])
    per_query_df["cohort"] = per_query_df["qid"].map(info["Cohort"])

    coverage = {
        "split": name, "granularity": granularity, "train_queries": len(train_q),
        "test_queries": len(test_q), "candidate_vocabulary": len(catalogue),
        "test_outcomes_in_vocabulary": int(covered.sum()),
        "test_outcomes_missing_from_vocabulary": int((~covered).sum()),
        "vocabulary_coverage": float(covered.mean()),
        "train_pairs": int(len(X_tr)), "test_pairs": int(len(X_te)),
    }
    importance = pd.DataFrame({
        "feature": HYBRID_FEATURES,
        "gain_importance": models["Hybrid XGBRanker"].feature_importances_,
        "split": name, "granularity": granularity,
    })
    return {
        "per_query": per_query_df, "coverage": coverage, "retrieval": pd.DataFrame(retrieval_rows),
        "importance": importance, "catalogue": catalogue, "meta_test": meta_te,
        "scores": scores, "y_test": y_te, "qid_test": qid_te, "missing_qids": missing_qids,
    }


def summarise(per_query: pd.DataFrame, cfg: Config, by: Sequence[str] = ("split", "granularity", "stage", "policy", "model")) -> pd.DataFrame:
    rows = []
    for keys, group in per_query.groupby(list(by), sort=False):
        row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        row["queries"] = len(group)
        for metric in METRIC_NAMES:
            mean, low, high = bootstrap_ci(group[metric].to_numpy(), cfg.bootstrap_samples, cfg.random_state)
            row[metric] = mean
            if metric == "ndcg@5":
                row["ndcg@5_ci_low"], row["ndcg@5_ci_high"] = low, high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["split", "granularity", "stage", "policy", "ndcg@5"],
                                          ascending=[True, True, True, True, False]).reset_index(drop=True)


# ===========================================================================
# Dataset description
# ===========================================================================

def dataset_tables(alumni, conflicts, survey, students, queries, family_skills, cfg) -> Dict[str, pd.DataFrame]:
    tables: Dict[str, pd.DataFrame] = {}

    tables["dataset_records_by_source"] = pd.DataFrame([
        {"source": "data.xlsx (current students)", "cohort": "current", "records": len(students)},
        {"source": "CV.xlsx (pre-graduation survey, no job yet)", "cohort": "mixed", "records": len(survey)},
    ] + [
        {"source": f"SoCS {cohort}", "cohort": cohort, "records": int(n)}
        for cohort, n in alumni["Cohort"].value_counts().sort_index().items()
    ])

    titled = alumni[alumni["RawTitle"].ne("")]
    tables["dataset_flow"] = pd.DataFrame([
        {"stage": "alumni records loaded", "records": len(alumni)},
        {"stage": "with a usable job title", "records": len(titled)},
        {"stage": "excluded: title names no identifiable role", "records": int((titled["ObservedFamily"] == UNSPECIFIED_FAMILY).sum())},
        {"stage": "usable labelled profiles (evaluable queries)", "records": len(queries)},
        {"stage": "of which with pre-outcome survey evidence", "records": int(queries["HasSurvey"].sum())},
        {"stage": "current students for inference", "records": len(students)},
    ])

    missing_rows = []
    for field_name, series in [
        ("study program", queries["ProgramText"]), ("GPA (> 0)", queries["GPA"]),
        ("observed job title", queries["ObservedTitle"]), ("survey skills", queries["Skills"]),
        ("survey desired position", queries["Desired"]), ("bootcamp / enrichment", queries["Bootcamp"]),
        ("post-graduation plan", queries["Plan"]),
    ]:
        available = int((series > 0).sum()) if field_name.startswith("GPA") else int(series.map(normalize_text).astype(bool).sum())
        missing_rows.append({"field": field_name, "available": available, "missing": len(queries) - available,
                             "share_available": available / len(queries)})
    tables["dataset_missingness"] = pd.DataFrame(missing_rows)

    alumni_ids, student_ids, survey_ids = set(alumni["AlumniID"]), set(students["StudentID"]), set(survey["AlumniID"])
    secondary_ids = set(alumni["SecondaryID"]) - {""}
    tables["dataset_join_coverage"] = pd.DataFrame([
        {"join": "alumni NIM <-> survey Student ID", "left": len(alumni_ids), "right": len(survey_ids),
         "matched": len(alumni_ids & survey_ids), "verified": True,
         "note": "primary join used for pre-outcome features"},
        {"join": "alumni Binusian ID <-> survey Student ID", "left": len(secondary_ids), "right": len(survey_ids),
         "matched": len(secondary_ids & survey_ids), "verified": False,
         "note": "different identifier space; not used"},
        {"join": "alumni NIM <-> current students", "left": len(alumni_ids), "right": len(student_ids),
         "matched": len(alumni_ids & student_ids), "verified": True,
         "note": "no overlap, so students are a disjoint source of title-skill associations"},
    ])

    counts = titled["TitleNorm"].value_counts()
    tables["title_frequency_distribution"] = pd.DataFrame([
        {"occurrences": label, "distinct_titles": int(((counts >= lo) & (counts <= hi)).sum()),
         "alumni_covered": int(counts[(counts >= lo) & (counts <= hi)].sum())}
        for label, lo, hi in [("1", 1, 1), ("2-3", 2, 3), ("4-9", 4, 9), ("10-49", 10, 49), ("50+", 50, 10 ** 6)]
    ])
    tables["title_counts_summary"] = pd.DataFrame([{
        "raw_titles": int(titled["RawTitle"].map(normalize_text).nunique()),
        "normalized_titles": int(counts.size),
        "normalized_titles_occurring_once": int((counts == 1).sum()),
        "role_families": int(queries["ObservedFamily"].nunique()),
        "median_family_size": float(queries["ObservedFamily"].value_counts().median()),
        "smallest_family_size": int(queries["ObservedFamily"].value_counts().min()),
    }])

    mapping_rows = []
    for title, count in counts.items():
        family, rule_no, matched = title_family_reason(title)
        mapping_rows.append({"normalized_title": title, "frequency": int(count), "family": family,
                             "rule_index": rule_no, "matched_pattern": matched,
                             "seniority": title_seniority(title), "expert_verdict": "", "comment": ""})
    mapping = pd.DataFrame(mapping_rows)
    tables["title_normalization_examples"] = mapping.sort_values(["family", "frequency"], ascending=[True, False])
    tables["title_mapping_to_review"] = mapping[
        mapping["matched_pattern"].str.len().le(3) | mapping["family"].eq(UNSPECIFIED_FAMILY)
    ].reset_index(drop=True)

    tables["family_summary"] = pd.DataFrame([
        {"family": family, "alumni": int(n),
         "skills_from_students": ", ".join(family_skills.get(family, [])[:12]),
         "bucket": "head" if n >= cfg.head_min_freq else ("mid" if n >= cfg.mid_min_freq else "tail")}
        for family, n in queries["ObservedFamily"].value_counts().items()
    ])

    # The survey instrument only reaches the newest cohort, which constrains
    # what a chronological split can learn. Reported, not hidden.
    cohort_rows = []
    for cohort, group in queries.groupby("Cohort"):
        cohort_rows.append({
            "cohort": cohort, "queries": len(group),
            "with_survey_evidence": int(group["HasSurvey"].sum()),
            "share_with_survey": float(group["HasSurvey"].mean()),
            "with_skills": int(group["SkillList"].map(bool).sum()),
            "with_stated_interest": int(group["InterestFamilies"].map(bool).sum()),
        })
    tables["survey_coverage_by_cohort"] = pd.DataFrame(cohort_rows)

    tables["label_policy"] = pd.DataFrame([
        {"policy": "exact", "definition": "verified employment outcome only (relevance 1)",
         "use": "primary reported metrics"},
        {"policy": "graded", "definition": "exact outcome = 3, documented related family = 2",
         "use": "secondary; relies on a manually defined relatedness policy"},
        {"policy": "non-observed candidates", "definition": "candidates other than the observed outcome",
         "use": "sampled non-observed candidates, not verified negatives; relevance judgements are incomplete"},
    ])
    tables["duplicate_conflicts"] = conflicts if len(conflicts) else pd.DataFrame(
        [{"note": "no duplicate alumni identifiers found"}]
    )
    return tables


# ===========================================================================
# Reporting
# ===========================================================================

def markdown_table(df: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    """Minimal GitHub-style table, so the report needs no extra dependency."""
    df = MASKER.mask_frame(df)
    def cell(value: object) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else float_format.format(value)
        return str(value)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + rows)


def write_table(df: pd.DataFrame, name: str) -> None:
    """Single choke point for CSV exports, so masking cannot be forgotten."""
    TABLES.mkdir(parents=True, exist_ok=True)
    MASKER.mask_frame(df).to_csv(TABLES / f"{name}.csv", index=False)


def write_latex(df: pd.DataFrame, name: str, caption: str, label: str, float_format: str = "%.3f") -> None:
    LATEX.mkdir(parents=True, exist_ok=True)
    df = MASKER.mask_frame(df)
    body = df.to_latex(index=False, escape=True, float_format=float_format, column_format="l" + "r" * (len(df.columns) - 1))
    table = (
        "% IEEE two-column table. Requires \\usepackage{booktabs}.\n"
        "\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
        "\\resizebox{\\columnwidth}{!}{%\n" + body + "}\n\\end{table}\n"
    )
    (LATEX / f"{name}.tex").write_text(table, encoding="utf-8")


def make_figures(summary: pd.DataFrame, per_query: pd.DataFrame, retrieval: pd.DataFrame,
                 tables: Dict[str, pd.DataFrame], cfg: Config) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOGGER.warning("matplotlib not installed; skipping figures")
        return []

    FIGURES.mkdir(parents=True, exist_ok=True)
    written = []

    main = summary[(summary["stage"] == "full-vocabulary ranking") & (summary["policy"] == "exact") &
                   (summary["granularity"] == "family")]
    main = main[main["split"] == main["split"].iloc[0]].sort_values("ndcg@5")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(main["model"], main["ndcg@5"], color="#4C72B0",
            xerr=[main["ndcg@5"] - main["ndcg@5_ci_low"], main["ndcg@5_ci_high"] - main["ndcg@5"]],
            error_kw={"ecolor": "#333333", "capsize": 3})
    ax.set_xlabel("NDCG@5 (exact outcome, 95% bootstrap CI)")
    ax.set_title("Role-family ranking, full vocabulary")
    fig.tight_layout(); fig.savefig(FIGURES / "baselines_ndcg5.png", dpi=200); plt.close(fig)
    written.append("baselines_ndcg5.png")

    dist = tables["title_frequency_distribution"]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(dist["occurrences"], dist["distinct_titles"], color="#937860")
    ax.set_xlabel("occurrences in the alumni data"); ax.set_ylabel("distinct normalized titles")
    ax.set_title("Job-title fragmentation")
    fig.tight_layout(); fig.savefig(FIGURES / "title_frequency.png", dpi=200); plt.close(fig)
    written.append("title_frequency.png")

    for granularity, group in retrieval.groupby("granularity"):
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        for split, sub in group.groupby("split"):
            ax.plot(sub["cutoff_n"], sub["retrieval_recall_end_to_end"], marker="o", label=split)
        ax.set_xlabel("candidate cutoff N"); ax.set_ylabel("exact outcome retrieved (end-to-end)")
        ax.set_title(f"Retrieval recall, {granularity} vocabulary"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(FIGURES / f"retrieval_recall_{granularity}.png", dpi=200); plt.close(fig)
        written.append(f"retrieval_recall_{granularity}.png")

    tail = per_query[(per_query["granularity"] == "family") & (per_query["policy"] == "exact") &
                     (per_query["stage"] == "full-vocabulary ranking")]
    if "bucket" in tail.columns and len(tail):
        pivot = tail.pivot_table(index="model", columns="bucket", values="hit@5", aggfunc="mean")
        pivot = pivot.reindex(columns=[c for c in ["head", "mid", "tail"] if c in pivot.columns]).sort_values("tail")
        fig, ax = plt.subplots(figsize=(7, 5))
        pivot.plot.barh(ax=ax, color=["#4C72B0", "#DD8452", "#55A868"])
        ax.set_xlabel("exact-outcome Hit@5"); ax.set_title("Head / mid / tail role families")
        fig.tight_layout(); fig.savefig(FIGURES / "long_tail_hit5.png", dpi=200); plt.close(fig)
        written.append("long_tail_hit5.png")
    return written


def write_templates() -> List[str]:
    """Instrumentation for studies that have no data yet. No invented results."""
    TEMPLATES.mkdir(parents=True, exist_ok=True)
    files = {
        "questionnaire_template.csv": pd.DataFrame(columns=[
            "respondent_id", "cohort", "study_program", "date", "recommended_families_shown",
            "perceived_relevance_1_5", "perceived_usefulness_1_5", "would_explore_recommended_role_1_5",
            "free_text_comment", "consent_recorded",
        ]),
        "annotation_agreement_template.csv": pd.DataFrame(columns=[
            "normalized_title", "frequency", "model_family", "annotator_id", "annotator_family",
            "annotator_confidence_1_5", "notes",
        ]),
        "fairness_audit_template.csv": pd.DataFrame(columns=[
            "group_attribute", "group_value", "queries", "ndcg@5", "hit@5",
            "institutional_approval_reference", "notes",
        ]),
        "employment_followup_template.csv": pd.DataFrame(columns=[
            "respondent_id", "recommendation_date", "recommended_families", "role_entered",
            "months_to_first_role", "attributes_decision_to_system_1_5", "notes",
        ]),
    }
    for name, frame in files.items():
        frame.to_csv(TEMPLATES / name, index=False)
    return list(files)


SUMMARY_TEMPLATE = """# Results summary

Generated by `run_experiment.py` on {timestamp}. All numbers come from the run
recorded in `artifacts/run_config.json`. Tables are in `artifacts/tables`,
IEEE-ready LaTeX in `artifacts/latex`, figures in `artifacts/figures`.

## 1. What the audit of the previous implementation found

The original notebook pipeline (`alumni_job_title_recommender.ipynb`,
`train_pipeline` / `alumni_as_training_queries` / `build_pair_features`) is not a
valid predictive evaluation. Each item below is corrected in this runner.

| Issue | Where | Effect | Correction |
|---|---|---|---|
| Observed job title copied into the query profile | `alumni_as_training_queries` set `DesiredPosition` and `PositionTopic` to `JobTitle` | The answer is an input; `ProfileText` also contains it | Queries carry pre-outcome evidence only |
| `desired_position_match` feature | `build_pair_features` | Direct target leakage | Feature removed; a desired-position feature is used only where a pre-graduation survey states it |
| Query skills inferred from the observed title | `alumni_as_training_queries` via `title_skill_map` | Target-derived query features | Query skills come from the survey; candidate skills from students, who are disjoint from alumni |
| Prototypes, frequencies and skill maps built before the split | `train_pipeline` | Test outcomes shape the candidate catalogue | Catalogue, popularity, priors, IDF and TF-IDF fitted on training folds only |
| Ground truth inserted into candidates | `build_pair_features` (`train_mode` unused at eval) | Inflated retrieval | Insertion is training-only; test retrieval is untouched |
| Inference title-skill map built from the students being scored | `infer_pipeline` | Circular enrichment | Inference uses the training catalogue |
| Unbounded random negative sampling | `while len(candidate_indices) < ...` | Hangs when the vocabulary is small | Bounded sampling from a shuffled pool |
| `RelativeScore` presented as a confidence | `infer_pipeline` | Min-max of ranking scores is not a probability | Only ranking scores are exported, labelled as such |

Leave-one-out target statistics were also tested and rejected: with a per-family
count, `freq - 1` identifies the query's own label, so trees learn it directly.
This runner uses out-of-fold statistics instead.

### 1a. Measured effect of each leakage source

Same split, same model, same metrics, same candidate budget; only the protocol
changes. Each row adds one defect to the row above, ending at the original
protocol.

{leakage_table}

{leakage_note}

Full table, both vocabularies and both relevance policies:
`tables/leakage_demonstration.csv`.

## 2. Claim support

| Manuscript claim | Status |
|---|---|
| A leakage-free alumni-outcome ranking experiment is possible on this data | Supported, at role-family granularity |
| Hybrid semantic + structured ranking beats unsupervised baselines | {claim_hybrid} |
| The hybrid ranker beats a structured-only ranker | {claim_structured} |
| SBERT semantics contribute to ranking quality | {claim_semantic} |
| Skill overlap improves ranking accuracy | {claim_skills} |
| Stated desired position improves ranking accuracy | {claim_desired} |
| Historical title frequency is not the dominant signal | {claim_popularity} |
| Raw job titles can be ranked directly | {claim_titles} |
| Questionnaire / user-study evidence | Not supported: no questionnaire data exists. Template in `artifacts/templates` |
| Fairness or demographic findings | Not supported: sensitive attributes deliberately unused. Template provided |
| Annotation agreement for the taxonomy | {claim_agreement} |
| Employment-impact or causal claims | Not supported: observational outcome data only |

## 3. Headline results

Primary metric: NDCG@5 under the exact-outcome policy, full-vocabulary ranking
of role families, {primary_split}.

{headline_table}

Random ranking reaches {random_ndcg:.3f} NDCG@5, so all learned models are above
the floor. Confidence intervals are query-level bootstrap ({bootstrap} resamples).

## 4. Retrieval versus ranking

{retrieval_table}

Retrieval recall is reported on queries whose outcome is in the training
vocabulary and end-to-end, where a missing outcome scores zero.

## 5. Ablations

{ablation_table}

## 6. Uncertainty and limitations

* Single institution, three graduation cohorts, {n_queries} usable labelled profiles.
* Pre-outcome profile evidence exists for only {n_survey} alumni ({survey_share:.1%}); the rest
  are ranked from study programme and GPA alone.
* The survey instrument is not spread evenly over time, which caps what the
  chronological split can show:

{survey_cohort_table}

  Under the cohort split the training cohorts carry almost no skills or stated
  interests, so the ranker cannot learn to use those features even though the
  test cohort has them. This is why removing them does not hurt, and in places
  helps, on that split. Treat the feature-group ablations from the
  identity-grouped cross-validation as the more informative ones, and read the
  cohort split as a temporal-transfer stress test.
* Non-observed candidates are not verified negatives. A graduate might have been
  a good fit for several roles, so absolute recall understates true relevance.
* The role-family taxonomy is a rule set written by one author. A stratified
  sample of {annotation_n} titles is ready for two independent annotators in
  `artifacts/annotation/taxonomy_sample.csv`, with label definitions in
  `taxonomy_codebook.csv`. Fill the `annotator_a_family` and
  `annotator_b_family` columns and run `python run_experiment.py kappa` to get
  raw agreement and Cohen's kappa overall and per frequency stratum. Until that
  is done, the taxonomy has no measured construct validity.
* Family-level results are not comparable with raw-title results: the task is
  easier with {n_families} families than with {n_titles} titles.
* The survey assumption (CV.xlsx precedes the employment outcome) is inferred
  from the graduation wave and the "no job yet" filter, not from timestamps.

## 7. Output map

| Manuscript section | Files |
|---|---|
| Dataset | `dataset_records_by_source`, `dataset_flow`, `dataset_missingness`, `dataset_join_coverage`, `duplicate_conflicts` |
| Preprocessing / taxonomy | `title_counts_summary`, `title_frequency_distribution`, `title_normalization_examples`, `family_summary`, `figures/title_frequency.png` |
| Experimental setup | `label_policy`, `split_counts`, `vocabulary_coverage`, `run_config.json` |
| Results | `model_comparison`, `figures/baselines_ndcg5.png`, `latex/model_comparison.tex` |
| Retrieval analysis | `retrieval_recall`, `figures/retrieval_recall_*.png` |
| Ablations | `ablations`, `feature_importance` |
| Leakage audit | `leakage_demonstration`, `latex/leakage_demonstration.tex` |
| Taxonomy validity | `annotation/taxonomy_sample.csv`, `annotation/taxonomy_codebook.csv`, `taxonomy_agreement` |
| Error analysis | `error_categories`, `per_family_hybrid`, `long_tail`, `figures/long_tail_hit5.png` |
| Limitations / future work | this file, `templates/*` |

## 8. Completed versus planned

Completed: data preparation and auditing, leakage-safe splits, nine comparable
methods, two relevance policies, full-vocabulary and two-stage evaluation,
bootstrap intervals, paired tests, five ablations, long-tail and error analysis,
reproducible caching and tests.

Planned (instrumentation only, no data): student questionnaire, expert review of
the taxonomy, fairness audit with institutional approval, longitudinal
employment follow-up, encoder fine-tuning comparison.
"""


def claim_verdict(summary: pd.DataFrame, per_query: pd.DataFrame, split: str) -> Dict[str, str]:
    main = summary[(summary["split"] == split) & (summary["granularity"] == "family") &
                   (summary["stage"] == "full-vocabulary ranking") & (summary["policy"] == "exact")]
    keys = ["claim_hybrid", "claim_structured", "claim_semantic", "claim_skills",
            "claim_desired", "claim_popularity", "claim_titles"]
    if main.empty:
        return {k: "Not evaluated" for k in keys}
    scores = main.set_index("model")["ndcg@5"]
    hybrid = scores.get("Hybrid XGBRanker", float("nan"))

    def delta(model: str) -> float:
        return hybrid - scores.get(model, float("nan"))

    def paired(model: str) -> Tuple[float, float]:
        subset = per_query[(per_query["split"] == split) & (per_query["granularity"] == "family") &
                           (per_query["stage"] == "full-vocabulary ranking") & (per_query["policy"] == "exact")]
        wide = subset.pivot_table(index="qid", columns="model", values="ndcg@5")
        if "Hybrid XGBRanker" not in wide or model not in wide:
            return float("nan"), 1.0
        return paired_test(wide["Hybrid XGBRanker"], wide[model])

    unsupervised = max(
        scores.get("SBERT cosine (frozen)", 0.0), scores.get("TF-IDF cosine", 0.0), scores.get("Skill overlap", 0.0)
    )
    diff_structured, p_structured = paired("Structured-only XGBRanker")
    diff_semantic, p_semantic = paired("Hybrid ablation: no semantic")
    diff_skills, p_skills = paired("Hybrid ablation: no skills")
    diff_desired, p_desired = paired("Hybrid ablation: no desired_position")
    diff_popularity, p_popularity = paired("Hybrid ablation: no title_frequency")

    def verdict(diff: float, p: float, name: str) -> str:
        if not np.isfinite(diff):
            return "Not evaluated"
        if p < 0.05 and diff > 0:
            return f"Supported: removing {name} costs {diff:+.3f} NDCG@5 (p={p:.1e})"
        return f"Not supported: removing {name} changes NDCG@5 by {diff:+.3f} (p={p:.2f}, not significant)"

    popularity_only = scores.get("Popularity (training frequency)", float("nan"))
    if not np.isfinite(diff_popularity):
        claim_popularity = "Not evaluated"
    elif diff_popularity < 0.02 and hybrid > popularity_only:
        claim_popularity = (
            f"Supported: removing title frequency costs only {diff_popularity:+.3f} NDCG@5, "
            f"and popularity alone reaches {popularity_only:.3f} versus {hybrid:.3f} for the hybrid"
        )
    else:
        claim_popularity = (
            f"Not supported: removing title frequency costs {diff_popularity:+.3f} NDCG@5, "
            "so popularity carries much of the signal"
        )

    # Raw-title ranking is judged on its own rows, with end-to-end coverage.
    title_rows = summary[(summary["split"] == split) & (summary["granularity"] == "title") &
                         (summary["stage"] == "full-vocabulary ranking") & (summary["policy"] == "exact")]
    if title_rows.empty:
        claim_titles = "Not evaluated"
    else:
        title_scores = title_rows.set_index("model")["ndcg@5"]
        best_title_model = title_scores.idxmax()
        claim_titles = (
            f"Not supported at raw-title granularity: the best method reaches "
            f"{title_scores.max():.3f} NDCG@5 ({best_title_model}), against "
            f"{hybrid:.3f} for role families, and the training vocabulary covers only part of the test outcomes"
        )

    return {
        "claim_hybrid": (f"Supported: hybrid {hybrid:.3f} vs best unsupervised {unsupervised:.3f} NDCG@5"
                         if hybrid > unsupervised else
                         f"Not supported: hybrid {hybrid:.3f} does not beat {unsupervised:.3f}"),
        "claim_structured": verdict(diff_structured, p_structured, "the semantic and profile features entirely"),
        "claim_semantic": verdict(diff_semantic, p_semantic, "SBERT features"),
        "claim_skills": verdict(diff_skills, p_skills, "skill features"),
        "claim_desired": verdict(diff_desired, p_desired, "desired-position features"),
        "claim_popularity": claim_popularity,
        "claim_titles": claim_titles,
    }


def leakage_view(leakage: pd.DataFrame, granularity: str = "title") -> Tuple[str, str]:
    """Report table for the leakage ladder, plus a sentence stating the inflation."""
    view = leakage[(leakage["granularity"] == granularity) & (leakage["policy"] == "exact")]
    if view.empty:
        return "Not evaluated.", ""
    columns = ["protocol", "ndcg@5", "ndcg@5_inflation_vs_corrected", "map@5", "mrr", "hit@1", "hit@5"]
    corrected = view[view["protocol"].eq("corrected protocol")].iloc[0]
    naive = view.iloc[-1]
    ratio = naive["ndcg@5"] / corrected["ndcg@5"] if corrected["ndcg@5"] > 0 else float("nan")
    before_split = view[view["protocol"].str.contains("before the split")]
    vocabulary_note = ""
    if len(before_split) and before_split.iloc[0]["candidate_vocabulary"] > corrected["candidate_vocabulary"]:
        vocabulary_note = (
            f" Note that fitting the catalogue before the split also grows the candidate vocabulary from "
            f"{int(corrected['candidate_vocabulary'])} to {int(before_split.iloc[0]['candidate_vocabulary'])} "
            "entries, because titles that only the test cohort contains become rankable. That is part of the "
            "same defect: it turns an unseen outcome into a retrievable candidate, which is why this single "
            "row accounts for most of the inflation."
        )
    note = (
        f"On the {granularity} vocabulary, the original protocol reports "
        f"NDCG@5 {naive['ndcg@5']:.3f} where the corrected protocol reports "
        f"{corrected['ndcg@5']:.3f}: an inflation of {naive['ndcg@5'] - corrected['ndcg@5']:+.3f} "
        f"({ratio:.1f}x). Hit@1 moves from {corrected['hit@1']:.3f} to {naive['hit@1']:.3f}. "
        "Any result produced under the original protocol is therefore not comparable "
        "with a leakage-free one." + vocabulary_note
    )
    return markdown_table(view[columns]), note


def build_report(tables: Dict[str, pd.DataFrame], summary: pd.DataFrame, per_query: pd.DataFrame,
                 retrieval: pd.DataFrame, cfg: Config, primary_split: str,
                 leakage: pd.DataFrame, agreement: pd.DataFrame, annotation_n: int) -> None:
    import datetime as dt

    main = summary[(summary["split"] == primary_split) & (summary["granularity"] == "family") &
                   (summary["stage"] == "full-vocabulary ranking") & (summary["policy"] == "exact")]
    headline = main[["model", "ndcg@5", "ndcg@5_ci_low", "ndcg@5_ci_high", "map@5", "mrr", "hit@5", "queries"]]
    headline = headline[~headline["model"].str.startswith("Hybrid ablation")]
    ablation = main[main["model"].str.startswith("Hybrid ablation") | main["model"].eq("Hybrid XGBRanker")][
        ["model", "ndcg@5", "hit@5"]
    ]
    retrieval_view = retrieval[retrieval["split"] == primary_split]

    verdicts = claim_verdict(summary, per_query, primary_split)
    leakage_table, leakage_note = leakage_view(leakage)

    filled = agreement[agreement["items"].astype(float) > 0] if "items" in agreement else agreement
    rater_rows = filled[filled["comparison"].eq("annotator A vs annotator B")] if len(filled) else filled
    if len(rater_rows) and not rater_rows[rater_rows["subset"].eq("all")].empty:
        row = rater_rows[rater_rows["subset"].eq("all")].iloc[0]
        claim_agreement = (f"Measured: Cohen's kappa {row['cohen_kappa']:.2f} on {int(row['items'])} titles "
                           f"(raw agreement {row['raw_agreement']:.2f})")
    else:
        claim_agreement = ("Pending: stratified sample of "
                           f"{annotation_n} titles ready in `artifacts/annotation/taxonomy_sample.csv`; "
                           "run `python run_experiment.py kappa` once two annotators have filled it")

    random_row = main[main["model"].str.startswith("Random ranking")]["ndcg@5"]
    text = SUMMARY_TEMPLATE.format(
        leakage_table=leakage_table,
        leakage_note=leakage_note,
        claim_agreement=claim_agreement,
        annotation_n=annotation_n,
        timestamp=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        primary_split=primary_split,
        headline_table=markdown_table(headline),
        retrieval_table=markdown_table(retrieval_view),
        ablation_table=markdown_table(ablation),
        random_ndcg=float(random_row.iloc[0]) if len(random_row) else float("nan"),
        bootstrap=cfg.bootstrap_samples,
        n_queries=int(tables["dataset_flow"].iloc[3]["records"]),
        n_survey=int(tables["dataset_flow"].iloc[4]["records"]),
        survey_share=tables["dataset_flow"].iloc[4]["records"] / max(tables["dataset_flow"].iloc[3]["records"], 1),
        survey_cohort_table="\n".join("  " + line for line in
                                      markdown_table(tables["survey_coverage_by_cohort"]).splitlines()),
        n_families=int(tables["title_counts_summary"].iloc[0]["role_families"]),
        n_titles=int(tables["title_counts_summary"].iloc[0]["normalized_titles"]),
        **verdicts,
    )
    (TABLES.parent / "results_summary.md").write_text(text, encoding="utf-8")


# ===========================================================================
# Run identity: manifest, fingerprints, registry
# ===========================================================================

def file_fingerprint(path: Path) -> Dict[str, object]:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()[:16]}


def git_commit() -> str:
    import subprocess

    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={ROOT}", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=15,
        )
        return result.stdout.strip() or "unavailable"
    except Exception:
        return "unavailable"


def hardware_record() -> Dict[str, object]:
    """Recorded so the paper's hardware paragraph can be written from facts."""
    record = {
        "machine": platform.node(), "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(), "python": platform.python_version(),
        "execution": "local CPU", "gpu_available": False, "gpu_name": None,
    }
    try:
        import torch

        record["torch"] = torch.__version__
        record["gpu_available"] = bool(torch.cuda.is_available())
        if record["gpu_available"]:
            record["gpu_name"] = torch.cuda.get_device_name(0)
            record["execution"] = "local GPU"
    except ImportError:
        record["torch"] = None
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        record["execution"] = "Google Colab"
    return record


def new_run(cfg: Config, masked: bool) -> Tuple[str, Path]:
    import datetime as dt

    code_hash = hashlib.sha256((ROOT / "run_experiment.py").read_bytes()).hexdigest()[:6]
    run_id = f"{dt.datetime.now():%Y%m%d-%H%M%S}-{code_hash}"
    run_dir = RUNS / run_id
    configure_output_paths(run_dir)
    LOGGER.info("run id %s -> %s", run_id, run_dir)
    return run_id, run_dir


def write_manifest(run_id: str, run_dir: Path, cfg: Config, params: Dict[str, object],
                   queries: pd.DataFrame, started: float, summary: pd.DataFrame,
                   extra: Dict[str, object]) -> Dict[str, object]:
    import datetime as dt
    import sklearn
    import xgboost

    versions = {
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
    }
    try:
        import sentence_transformers
        versions["sentence-transformers"] = sentence_transformers.__version__
    except ImportError:
        pass

    label_digest = hashlib.sha256(
        "|".join(sorted(queries["QueryID"].astype(str) + ":" + queries["ObservedFamily"])).encode()
    ).hexdigest()[:16]

    manifest = {
        "run_id": run_id,
        "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(time.time() - started, 1),
        "git_commit": git_commit(),
        "code_sha256": hashlib.sha256((ROOT / "run_experiment.py").read_bytes()).hexdigest()[:16],
        "seed": cfg.random_state,
        "primary_metric": PRIMARY_METRIC,
        "selected_hyperparameters": params,
        "privacy": {
            "identifier_masking": "enabled" if MASKER.enabled else "DISABLED",
            "method": "salted SHA-256 pseudonyms (first 10 hex chars), stable per salt",
            "salt_fingerprint": MASKER.fingerprint() if MASKER.enabled else None,
            "salt_location": str(PRIVATE / "id_salt.txt"),
            "free_text_scrubbing": ["emails", "urls", "phone numbers", "social handles"],
            "pseudonyms_issued": len(MASKER.mapping),
        },
        "inputs": [file_fingerprint(ROOT / p) for p in [cfg.students_path, cfg.survey_path, *cfg.alumni_paths]],
        "dataset": {
            "usable_labelled_profiles": int(len(queries)),
            "role_families": int(queries["ObservedFamily"].nunique()),
            "with_survey_evidence": int(queries["HasSurvey"].sum()),
            "label_digest": label_digest,
        },
        "hardware": hardware_record(),
        "versions": versions,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        **extra,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def register_run(manifest: Dict[str, object], summary: pd.DataFrame, primary_split: str) -> pd.DataFrame:
    """One row per run, so a paper number can always be traced to the run that produced it."""
    view = summary[(summary["split"] == primary_split) & (summary["granularity"] == "family") &
                   (summary["stage"] == "full-vocabulary ranking") & (summary["policy"] == "exact")]
    scores = view.set_index("model")["ndcg@5"] if not view.empty else pd.Series(dtype=float)
    row = {
        "run_id": manifest["run_id"], "finished": manifest["finished"],
        "duration_seconds": manifest["duration_seconds"], "git_commit": manifest["git_commit"],
        "code_sha256": manifest["code_sha256"], "seed": manifest["seed"],
        "masking": manifest["privacy"]["identifier_masking"],
        "output_scan": manifest["privacy"].get("output_scan", "not run"),
        "salt_fingerprint": manifest["privacy"]["salt_fingerprint"],
        "profiles": manifest["dataset"]["usable_labelled_profiles"],
        "role_families": manifest["dataset"]["role_families"],
        "label_digest": manifest["dataset"]["label_digest"],
        "primary_split": primary_split,
        "hybrid_ndcg@5": float(scores.get("Hybrid XGBRanker", float("nan"))),
        "structured_only_ndcg@5": float(scores.get("Structured-only XGBRanker", float("nan"))),
        "sbert_cosine_ndcg@5": float(scores.get("SBERT cosine (frozen)", float("nan"))),
        "random_ndcg@5": float(scores.get("Random ranking (20 seeds)", float("nan"))),
        "execution": manifest["hardware"]["execution"],
        "processor": manifest["hardware"]["processor"],
        "gpu": manifest["hardware"]["gpu_name"] or "none",
        "encoder": manifest["config"]["encoder"],
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    index_path = RUNS / "index.csv"
    frame = pd.DataFrame([row])
    if index_path.exists():
        frame = pd.concat([pd.read_csv(index_path), frame], ignore_index=True)
    frame.to_csv(index_path, index=False)
    return frame


def verify_no_identifiers(run_dir: Path) -> Dict[str, object]:
    """Scan everything a run wrote for anything that still looks like a student number."""
    offenders = []
    for path in sorted(run_dir.rglob("*")):
        if path.suffix.lower() not in {".csv", ".md", ".tex", ".json", ".txt"} or not path.is_file():
            continue
        hits = BARE_ID_RE.findall(path.read_text(encoding="utf-8", errors="replace"))
        if hits:
            offenders.append({"file": str(path.relative_to(run_dir)), "matches": len(hits),
                              "examples": sorted(set(hits))[:3]})
    status = "clean" if not offenders else "IDENTIFIERS FOUND"
    if offenders:
        LOGGER.error("privacy check failed in %s: %s", run_dir, offenders[:5])
    else:
        LOGGER.info("privacy check: no identifier-like strings in %s", run_dir)
    return {"status": status, "files_with_matches": offenders}


def publish_latest(run_dir: Path) -> None:
    """Mirror the newest run to artifacts/latest so documents can use stable paths."""
    import shutil

    if LATEST.exists():
        shutil.rmtree(LATEST)
    shutil.copytree(run_dir, LATEST)
    (ARTIFACTS / "latest_run.txt").write_text(run_dir.name + "\n", encoding="utf-8")


# ===========================================================================
# Masking utilities for files produced elsewhere (notebooks, earlier runs)
# ===========================================================================

def mask_directory(source: Path, destination: Path, masker: Pseudonymizer) -> pd.DataFrame:
    """Rewrite every CSV in a directory with pseudonymous identifiers and scrubbed text."""
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(source.rglob("*.csv")):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        before = int(sum(frame[c].astype(str).str.contains(BARE_ID_RE, regex=True).sum() for c in frame.columns))
        masked = masker.mask_frame(frame)
        after = int(sum(masked[c].astype(str).str.contains(BARE_ID_RE, regex=True).sum() for c in masked.columns))
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        masked.to_csv(target, index=False)
        rows.append({"file": str(path.relative_to(source)), "rows": len(frame),
                     "identifier_cells_before": before, "identifier_cells_after": after})
    return pd.DataFrame(rows)


def scrub_notebook(path: Path, destination: Path) -> Dict[str, int]:
    """Copy a notebook with all executed outputs removed, so it can be shared."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cleared = 0
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            if cell.get("outputs"):
                cleared += 1
            cell["outputs"] = []
            cell["execution_count"] = None
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"cells": len(notebook.get("cells", [])), "outputs_cleared": cleared}


# ===========================================================================
# Public release builder
# ===========================================================================
# Builds a de-identified bundle for publication. Nothing is copied unless it is
# on the allowlist, every released table is checked for small cells, and the
# bundle is scanned before it is written. Publication still requires written
# permission from the data owner; this only prepares the files.

RELEASE_K = 5          # minimum group size; smaller groups are suppressed

# Aggregate tables that contain no identifiers, raw titles or free text.
RELEASE_SAFE_TABLES = [
    "model_comparison", "ablations", "long_tail", "retrieval_recall", "paired_comparisons",
    "feature_importance", "error_categories", "leakage_demonstration", "hyperparameter_trials",
    "dataset_flow", "dataset_records_by_source", "dataset_missingness", "dataset_join_coverage",
    "survey_coverage_by_cohort", "title_counts_summary", "title_frequency_distribution",
    "label_policy", "split_counts", "vocabulary_coverage", "taxonomy_agreement",
]
# Tables released only after suppressing small groups.
RELEASE_SUPPRESS_TABLES = {"per_family_hybrid": "queries", "performance_by_program": "queries"}
# Never released: raw titles, free text, per-person rows, unsalted hashes, fold membership.
RELEASE_DENYLIST = [
    "per_query_metrics", "title_normalization_examples", "title_mapping_to_review",
    "title_to_family_mapping", "family_summary", "duplicate_conflicts", "case_studies",
    "cv_fold_assignments", "fold_prototype_members", "all_test_rankings",
    "error_analysis_worst_queries", "shap_local_examples", "student_recommendations_top5",
]
GPA_BANDS = [(0.0, 2.75, "< 2.75"), (2.75, 3.00, "2.75-2.99"), (3.00, 3.50, "3.00-3.49"), (3.50, 4.01, ">= 3.50")]


def suppress_small_groups(df: pd.DataFrame, count_column: str, k: int = RELEASE_K) -> Tuple[pd.DataFrame, int]:
    """Replace every value in rows whose group is smaller than k with 'suppressed'."""
    if count_column not in df.columns:
        return df, 0
    small = pd.to_numeric(df[count_column], errors="coerce").fillna(0) < k
    if not small.any():
        return df, 0
    # Object dtype first: pandas 3 refuses to put "suppressed" into a float column.
    out = df.astype(object).copy()
    for column in out.columns:
        if column != count_column:
            out.loc[small, column] = "suppressed"
    out.loc[small, count_column] = f"< {k}"
    return out, int(small.sum())


def public_per_query(run_dir: Path, k: int = RELEASE_K) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Per-query results with the quasi-identifiers removed.

    Study programme, cohort and survey flag are dropped, because programme x
    cohort x family can be unique. Only the pseudonym, the metrics and the
    family (every family has at least k members) are kept.
    """
    frame = pd.read_csv(run_dir / "tables" / "per_query_metrics.csv")
    keep = ["qid", "model", "policy", "split", "stage", "observed_family", "bucket"] + METRIC_NAMES
    public = frame[[c for c in keep if c in frame.columns]].copy()
    sizes = public.drop_duplicates("qid")["observed_family"].value_counts()
    rare = set(sizes[sizes < k].index)
    public.loc[public["observed_family"].isin(rare), "observed_family"] = "suppressed (small family)"
    return public, {"rows": int(len(public)), "families_suppressed": len(rare),
                    "smallest_family_released": int(sizes[sizes >= k].min()) if len(sizes[sizes >= k]) else 0}


def public_profile_aggregates(cfg: Config, queries: pd.DataFrame, k: int = RELEASE_K) -> Dict[str, pd.DataFrame]:
    """Banded, suppressed aggregate views of the cohort: no exact GPA, no rare cells."""
    tables: Dict[str, pd.DataFrame] = {}

    gpa = queries.assign(band=pd.cut(queries["GPA"],
                                     bins=[b[0] for b in GPA_BANDS] + [GPA_BANDS[-1][1]],
                                     labels=[b[2] for b in GPA_BANDS], right=False, include_lowest=True))
    counts = gpa.groupby("band", observed=False).size().rename("alumni").reset_index()
    tables["gpa_bands"], _ = suppress_small_groups(counts, "alumni", k)

    by_program = queries.groupby("ProgramKey").size().rename("alumni").reset_index()
    by_program.columns = ["study_program", "alumni"]
    tables["alumni_by_program"], _ = suppress_small_groups(by_program, "alumni", k)

    by_family = queries.groupby("ObservedFamily").size().rename("alumni").reset_index()
    by_family.columns = ["role_family", "alumni"]
    tables["alumni_by_role_family"], _ = suppress_small_groups(by_family, "alumni", k)

    cross = queries.groupby(["ProgramKey", "ObservedFamily"]).size().rename("alumni").reset_index()
    cross.columns = ["study_program", "role_family", "alumni"]
    tables["program_by_family"], suppressed = suppress_small_groups(cross, "alumni", k)
    tables["program_by_family"].attrs["suppressed_cells"] = suppressed
    return tables


GPA_BANDS_COARSE = [(0.0, 3.50, "< 3.50"), (3.50, 4.01, ">= 3.50")]
UNSPECIFIED_RELEASE_FAMILY = "unspecified (not classified)"

# Quasi-identifier generalisation ladder for the record-level release. Role
# family is always kept; programme, cohort, GPA band, seniority and the survey
# flag are coarsened step by step. A record climbs only as far as it must for
# its combination to be shared by at least k alumni, and is dropped if even the
# coarsest level leaves it below k.
QI_LADDER = [
    ("programme, cohort, GPA band, seniority, survey flag",
     lambda r: (r["study_program"], r["cohort"], r["gpa_band"], r["seniority"], r["has_survey_profile"])),
    ("programme, cohort, GPA band, survey flag",
     lambda r: (r["study_program"], r["cohort"], r["gpa_band"], "any", r["has_survey_profile"])),
    ("programme, cohort, coarse GPA band, survey flag",
     lambda r: (r["study_program"], r["cohort"], r["gpa_coarse"], "any", r["has_survey_profile"])),
    ("programme, GPA band, seniority, survey flag",
     lambda r: (r["study_program"], "any", r["gpa_band"], r["seniority"], r["has_survey_profile"])),
    ("programme, GPA band, survey flag",
     lambda r: (r["study_program"], "any", r["gpa_band"], "any", r["has_survey_profile"])),
    ("programme, coarse GPA band, survey flag",
     lambda r: (r["study_program"], "any", r["gpa_coarse"], "any", r["has_survey_profile"])),
    ("programme, survey flag",
     lambda r: (r["study_program"], "any", "any", "any", r["has_survey_profile"])),
    ("coarse GPA band, survey flag",
     lambda r: ("any", "any", r["gpa_coarse"], "any", r["has_survey_profile"])),
    ("role family only",
     lambda r: ("any", "any", "any", "any", "any")),
]
QI_COLUMNS = ["role_family", "study_program", "cohort", "gpa_band", "seniority", "has_survey_profile"]

# Each line of the release checklist, the action taken, and where to verify it.
RELEASE_CHECKLIST = [
    ("Direct identifiers: names, student IDs, NIMs, e-mails, phones, CV links, handles",
     "removed", "no identifier column is carried; row ids are a shuffled counter unrelated to any NIM"),
    ("The SHA-256 pseudonymisation salt",
     "not in this file", "no pseudonyms here at all, so the salt cannot reverse anything in it"),
    ("Company names and raw job titles",
     "removed", "only one of 24 role families per row; no employer field"),
    ("Free text: survey answers, career plans, CV text",
     "removed", "reduced to has_survey_profile, yes or no"),
    ("Exact GPA",
     "banded", "four bands, coarsened to two or dropped where a class needs it"),
    ("Rare combinations of programme, cohort, family and GPA",
     "generalised then dropped", "every combination is shared by at least k alumni; see kanonymity_classes.csv"),
    ("Embeddings of student text",
     "not in this file", "no derived vectors are released"),
]


def gpa_band(value: float, bands) -> str:
    """Band an exact GPA; 'unknown' when it is missing or out of range."""
    if value is None or not np.isfinite(value):
        return "unknown"
    for low, high, label in bands:
        if low <= value < high:
            return label
    return "unknown"


def public_record_level(queries: pd.DataFrame, cfg: Config,
                        k: int = RELEASE_K) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    One row per alumnus from the raw workbooks, k-anonymous on its quasi-identifiers.

    Nothing identifying is carried: no NIM, no name, no employer, no raw title,
    no exact GPA and no free text. What is left - programme, cohort, GPA band,
    seniority, survey flag - is generalised per record along QI_LADDER until the
    record shares its combination with at least k - 1 others. Records that never
    reach k are dropped rather than released.

    The row identifier is a fresh sequential number drawn in a seeded shuffle,
    not the salted pseudonym used elsewhere, so these rows cannot be joined back
    to the per-query metrics to rebuild a fuller profile.
    """
    family = queries["ObservedFamily"].astype(str).replace(UNSPECIFIED_FAMILY, UNSPECIFIED_RELEASE_FAMILY)
    sizes = family.value_counts()
    small_families = set(sizes[sizes < k].index)

    base = pd.DataFrame({
        "study_program": queries["ProgramKey"].astype(str).replace("", "unknown"),
        "cohort": queries["Cohort"].astype(str).replace("", "unknown"),
        "gpa_band": [gpa_band(v, GPA_BANDS) for v in queries["GPA"]],
        "gpa_coarse": [gpa_band(v, GPA_BANDS_COARSE) for v in queries["GPA"]],
        "seniority": queries["Seniority"].astype(str).replace("", "unspecified"),
        "has_survey_profile": np.where(queries["HasSurvey"].to_numpy(), "yes", "no"),
        "role_family": [("suppressed (small family)" if f in small_families else f) for f in family],
    })

    # Climb the ladder: a class is final only once it holds at least k records.
    pending = list(range(len(base)))
    assigned = {}
    rows_view = base.to_dict("records")
    for level, (_, recode) in enumerate(QI_LADDER):
        if not pending:
            break
        keys = {i: (rows_view[i]["role_family"],) + recode(rows_view[i]) for i in pending}
        counts = Counter(keys.values())
        still = []
        for i in pending:
            if counts[keys[i]] >= k:
                assigned[i] = (level, keys[i])
            else:
                still.append(i)
        pending = still

    rows = [dict(zip(QI_COLUMNS, key), generalisation_level=QI_LADDER[level][0])
            for level, key in (assigned[i] for i in sorted(assigned))]
    records = pd.DataFrame(rows, columns=QI_COLUMNS + ["generalisation_level"])
    if records.empty:
        return records, pd.DataFrame(), {"rows": 0, "source_rows": int(len(base)),
                                         "dropped_below_k": int(len(base)), "k": k}

    rng = np.random.default_rng(cfg.random_state)
    records = records.iloc[rng.permutation(len(records))].reset_index(drop=True)
    records.insert(0, "record_id", [f"REC-{n:05d}" for n in range(1, len(records) + 1)])

    classes = (records.groupby(QI_COLUMNS + ["generalisation_level"], observed=True)
               .size().rename("records").reset_index().sort_values("records", ascending=False))
    stats = {
        "rows": int(len(records)),
        "source_rows": int(len(base)),
        "dropped_below_k": int(len(base) - len(records)),
        "equivalence_classes": int(len(classes)),
        "smallest_class": int(classes["records"].min()),
        "k": k,
        "records_by_generalisation_level": {str(level): int(n) for level, n
                                            in records["generalisation_level"].value_counts().items()},
        "families_suppressed": len(small_families),
        "cohort_retained_rows": int((records["cohort"] != "any").sum()),
    }
    return records, classes, stats


def release_checklist(stats) -> pd.DataFrame:
    """The release checklist as a table, so a reader can audit the file against it."""
    rows = [{"requirement": requirement, "action": action, "evidence": evidence}
            for requirement, action, evidence in RELEASE_CHECKLIST]
    rows.append({"requirement": "Written permission from the data owner",
                 "action": "outstanding",
                 "evidence": "BINUS School of Computer Science owns these records; do not publish "
                             "this file before permission is granted in writing"})
    rows.append({"requirement": f"Minimum group size k = {stats.get('k')}",
                 "action": "enforced",
                 "evidence": f"{stats.get('rows')} of {stats.get('source_rows')} rows released; "
                             f"smallest class {stats.get('smallest_class')}; "
                             f"{stats.get('dropped_below_k')} rows dropped"})
    return pd.DataFrame(rows)


def public_taxonomy(queries: pd.DataFrame, students: pd.DataFrame, alumni_ids: set,
                    k: int = RELEASE_K) -> Dict[str, pd.DataFrame]:
    """
    The taxonomy without identifying raw titles.

    A title held by fewer than k alumni can single a person out, so only titles
    at or above the threshold are named; the rest are reported as counts. Skill
    profiles are released only for skills shared by at least k students.
    """
    counts = queries["ObservedTitle"].value_counts()
    frequent = counts[counts >= k]
    rows = []
    for title, n in frequent.items():
        family, _, _ = title_family_reason(title)
        rows.append({"normalized_title": title, "alumni": int(n), "role_family": family,
                     "seniority": title_seniority(title)})
    titles = pd.DataFrame(rows)

    withheld = counts[counts < k]
    summary = pd.DataFrame([{
        "titles_total": int(counts.size),
        "titles_released": int(frequent.size),
        "titles_withheld_below_threshold": int(withheld.size),
        "alumni_covered_by_released_titles": int(frequent.sum()),
        "alumni_in_withheld_titles": int(withheld.sum()),
        "threshold_k": k,
    }])

    usable = students[~students["StudentID"].isin(alumni_ids)]
    skill_counts: Dict[str, Counter] = {}
    for skills, families in zip(usable["SkillList"], usable["InterestFamilies"]):
        for family in families:
            skill_counts.setdefault(family, Counter()).update(set(skills))
    families = pd.DataFrame([
        {"role_family": family,
         "description": FAMILY_DESCRIPTIONS.get(family, ""),
         "alumni": int((queries["ObservedFamily"] == family).sum()),
         "skills_shared_by_at_least_k_students": ", ".join(
             s for s, n in sorted(skill_counts.get(family, {}).items(), key=lambda kv: (-kv[1], kv[0])) if n >= k
         )[:400]}
        for family in sorted(FAMILY_DESCRIPTIONS)
    ])
    families, _ = suppress_small_groups(families, "alumni", k)
    return {"role_families": families, "released_titles": titles, "title_release_summary": summary}


def scan_release(directory: Path) -> Dict[str, object]:
    """Final gate: look for identifiers, contact details and the salt in the bundle."""
    findings = []
    salt_path = PRIVATE / "id_salt.txt"
    salt = salt_path.read_text(encoding="utf-8").strip() if salt_path.exists() else None
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".md", ".json", ".txt", ".tex"}:
            continue
        if path.name == "SHA256SUMS.txt":
            continue   # hex digests can start with nine digits and trip the pattern
        text = path.read_text(encoding="utf-8", errors="replace")
        issues = {}
        if BARE_ID_RE.search(text):
            issues["identifier_like"] = sorted(set(BARE_ID_RE.findall(text)))[:3]
        if EMAIL_RE.search(text):
            issues["emails"] = True
        if salt and salt in text:
            issues["salt_present"] = True
        if issues:
            findings.append({"file": str(path.relative_to(directory)), **issues})
    return {"status": "clean" if not findings else "REVIEW REQUIRED", "findings": findings}


RELEASE_README = """# Public data release: alumni-derived career-role recommendation

Bundle built from run `{run_id}` on {date} by
`python run_experiment.py release`.

## Release status

**This bundle is prepared, not cleared.** The underlying tracer-study and
student records belong to the School of Computer Science, BINUS University.
Written permission from the data owner is required before any of this is
published. The paper's data-availability statement should continue to say that
the data are available from the School on request.

## What this bundle contains

De-identified records and aggregated results only:

* `dataset/alumni_records_deidentified.csv`: one row per labelled alumnus, with
  study programme, GPA band, seniority, survey-response flag and role family.
  The quasi-identifiers are generalised per record until every combination is
  shared by at least {k} alumni, and `dataset/kanonymity_classes.csv` lists each
  resulting equivalence class with its size so the guarantee can be checked.
  Row identifiers are a fresh shuffled sequence, not the pseudonyms used in the
  results tables, so these rows cannot be joined to the per-query metrics.
* ranking results for every method, metric, split and relevance policy
* feature-group ablations, long-tail breakdown, retrieval coverage, error categories
* the leakage demonstration
* dataset-level counts: cohort sizes, field availability, GPA **bands**, role-family sizes
* the role-family taxonomy with descriptions, and job titles held by at least {k} alumni
* per-query ranking metrics under pseudonyms, with quasi-identifiers removed
* figures and IEEE-formatted tables

## What was removed, and why

| Removed | Reason |
|---|---|
| Names, student numbers, NIMs, e-mail addresses, phone numbers, CV links, social handles | direct identifiers |
| The pseudonymisation salt and the re-identification map | with the salt, pseudonyms can be reversed by anyone holding a list of NIMs |
| Raw job titles held by fewer than {k} alumni ({withheld} of {total} titles) | a title held by one person can identify them |
| Company names, employer industry, position free text | identifying, and post-outcome |
| Free text: survey answers, career plans, CV text, individual skill lists | re-identifiable and may contain contact details |
| Exact GPA | released as four bands instead |
| Study programme and cohort on per-query rows | programme x cohort x role family can be unique |
| Cohort, exact seniority and survey flag on record rows, where needed | generalised per record until each quasi-identifier combination reaches k = {k} |
| Any group smaller than k = {k} | suppressed, shown as "suppressed" with the count as "< {k}" |
| Sentence-BERT embeddings of student text | derived personal data |
| The raw workbooks | not ours to publish |

## De-identification method

Student and alumni identifiers were replaced with salted SHA-256 pseudonyms
(16-byte random salt, digest truncated to 12 hexadecimal characters and prefixed
with a letter). Pseudonyms are stable within the release, so per-query rows can
be joined across tables, but cannot be reversed without the salt, which is held
locally and is not part of this bundle. Free-text fields were scrubbed of
e-mail addresses, links, phone numbers and handles before aggregation. Group
sizes below k = {k} are suppressed. In the record-level file the quasi-identifiers
are generalised along a fixed ladder, from programme with a four-way GPA band
down to role family alone, and any record whose combination still falls below
k is dropped rather than released. The bundle was scanned for identifier-like
strings, contact details and the salt before release; the result is in
`privacy_report.json`.

## Reproducing

The code is at `run_experiment.py` in the project repository. With the original
workbooks in place, `python run_experiment.py all` reproduces every table here,
and `python run_experiment.py release` rebuilds this bundle. `run_manifest.json`
records the seed, code hash, input-file fingerprints and package versions.

## Files

{file_list}

Checksums are in `SHA256SUMS.txt`.
"""


def build_public_release(cfg: Config, run_dir: Path, destination: Path, k: int = RELEASE_K) -> Dict[str, object]:
    import datetime as dt
    import shutil

    if destination.exists():
        shutil.rmtree(destination)
    (destination / "results").mkdir(parents=True, exist_ok=True)
    (destination / "dataset").mkdir(parents=True, exist_ok=True)
    (destination / "taxonomy").mkdir(parents=True, exist_ok=True)
    (destination / "figures").mkdir(parents=True, exist_ok=True)
    (destination / "latex").mkdir(parents=True, exist_ok=True)

    source_tables = run_dir / "tables"
    run_id = run_dir.name
    if run_dir == LATEST and (ARTIFACTS / "latest_run.txt").exists():
        run_id = (ARTIFACTS / "latest_run.txt").read_text(encoding="utf-8").strip()
    report: Dict[str, object] = {"run_id": run_id, "k": k, "released": [], "suppressed": {}, "withheld": []}

    for name in RELEASE_SAFE_TABLES:
        path = source_tables / f"{name}.csv"
        if path.exists():
            shutil.copy2(path, destination / "results" / f"{name}.csv")
            report["released"].append(f"results/{name}.csv")
    for name, count_column in RELEASE_SUPPRESS_TABLES.items():
        path = source_tables / f"{name}.csv"
        if not path.exists():
            continue
        table, suppressed = suppress_small_groups(pd.read_csv(path), count_column, k)
        table.to_csv(destination / "results" / f"{name}.csv", index=False)
        report["released"].append(f"results/{name}.csv")
        report["suppressed"][name] = suppressed

    per_query, stats = public_per_query(run_dir, k)
    per_query.to_csv(destination / "results" / "per_query_metrics_pseudonymous.csv", index=False)
    report["released"].append("results/per_query_metrics_pseudonymous.csv")
    report["per_query"] = stats

    # Dataset and taxonomy aggregates are rebuilt from source, so the released
    # views are banded and suppressed rather than copied.
    alumni, _ = load_alumni(cfg)
    survey = load_survey(cfg)
    students = load_students(cfg)
    titled = alumni[alumni["RawTitle"].ne("")].reset_index(drop=True)
    all_queries = build_queries(titled, survey)
    queries = all_queries[all_queries["ObservedFamily"].ne(UNSPECIFIED_FAMILY)].reset_index(drop=True)

    for name, table in public_profile_aggregates(cfg, queries, k).items():
        table.to_csv(destination / "dataset" / f"{name}.csv", index=False)
        report["released"].append(f"dataset/{name}.csv")

    # Every alumnus with a recorded outcome, including the titles the taxonomy
    # could not classify, so the released file matches the raw workbooks in scope.
    records, classes, record_stats = public_record_level(all_queries, cfg, k)
    records.to_csv(destination / "dataset" / "alumni_records_deidentified.csv", index=False)
    classes.to_csv(destination / "dataset" / "kanonymity_classes.csv", index=False)
    release_checklist(record_stats).to_csv(destination / "dataset" / "checklist_compliance.csv", index=False)
    report["released"] += ["dataset/alumni_records_deidentified.csv", "dataset/kanonymity_classes.csv",
                           "dataset/checklist_compliance.csv"]
    report["record_level"] = record_stats
    taxonomy = public_taxonomy(queries, students, set(alumni["AlumniID"]), k)
    for name, table in taxonomy.items():
        table.to_csv(destination / "taxonomy" / f"{name}.csv", index=False)
        report["released"].append(f"taxonomy/{name}.csv")

    for figure in sorted((run_dir / "figures").glob("*.png")):
        shutil.copy2(figure, destination / "figures" / figure.name)
        report["released"].append(f"figures/{figure.name}")
    # Only the tables this runner generates. Anything else in that folder (for
    # instance a manuscript draft, which carries author contact details) stays out.
    generated_tex = {"model_comparison", "ablations", "dataset_flow", "dataset_missingness",
                     "retrieval_recall", "title_counts", "leakage_demonstration"}
    for tex in sorted((run_dir / "latex").glob("*.tex")):
        if tex.stem not in generated_tex:
            report["withheld"].append(f"latex/{tex.name}")
            continue
        shutil.copy2(tex, destination / "latex" / tex.name)
        report["released"].append(f"latex/{tex.name}")
    for name in ["run_manifest.json", "results_summary.md"]:
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, destination / name)
            report["released"].append(name)
    report["withheld"] += [f"{n}.csv" for n in RELEASE_DENYLIST if (source_tables / f"{n}.csv").exists()]

    # The manifest records local paths and the salt fingerprint; strip both.
    manifest_path = destination / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["privacy"].pop("salt_fingerprint", None)
        manifest["privacy"].pop("salt_location", None)
        manifest["hardware"].pop("machine", None)
        manifest["config"] = {k2: v for k2, v in manifest.get("config", {}).items()
                              if k2 not in {"students_path", "survey_path", "alumni_paths"}}
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    summary = taxonomy["title_release_summary"].iloc[0]
    files = sorted(str(p.relative_to(destination)) for p in destination.rglob("*") if p.is_file())
    (destination / "README.md").write_text(
        RELEASE_README.format(
            run_id=run_id, date=dt.datetime.now().strftime("%Y-%m-%d"), k=k,
            withheld=int(summary["titles_withheld_below_threshold"]), total=int(summary["titles_total"]),
            file_list="\n".join(f"* `{f}`" for f in files),
        ),
        encoding="utf-8",
    )

    scan = scan_release(destination)
    report["privacy_scan"] = scan
    (destination / "privacy_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    checksums = []
    for path in sorted(destination.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            checksums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(destination)}")
    (destination / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return report


# ===========================================================================
# Notebook generation
# ===========================================================================
# The notebook is generated from this file, so the two can never drift. Code
# cells follow the section banners above; driver cells at the end run the
# pipeline and display the written (already masked) tables.

BANNER = "# " + "=" * 75

NOTEBOOK_INTRO = """# Alumni-derived career-role recommendation

Generated from `run_experiment.py` by `python run_experiment.py notebook`.
Edit the script and regenerate; do not edit this notebook by hand.

Run the cells in order. The definition cells only define functions, then the
driver cells at the end execute the full experiment and display the results.

Identifiers are pseudonymised before anything is written or displayed, so no
student number appears in this notebook's outputs."""

NOTEBOOK_DRIVER = [
    ("md", """## Run the experiment

This performs data preparation, the leakage demonstration, the cross-validated
comparison, the report and the annotation sample. It writes a fresh run
directory under `artifacts/runs/` and mirrors it to `artifacts/latest/`.
Allow a few minutes; SBERT embeddings are cached between runs."""),
    ("code", """logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)

cfg = Config()
run_all(cfg, stages=["prepare", "experiment", "cv", "report"], mask=True)"""),
    ("md", """## Results

Every table below is read back from the run directory, so what you see is
exactly what was exported, with identifiers already pseudonymised."""),
    ("code", """RUN = LATEST                      # artifacts/latest mirrors the newest run
print("mirrored run:", (ARTIFACTS / "latest_run.txt").read_text(encoding="utf-8").strip())
TABLE_DIR = RUN / "tables"

def show(name, rows=None, columns=None):
    frame = pd.read_csv(TABLE_DIR / f"{name}.csv")
    if columns:
        frame = frame[[column for column in columns if column in frame.columns]]
    display(frame.head(rows) if rows else frame)

manifest = json.loads((RUN / "run_manifest.json").read_text(encoding="utf-8"))
print("run id      :", manifest["run_id"])
print("masking     :", manifest["privacy"]["identifier_masking"], "| output scan:", manifest["privacy"]["output_scan"])
print("hardware    :", manifest["hardware"]["execution"], "|", manifest["hardware"]["processor"])
print("profiles    :", manifest["dataset"]["usable_labelled_profiles"], "| families:", manifest["dataset"]["role_families"])"""),
    ("md", "### Dataset"),
    ("code", """show("dataset_flow")
show("dataset_missingness")
show("survey_coverage_by_cohort")
show("title_counts_summary")"""),
    ("md", """### Main comparison

Proposed model versus baselines, primary metric NDCG@5 under the exact-outcome
policy. `model_comparison.csv` also holds the graded policy, the raw-title
vocabulary and the two-stage re-ranking rows."""),
    ("code", """comparison = pd.read_csv(TABLE_DIR / "model_comparison.csv")
primary = comparison[(comparison["granularity"] == "family") &
                     (comparison["stage"] == "full-vocabulary ranking") &
                     (comparison["policy"] == "exact")]
for split, group in primary.groupby("split"):
    print(split)
    display(group[["model", "ndcg@5", "ndcg@5_ci_low", "ndcg@5_ci_high",
                   "map@5", "mrr", "hit@1", "hit@5", "queries"]]
           .sort_values("ndcg@5", ascending=False).reset_index(drop=True))"""),
    ("md", "### Does the evidence support the proposed model?"),
    ("code", """per_query = pd.read_csv(TABLE_DIR / "per_query_metrics.csv")
view = per_query[(per_query["granularity"] == "family") &
                 (per_query["stage"] == "full-vocabulary ranking")]

# Splits are compared separately: an alumnus can appear in the cohort test set
# and in a cross-validation fold, so pooling them would double-count queries.
verdicts = []
for (split, policy), group in view.groupby(["split", "policy"]):
    wide = group.pivot_table(index="qid", columns="model", values="ndcg@5")
    hybrid = wide["Hybrid XGBRanker"]
    for rival in [c for c in wide.columns if c != "Hybrid XGBRanker" and not c.startswith("Hybrid")]:
        difference, p_value = paired_test(hybrid, wide[rival])
        verdicts.append({"split": split[:28], "policy": policy, "baseline": rival,
                         "queries": int(len(wide)), "hybrid_minus_baseline": difference,
                         "p_wilcoxon": p_value,
                         "verdict": "hybrid better" if (p_value < 0.05 and difference > 0)
                         else ("baseline better" if (p_value < 0.05 and difference < 0) else "no difference")})
display(pd.DataFrame(verdicts).sort_values(["split", "policy", "hybrid_minus_baseline"]).reset_index(drop=True))"""),
    ("md", "### Ablations, long tail and retrieval"),
    ("code", """show("ablations", columns=["model", "policy", "ndcg@5", "hit@5"])
show("long_tail")
show("retrieval_recall")
show("feature_importance")"""),
    ("md", """### Leakage demonstration

Each row adds one defect of the original protocol to the row above, on the same
split, model, metrics and candidate budget."""),
    ("code", """leakage = pd.read_csv(TABLE_DIR / "leakage_demonstration.csv")
display(leakage[(leakage["granularity"] == "title") & (leakage["policy"] == "exact")]
        [["protocol", "ndcg@5", "ndcg@5_inflation_vs_corrected", "map@5", "mrr", "hit@1", "hit@5"]]
        .reset_index(drop=True))"""),
    ("md", "### Error analysis and per-family results"),
    ("code", """show("error_categories")
show("per_family_hybrid", columns=["observed_family", "ndcg@5", "hit@1", "hit@5", "queries"])
show("performance_by_program", columns=["program", "ndcg@5", "hit@5", "queries"])"""),
    ("md", "### Figures"),
    ("code", """from IPython.display import Image

for figure in sorted((RUN / "figures").glob("*.png")):
    print(figure.name)
    display(Image(filename=str(figure)))"""),
    ("md", """### Taxonomy validation (pending annotation)

The sample is written for two independent annotators. Hide `model_family` from
them, then run `python run_experiment.py kappa`."""),
    ("code", """sample = pd.read_csv(RUN / "annotation" / "taxonomy_sample.csv")
print(f"{len(sample)} titles, strata: {sample['stratum'].value_counts().to_dict()}")
display(sample[["normalized_title", "frequency", "stratum", "model_family"]].head(10))
show("taxonomy_agreement")"""),
    ("md", """### Run registry

One row per run, so any number in the paper can be traced to the execution that
produced it."""),
    ("code", """registry = pd.read_csv(RUNS / "index.csv")
display(registry[["run_id", "finished", "seed", "profiles", "label_digest", "masking", "output_scan",
                  "hybrid_ndcg@5", "structured_only_ndcg@5", "execution"]])"""),
]


def parse_sections(source: str) -> List[Tuple[str, str]]:
    """Split this module into (title, code) blocks using its section banners."""
    lines = source.splitlines()
    sections: List[Tuple[str, str]] = []
    title, body = "Setup", []
    index = 0
    while index < len(lines):
        line = lines[index]
        is_banner = line.startswith("# ====") and index + 2 < len(lines) and lines[index + 2].startswith("# ====")
        if is_banner:
            sections.append((title, "\n".join(body).strip("\n")))
            title = lines[index + 1].lstrip("# ").strip()
            body = []
            index += 3
            continue
        if line.startswith('if __name__ == "__main__":'):
            break
        body.append(line)
        index += 1
    sections.append((title, "\n".join(body).strip("\n")))
    return [(t, c) for t, c in sections if c.strip()]


def build_notebook(destination: Path, source_path: Optional[Path] = None) -> Dict[str, int]:
    source_path = source_path or (ROOT / "run_experiment.py")
    source = source_path.read_text(encoding="utf-8")
    sections = parse_sections(source)

    def cell(kind: str, text: str) -> dict:
        lines = text.splitlines(keepends=True)
        base = {"id": hashlib.sha1(text.encode()).hexdigest()[:8], "metadata": {}, "source": lines}
        if kind == "md":
            return {"cell_type": "markdown", **base}
        return {"cell_type": "code", "execution_count": None, "outputs": [], **base}

    cells = [cell("md", NOTEBOOK_INTRO)]
    for title, code in sections:
        cells.append(cell("md", f"## {title}"))
        cells.append(cell("code", code))
    for kind, text in NOTEBOOK_DRIVER:
        cells.append(cell(kind, text))

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": platform.python_version()},
            "generated_from": source_path.name,
            "generator_note": "regenerate with: python run_experiment.py notebook",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"cells": len(cells), "definition_sections": len(sections),
            "driver_cells": len(NOTEBOOK_DRIVER)}


# ===========================================================================
# Orchestration
# ===========================================================================

def identity_split(queries: pd.DataFrame, fraction: float, seed: int):
    """Identity-grouped split; every person stays entirely on one side."""
    from sklearn.model_selection import train_test_split

    ids = queries["QueryID"].astype(str).unique()
    left, right = train_test_split(ids, test_size=fraction, random_state=seed)
    return (queries[queries["QueryID"].astype(str).isin(set(left))].reset_index(drop=True),
            queries[queries["QueryID"].astype(str).isin(set(right))].reset_index(drop=True))


def run_all(cfg: Config, stages: Sequence[str], mask: bool = True) -> None:
    from sklearn.model_selection import KFold

    global MASKER
    started = time.time()
    for directory in (ARTIFACTS, CACHE, PRIVATE):
        directory.mkdir(parents=True, exist_ok=True)
    MASKER = Pseudonymizer.load_or_create(enabled=mask)
    if not mask:
        LOGGER.warning("identifier masking is DISABLED; outputs will contain real student numbers")
    run_id, run_dir = new_run(cfg, mask)

    LOGGER.info("loading workbooks")
    alumni, conflicts = load_alumni(cfg)
    survey = load_survey(cfg)
    students = load_students(cfg)
    titled = alumni[alumni["RawTitle"].ne("")].reset_index(drop=True)
    all_queries = build_queries(titled, survey)
    queries = all_queries[all_queries["ObservedFamily"].ne(UNSPECIFIED_FAMILY)].reset_index(drop=True)
    queries["_row"] = np.arange(len(queries))
    family_skills = external_family_skills(students, set(alumni["AlumniID"]))

    buckets = queries["ObservedFamily"].value_counts()
    queries["bucket"] = queries["ObservedFamily"].map(
        lambda f: "head" if buckets[f] >= cfg.head_min_freq else ("mid" if buckets[f] >= cfg.mid_min_freq else "tail")
    )

    tables = dataset_tables(alumni, conflicts, survey, students, queries, family_skills, cfg)
    for name, frame in tables.items():
        write_table(frame, name)
    LOGGER.info("dataset tables written")
    if "prepare" in stages and "experiment" not in stages:
        return

    embeddings = {"queries": encode_texts(queries["ProfileText"].tolist(), cfg.encoder)}
    # Separate encoding for the leakage demonstration, where the observed title
    # is copied into the query text as the original notebook did.
    embeddings["leaky"] = encode_texts(leaky_profile_text(queries), cfg.encoder)

    # ---- Experiment 4: taxonomy annotation sample for two independent raters ----
    ANNOTATION.mkdir(parents=True, exist_ok=True)
    sample, codebook = make_annotation_sample(queries, cfg.annotation_sample_size, cfg.random_state)
    sample.to_csv(ANNOTATION / "taxonomy_sample.csv", index=False)
    codebook.to_csv(ANNOTATION / "taxonomy_codebook.csv", index=False)
    agreement = taxonomy_agreement(ANNOTATION / "taxonomy_sample.csv")
    write_table(agreement, "taxonomy_agreement")
    LOGGER.info("annotation sample: %d titles across %d strata", len(sample), sample["stratum"].nunique())

    # ---- Tuning on a validation split carved out of the training cohorts ----
    cohorts = sorted(queries["CohortOrder"].unique())
    train_pool = queries[queries["CohortOrder"] < cohorts[-1]].reset_index(drop=True)
    test_cohort = queries[queries["CohortOrder"] == cohorts[-1]].reset_index(drop=True)
    inner_train, validation = identity_split(train_pool, cfg.validation_fraction, cfg.random_state)

    params: Dict[str, object] = {}
    tuning_table = pd.DataFrame()
    if cfg.tune:
        LOGGER.info("tuning on the validation split (%d queries)", len(validation))
        catalogue = build_catalogue(inner_train, family_skills, "family")
        cat_emb = encode_texts(catalogue["PrototypeText"].tolist(), cfg.encoder)
        idf = skill_idf(inner_train["SkillList"].tolist() + list(family_skills.values()))
        X_tr, y_tr, qid_tr, _ = build_training_features(
            inner_train, catalogue, embeddings["queries"][inner_train["_row"].to_numpy()], cat_emb, idf, "family", cfg
        )
        val_covered = validation[validation["ObservedFamily"].isin(set(catalogue["Candidate"]))].reset_index(drop=True)
        X_val, y_val, qid_val, _ = build_features(
            val_covered, catalogue, embeddings["queries"][val_covered["_row"].to_numpy()], cat_emb,
            inner_train, idf, "family", cfg
        )
        params, tuning_table = tune_on_validation(X_tr, y_tr, qid_tr, X_val, y_val, qid_val, HYBRID_FEATURES, cfg)
        write_table(tuning_table, "hyperparameter_trials")
        LOGGER.info("selected parameters: %s", params)

    split_rows, per_query_frames, retrieval_frames, coverage_rows, importance_frames = [], [], [], [], []

    # ---- Primary: chronological cohort split ----
    cohort_name = f"cohort split (train {'+'.join(sorted(set(train_pool['Cohort'])))} -> test {test_cohort['Cohort'].iloc[0]})"
    for granularity in ("family", "title"):
        LOGGER.info("cohort split, %s vocabulary", granularity)
        result = run_single_split(cohort_name, train_pool, test_cohort, students, family_skills,
                                  granularity, cfg, params, embeddings)
        per_query_frames.append(result["per_query"])
        retrieval_frames.append(result["retrieval"])
        coverage_rows.append(result["coverage"])
        importance_frames.append(result["importance"])
    split_rows.append({"split": cohort_name, "train": len(train_pool), "validation": len(validation),
                       "test": len(test_cohort), "strategy": "chronological by graduation cohort"})

    # ---- Secondary: identity-grouped cross-validation (family vocabulary) ----
    if "cv" in stages or "all" in stages or "experiment" in stages:
        folds = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
        for fold, (train_idx, test_idx) in enumerate(folds.split(queries), start=1):
            LOGGER.info("cross-validation fold %d", fold)
            result = run_single_split(
                f"identity-grouped CV", queries.iloc[train_idx].reset_index(drop=True),
                queries.iloc[test_idx].reset_index(drop=True), students, family_skills, "family", cfg, params,
                embeddings,
            )
            result["per_query"]["fold"] = fold
            per_query_frames.append(result["per_query"])
            coverage_rows.append({**result["coverage"], "fold": fold})
            importance_frames.append(result["importance"])
            if fold == 1:
                retrieval_frames.append(result["retrieval"])
        split_rows.append({"split": "identity-grouped CV", "train": len(queries) - len(queries) // cfg.cv_folds,
                           "validation": 0, "test": len(queries) // cfg.cv_folds,
                           "strategy": f"{cfg.cv_folds}-fold, every alumnus tested once"})

    # ---- Experiment 1: leakage demonstration on the same split ----
    leakage_frames = []
    for granularity in ("family", "title"):
        leakage_frames.append(run_leakage_demonstration(
            queries, train_pool, test_cohort, students, family_skills, cfg, embeddings, granularity
        ))
    leakage = pd.concat(leakage_frames, ignore_index=True)
    write_table(leakage, "leakage_demonstration")

    per_query = pd.concat(per_query_frames, ignore_index=True)
    per_query["bucket"] = per_query["qid"].map(queries.set_index(queries["QueryID"].astype(str))["bucket"])
    retrieval = pd.concat(retrieval_frames, ignore_index=True)
    summary = summarise(per_query, cfg)
    importance = pd.concat(importance_frames, ignore_index=True)

    # ---- Derived tables ----
    write_table(summary, "model_comparison")
    write_table(per_query, "per_query_metrics")
    write_table(retrieval, "retrieval_recall")
    write_table(pd.DataFrame(coverage_rows), "vocabulary_coverage")
    write_table(pd.DataFrame(split_rows), "split_counts")
    write_table(importance.groupby("feature", as_index=False)["gain_importance"].mean()
                .sort_values("gain_importance", ascending=False), "feature_importance")

    family_view = per_query[(per_query["granularity"] == "family") & (per_query["policy"] == "exact") &
                            (per_query["stage"] == "full-vocabulary ranking")]
    write_table(summary[summary["model"].str.startswith("Hybrid")], "ablations")
    write_table(family_view.pivot_table(index=["split", "model"], columns="bucket", values="hit@5",
                                        aggfunc="mean").reset_index(), "long_tail")
    hybrid = family_view[family_view["model"].eq("Hybrid XGBRanker")]
    per_family = hybrid.groupby("observed_family", as_index=False)[METRIC_NAMES].mean()
    per_family["queries"] = hybrid.groupby("observed_family")["qid"].size().to_numpy()
    write_table(per_family.sort_values("ndcg@5", ascending=False), "per_family_hybrid")
    write_table(hybrid.groupby("program", as_index=False)[METRIC_NAMES + ["qid"]]
                .agg({**{m: "mean" for m in METRIC_NAMES}, "qid": "count"})
                .rename(columns={"qid": "queries"}), "performance_by_program")

    def categorise(row) -> str:
        if row["hit@5"]:
            return "correct in top 5"
        if row["bucket"] == "tail":
            return "rare role family"
        if not row["has_survey"]:
            return "no pre-outcome profile evidence"
        if row["ndcg@5"] > 0:
            return "related family ranked, exact missed"
        return "profile present but mismatched"

    errors = hybrid.copy()
    errors["error_category"] = errors.apply(categorise, axis=1)
    counts = errors["error_category"].value_counts().rename("queries").rename_axis("error_category").reset_index()
    counts["share"] = counts["queries"] / len(errors)
    write_table(counts, "error_categories")

    # ---- Paired comparisons against the hybrid ----
    primary = family_view[family_view["split"] == cohort_name]
    wide = primary.pivot_table(index="qid", columns="model", values="ndcg@5")
    rows, raw_p = [], {}
    for model in wide.columns:
        if model == "Hybrid XGBRanker":
            continue
        diff, p = paired_test(wide["Hybrid XGBRanker"], wide[model])
        raw_p[model] = p
        rows.append({"model": model, "mean_ndcg5_difference_vs_hybrid": diff, "p_wilcoxon": p})
    adjusted = holm_adjust(raw_p)
    comparisons = pd.DataFrame(rows)
    if len(comparisons):
        comparisons["p_holm"] = comparisons["model"].map(adjusted)
    write_table(comparisons, "paired_comparisons")

    # ---- LaTeX, figures, templates, config, summary ----
    main_tex = summary[(summary["split"] == cohort_name) & (summary["granularity"] == "family") &
                       (summary["stage"] == "full-vocabulary ranking") & (summary["policy"] == "exact")]
    write_latex(main_tex[["model", "ndcg@5", "map@5", "mrr", "recall@5", "hit@5"]],
                "model_comparison", "Role-family ranking on the held-out graduation cohort (exact-outcome relevance).",
                "tab:model_comparison")
    write_latex(tables["dataset_flow"], "dataset_flow", "Dataset preparation flow.", "tab:dataset_flow", "%.0f")
    write_latex(tables["dataset_missingness"][["field", "available", "missing", "share_available"]],
                "dataset_missingness", "Availability of pre-outcome fields across usable alumni profiles.",
                "tab:missingness")
    write_latex(retrieval[retrieval["split"] == cohort_name], "retrieval_recall",
                "Retrieval recall at candidate cutoff $N$ before re-ranking.", "tab:retrieval")
    write_latex(main_tex[main_tex["model"].str.startswith("Hybrid")][["model", "ndcg@5", "hit@5"]],
                "ablations", "Feature-group ablations of the hybrid ranker.", "tab:ablations")
    write_latex(tables["title_counts_summary"], "title_counts", "Job-title vocabulary before and after normalization.",
                "tab:titles", "%.1f")
    leak_tex = leakage[(leakage["granularity"] == "title") & (leakage["policy"] == "exact")]
    write_latex(leak_tex[["protocol", "ndcg@5", "ndcg@5_inflation_vs_corrected", "map@5", "mrr", "hit@1", "hit@5"]],
                "leakage_demonstration",
                "Effect of each leakage source, measured on the same split and candidate budget.",
                "tab:leakage")

    figures = make_figures(summary, per_query, retrieval, tables, cfg)
    templates = write_templates()

    manifest = write_manifest(
        run_id, run_dir, cfg, params, queries, started, summary,
        extra={
            "preprocess_version": PREPROCESS_VERSION,
            "features_used": HYBRID_FEATURES,
            "feature_groups": FEATURE_GROUPS,
            "sensitive_fields_never_read": list(cfg.sensitive_fields),
            "post_outcome_fields_never_read": list(cfg.post_outcome_fields),
            "splits": split_rows,
            "figures": figures,
            "templates": templates,
            "annotation_sample_titles": int(len(sample)),
        },
    )
    build_report(tables, summary, per_query, retrieval, cfg, cohort_name, leakage, agreement, len(sample))
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    privacy_check = verify_no_identifiers(run_dir)
    manifest["privacy"]["output_scan"] = privacy_check["status"]
    manifest["privacy"]["output_scan_offenders"] = privacy_check["files_with_matches"]
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    registry = register_run(manifest, summary, cohort_name)
    id_map = MASKER.save_map()
    publish_latest(run_dir)
    LOGGER.info("done; run %s written to %s (mirrored to %s)", run_id, run_dir, LATEST)

    print("\n" + "=" * 100)
    print("PRIMARY RESULT: role-family ranking, held-out graduation cohort, exact-outcome relevance")
    print("=" * 100)
    print(main_tex[["model", "ndcg@5", "ndcg@5_ci_low", "ndcg@5_ci_high", "map@5", "mrr", "hit@5", "queries"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nVocabulary coverage")
    print(pd.DataFrame(coverage_rows).to_string(index=False))
    print(f"\nRun id            : {run_id}")
    print(f"Run directory     : {run_dir}")
    print(f"Mirrored to       : {LATEST}")
    print(f"Run registry      : {RUNS / 'index.csv'} ({len(registry)} runs recorded)")
    print(f"Summary           : {run_dir / 'results_summary.md'}")
    print(f"Output privacy scan: {privacy_check['status']}")
    print(f"Identifier masking: {manifest['privacy']['identifier_masking']} "
          f"({manifest['privacy']['pseudonyms_issued']} pseudonyms, salt {manifest['privacy']['salt_fingerprint']})")
    if id_map:
        print(f"Re-identification : {id_map} (private; never publish or commit)")
    print(f"Execution         : {manifest['hardware']['execution']} on {manifest['hardware']['processor']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["all", "prepare", "experiment", "report", "kappa", "mask-dir",
                                 "scrub-notebook", "notebook", "release", "dataset"])
    parser.add_argument("--no-mask", action="store_true",
                        help="write real identifiers (internal debugging only; never publish the result)")
    parser.add_argument("--dir", help="mask-dir: directory of CSVs to pseudonymise")
    parser.add_argument("--notebook", help="scrub-notebook: notebook whose outputs should be cleared")
    parser.add_argument("--out", help="output directory or file for mask-dir / scrub-notebook / release")
    parser.add_argument("--run", help="release: run id under artifacts/runs (default: the mirrored latest run)")
    parser.add_argument("--k", type=int, default=RELEASE_K, help="release: minimum group size (default 5)")
    parser.add_argument("--split", default="both", choices=["both", "cohort", "cv"])
    parser.add_argument("--no-tune", action="store_true", help="skip the validation hyperparameter search")
    parser.add_argument("--no-cache", action="store_true", help="ignore cached embeddings")
    parser.add_argument("--bootstrap", type=int, default=None, help="bootstrap resamples (default 1000)")
    parser.add_argument("--quick", action="store_true", help="small run for smoke-testing the pipeline")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    cfg = Config()
    if args.no_tune:
        cfg.tune = False
    if args.bootstrap is not None:
        cfg.bootstrap_samples = args.bootstrap
    if args.quick:
        cfg.tune = False
        cfg.bootstrap_samples = 100
        cfg.random_baseline_seeds = 3
        cfg.cv_folds = 2
    global MASKER
    if args.stage == "dataset":
        destination = Path(args.out) if args.out else ROOT / "public_release" / "dataset"
        destination.mkdir(parents=True, exist_ok=True)
        alumni, _ = load_alumni(cfg)
        titled = alumni[alumni["RawTitle"].ne("")].reset_index(drop=True)
        records, classes, stats = public_record_level(build_queries(titled, load_survey(cfg)), cfg, args.k)
        target = destination / "alumni_records_deidentified.csv"
        records.to_csv(target, index=False)
        classes.to_csv(destination / "kanonymity_classes.csv", index=False)
        release_checklist(stats).to_csv(destination / "checklist_compliance.csv", index=False)
        findings = verify_no_identifiers(destination)
        print(f"de-identified dataset: {target}")
        print(f"  rows released   : {stats['rows']} of {stats['source_rows']} "
              f"({stats['dropped_below_k']} dropped below k = {stats['k']})")
        print(f"  columns         : {', '.join(records.columns)}")
        print(f"  classes         : {stats['equivalence_classes']}, smallest {stats['smallest_class']}")
        print(f"  cohort retained : {stats['cohort_retained_rows']} rows")
        for level, n in stats["records_by_generalisation_level"].items():
            print(f"      {n:>5}  {level}")
        print(f"  identifier scan : {'clean' if not findings else findings}")
        print("\nPublication requires written permission from the data owner; this only prepares the file.")
        return 0 if not findings else 2

    if args.stage == "release":
        run_dir = (RUNS / args.run) if args.run else LATEST
        if not (run_dir / "tables").exists():
            print(f"no run found at {run_dir}; run `python run_experiment.py all` first")
            return 1
        MASKER = Pseudonymizer.load_or_create(enabled=True)
        destination = Path(args.out) if args.out else ROOT / "public_release"
        report = build_public_release(cfg, run_dir, destination, args.k)
        print(f"release bundle: {destination}")
        print(f"  source run      : {report['run_id']}  (k = {report['k']})")
        print(f"  files released  : {len(report['released'])}")
        print(f"  tables withheld : {len(report['withheld'])} -> {', '.join(report['withheld'])}")
        print(f"  suppressed rows : {report['suppressed']}")
        print(f"  per-query rows  : {report['per_query']}")
        print(f"  privacy scan    : {report['privacy_scan']['status']}")
        for finding in report["privacy_scan"]["findings"]:
            print("   !", finding)
        print("\nPublication requires written permission from the data owner; this only prepares the files.")
        return 0 if report["privacy_scan"]["status"] == "clean" else 2

    if args.stage == "notebook":
        destination = Path(args.out) if args.out else ROOT / "run_experiment.ipynb"
        stats = build_notebook(destination)
        print(f"wrote {destination}: {stats['cells']} cells "
              f"({stats['definition_sections']} definition sections + {stats['driver_cells']} driver cells)")
        print("regenerate after editing run_experiment.py; do not edit the notebook by hand")
        return 0

    if args.stage == "mask-dir":
        if not args.dir:
            print("usage: python run_experiment.py mask-dir --dir <folder> [--out <folder>]")
            return 1
        source = Path(args.dir)
        destination = Path(args.out) if args.out else source.parent / f"{source.name}_masked"
        PRIVATE.mkdir(parents=True, exist_ok=True)
        MASKER = Pseudonymizer.load_or_create(enabled=True)
        report = mask_directory(source, destination, MASKER)
        MASKER.save_map()
        print(report.to_string(index=False))
        remaining = int(report["identifier_cells_after"].sum())
        print(f"\nmasked {len(report)} files into {destination}")
        print(f"identifier-like cells before: {int(report['identifier_cells_before'].sum())}, after: {remaining}")
        print(f"pseudonyms issued: {len(MASKER.mapping)} (salt {MASKER.fingerprint()})")
        return 0 if remaining == 0 else 2

    if args.stage == "scrub-notebook":
        if not args.notebook:
            print("usage: python run_experiment.py scrub-notebook --notebook <file.ipynb> [--out <file.ipynb>]")
            return 1
        source = Path(args.notebook)
        destination = Path(args.out) if args.out else source.with_suffix(".shareable.ipynb")
        stats = scrub_notebook(source, destination)
        print(f"wrote {destination}: {stats['cells']} cells, outputs cleared from {stats['outputs_cleared']} code cells")
        return 0

    if args.stage == "kappa":
        path = ANNOTATION / "taxonomy_sample.csv"
        if not path.exists():
            print(f"no annotation sample yet; run `python run_experiment.py prepare` first ({path})")
            return 1
        report = taxonomy_agreement(path)
        write_table(report, "taxonomy_agreement")
        print(report.to_string(index=False))
        if report["items"].astype(float).max() == 0:
            print("\nThe sheet is still empty. Fill annotator_a_family and annotator_b_family "
                  "using artifacts/annotation/taxonomy_codebook.csv, then re-run.")
        return 0

    stages = {"all": ["prepare", "experiment", "cv", "report"], "prepare": ["prepare"],
              "experiment": ["prepare", "experiment"], "report": ["prepare", "experiment", "cv", "report"]}[args.stage]
    if args.split == "cohort":
        stages = [s for s in stages if s != "cv"]
    run_all(cfg, stages, mask=not args.no_mask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
