"""
Focused tests for the experiment runner. Standard library only:

    python -m unittest test_run_experiment -v

These cover the properties that make the evaluation defensible: split
isolation, training-only candidate construction, absence of target-derived
query features, retrieval-miss handling, metric correctness, and small
candidate vocabularies.
"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np
import pandas as pd

import run_experiment as rx


def toy_queries(n: int = 40) -> pd.DataFrame:
    """Synthetic queries with the same columns the real pipeline produces."""
    families = ["software engineer", "data / bi analyst", "cyber security", "ui/ux designer"]
    programs = ["software engineering", "data science", "cyber security"]
    rows = []
    for i in range(n):
        family = families[i % len(families)]
        rows.append({
            "QueryID": f"ID{i:03d}",
            "Cohort": "W69" if i % 3 else "W72",
            "CohortOrder": 69 if i % 3 else 72,
            "ProgramKey": programs[i % len(programs)],
            "ProgramText": programs[i % len(programs)],
            "GPA": 3.0 + (i % 10) / 10,
            "Skills": "python, sql" if i % 2 else "",
            "Desired": family if i % 4 == 0 else "",
            "Bootcamp": "", "Plan": "Bekerja", "ProgrammeNote": "",
            "ObservedTitle": family, "ObservedFamily": family,
            "Seniority": "unspecified", "HasSurvey": bool(i % 2),
            "SkillList": ["python", "sql"] if i % 2 else [],
            "InterestFamilies": {family} if i % 4 == 0 else set(),
            "HasProfileEvidence": 1.0 if i % 2 else 0.0,
            "ProfileText": f"Study program: {programs[i % len(programs)]}.",
            "_row": i,
        })
    return pd.DataFrame(rows)


def toy_embeddings(queries: pd.DataFrame, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((len(queries), dim)).astype("float32")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class TestNormalization(unittest.TestCase):
    def test_identifiers_stay_strings(self):
        self.assertEqual(rx.norm_id(9000000002), "9000000002")
        self.assertEqual(rx.norm_id("9000000002.0"), "9000000002")
        self.assertEqual(rx.norm_id(" 9000000002 "), "9000000002")
        self.assertEqual(rx.norm_id(float("nan")), "")

    def test_title_variants_collapse_to_one_family(self):
        for title in ["Junior Frontend Developer", "Front End Developer Intern", "frontend", "Front-End Engineer"]:
            self.assertEqual(rx.title_family(title), "front end developer", title)

    def test_seniority_is_kept_separately(self):
        self.assertEqual(rx.title_seniority("Junior Frontend Developer"), "junior")
        self.assertEqual(rx.title_seniority("Backend Developer Intern"), "intern/trainee")
        self.assertEqual(rx.title_family("Backend Developer Intern"), "back end engineer")

    def test_unidentifiable_titles_are_unspecified(self):
        for title in ["Staff", "Karyawan", "Intern", "Freelance"]:
            self.assertEqual(rx.title_family(title), rx.UNSPECIFIED_FAMILY, title)

    def test_skill_aliases_merge(self):
        self.assertEqual(rx.parse_skills("JS, React.js, Pyhton"), ["javascript", "python", "react"])
        self.assertEqual(rx.parse_skills("HTML & CSS"), ["css", "html"])
        self.assertEqual(rx.parse_skills("dll, -, basic"), [])


class TestMetrics(unittest.TestCase):
    def test_ndcg_matches_hand_calculation(self):
        labels = np.array([3, 0, 0, 0])
        scores = np.array([0.1, 0.9, 0.8, 0.7])      # exact outcome ranked 4th
        metrics = rx.query_metrics(labels, scores, "exact")
        self.assertAlmostEqual(metrics["ndcg@5"], 1 / math.log2(5), places=10)
        self.assertAlmostEqual(metrics["mrr"], 0.25, places=10)
        self.assertEqual(metrics["hit@1"], 0.0)
        self.assertEqual(metrics["hit@5"], 1.0)

    def test_perfect_ranking_scores_one(self):
        metrics = rx.query_metrics(np.array([3, 2, 0]), np.array([1.0, 0.5, 0.0]), "exact")
        for key in ("ndcg@5", "map@5", "mrr", "recall@5", "hit@1", "hit@5"):
            self.assertAlmostEqual(metrics[key], 1.0, places=10, msg=key)

    def test_graded_policy_credits_related_families(self):
        labels, scores = np.array([2, 3, 0]), np.array([1.0, 0.5, 0.0])
        exact = rx.query_metrics(labels, scores, "exact")
        graded = rx.query_metrics(labels, scores, "graded")
        self.assertAlmostEqual(exact["mrr"], 0.5)          # related candidate is not relevant
        self.assertAlmostEqual(graded["mrr"], 1.0)         # related candidate counts
        self.assertEqual(exact["hit@5"], 1.0)

    def test_retrieval_miss_scores_zero_everywhere(self):
        metrics = rx.query_metrics(np.array([0, 0, 0]), np.array([1.0, 0.5, 0.0]), "exact")
        self.assertTrue(all(value == 0.0 for value in metrics.values()), metrics)

    def test_missing_queries_are_counted_with_zero_credit(self):
        labels = pd.Series([3, 0])
        qids = pd.Series(["a", "a"])
        per_query = rx.evaluate(labels, np.array([1.0, 0.0]), qids, "exact", missing_qids=["b", "c"])
        self.assertEqual(len(per_query), 3)
        self.assertAlmostEqual(per_query["ndcg@5"].mean(), 1 / 3, places=10)

    def test_tiebreak_is_deterministic_and_order_independent(self):
        primary = np.array([1.0, 1.0, 1.0])
        secondary = np.array([0.1, 0.3, 0.2])
        ranks = rx.tiebreak(primary, secondary)
        self.assertEqual(list(np.argsort(-ranks)), [1, 2, 0])

    def test_bootstrap_interval_contains_mean(self):
        values = np.linspace(0, 1, 50)
        mean, low, high = rx.bootstrap_ci(values, 200, seed=1)
        self.assertAlmostEqual(mean, values.mean(), places=10)
        self.assertLess(low, mean)
        self.assertGreater(high, mean)


class TestLeakageProperties(unittest.TestCase):
    def setUp(self):
        self.cfg = rx.Config(oof_folds=3, random_state=0)
        self.queries = toy_queries()
        self.embeddings = toy_embeddings(self.queries)
        self.family_skills = {"software engineer": ["python", "java"], "data / bi analyst": ["sql", "excel"]}

    def test_no_target_derived_query_features(self):
        """The observed title must not reach the query text or the feature list."""
        alumni = pd.DataFrame([{
            "AlumniID": "900", "SecondaryID": "", "RawTitle": "Junior Pentester",
            "ProgramText": "Computer Science", "GPA": 3.4, "ProgrammeNote": "Regular Class Program",
            "Cohort": "W72", "CohortOrder": 72, "SourceFile": "toy.xlsx",
            "TitleNorm": rx.normalize_title("Junior Pentester"),
            "ObservedFamily": rx.title_family("Junior Pentester"),
            "Seniority": rx.title_seniority("Junior Pentester"), "ProgramKey": "computer science",
        }])
        survey = pd.DataFrame([{
            "AlumniID": "900", "SurveySkills": "Python, Burp Suite", "SurveyDesired": "Data Analyst",
            "SurveyBootcamp": "", "SurveyPlan": "Bekerja", "SurveyWave": "72",
        }])
        built = rx.build_queries(alumni, survey)
        profile = built["ProfileText"].iloc[0].lower()
        self.assertIn("burp suite", profile)                     # pre-outcome evidence is kept
        self.assertIn("data analyst", profile)                   # stated desire is pre-outcome
        self.assertNotIn("pentester", profile)                   # the outcome is not
        self.assertEqual(built["ObservedFamily"].iloc[0], "cyber security")
        self.assertNotIn("cyber security", built["InterestFamilies"].iloc[0])

        self.assertNotIn("desired_position_match", rx.HYBRID_FEATURES)
        for feature in rx.HYBRID_FEATURES:
            self.assertNotIn("observed", feature)
            self.assertNotIn("title_match", feature)

    def test_catalogue_is_built_from_training_data_only(self):
        train = self.queries[self.queries["ObservedFamily"].ne("cyber security")]
        catalogue = rx.build_catalogue(train, self.family_skills, "family")
        self.assertNotIn("cyber security", set(catalogue["Candidate"]))

    def test_statistics_exclude_the_queries_being_scored(self):
        """Popularity/prior statistics come from stat_queries, so they cannot see the test labels."""
        catalogue = rx.build_catalogue(self.queries, self.family_skills, "family")
        candidates = catalogue["Candidate"].tolist()
        without_security = self.queries[self.queries["ObservedFamily"].ne("cyber security")]
        share_all, prior_all = rx.outcome_statistics(self.queries, candidates, "family", self.cfg.prior_alpha)
        share_subset, _ = rx.outcome_statistics(without_security, candidates, "family", self.cfg.prior_alpha)
        security = candidates.index("cyber security")
        # Dropping those alumni from the statistics must lower that family's prior,
        # which proves the statistics read only the rows they are given.
        self.assertLess(share_subset[security], share_all[security])
        self.assertAlmostEqual(prior_all.to_numpy().sum(axis=1).mean(), 1.0, places=6)

    def test_out_of_fold_popularity_does_not_encode_the_label(self):
        """
        With leave-one-out counts, the popularity value of a query's own family
        is unique to it. Out-of-fold statistics must not have that property.
        """
        catalogue = rx.build_catalogue(self.queries, self.family_skills, "family")
        cat_emb = toy_embeddings(catalogue)
        idf = rx.skill_idf(self.queries["SkillList"].tolist())
        X, y, qid, meta = rx.build_training_features(
            self.queries, catalogue, self.embeddings, cat_emb, idf, "family", self.cfg
        )
        frame = X.assign(label=y.to_numpy(), candidate=meta["candidate"].to_numpy())
        # For each candidate, the popularity value must not separate positives from negatives.
        for candidate, group in frame.groupby("candidate"):
            positives = set(np.round(group.loc[group["label"] == 3, "popularity_log_share"], 9))
            negatives = set(np.round(group.loc[group["label"] != 3, "popularity_log_share"], 9))
            if positives and negatives:
                self.assertTrue(positives & negatives, f"popularity identifies the label for {candidate}")

    def test_identity_split_keeps_people_on_one_side(self):
        left, right = rx.identity_split(self.queries, 0.25, seed=0)
        self.assertEqual(set(left["QueryID"]) & set(right["QueryID"]), set())
        self.assertEqual(len(left) + len(right), len(self.queries))

    def test_cohort_split_is_chronological(self):
        train = self.queries[self.queries["CohortOrder"] < 72]
        test = self.queries[self.queries["CohortOrder"] == 72]
        self.assertTrue(train["CohortOrder"].max() < test["CohortOrder"].min())
        self.assertEqual(set(train["QueryID"]) & set(test["QueryID"]), set())

    def test_ground_truth_insertion_is_training_only(self):
        """Training candidate sets contain the observed outcome; test features never add it."""
        catalogue = rx.build_catalogue(self.queries, self.family_skills, "title")
        cat_emb = toy_embeddings(catalogue)
        cfg = rx.Config(rerank_cutoff_title=1, train_negatives=0, random_state=0)
        subsets = rx.sample_training_candidates(self.queries, catalogue, self.embeddings, cat_emb, "title", cfg)
        index = {c: i for i, c in enumerate(catalogue["Candidate"])}
        for subset, observed in zip(subsets, self.queries["ObservedTitle"]):
            self.assertIn(index[observed], subset)
        # Test-time features use the catalogue as given, with no insertion step.
        idf = rx.skill_idf(self.queries["SkillList"].tolist())
        X, y, qid, meta = rx.build_features(
            self.queries.head(3), catalogue, self.embeddings[:3], cat_emb, self.queries, idf, "title", cfg
        )
        self.assertEqual(len(X), 3 * len(catalogue))


class TestSmallVocabulary(unittest.TestCase):
    def test_sampling_terminates_with_tiny_vocabulary(self):
        """The original while-loop could not terminate when the vocabulary was small."""
        queries = toy_queries(6)
        single = queries.assign(ObservedTitle="software engineer", ObservedFamily="software engineer")
        catalogue = rx.build_catalogue(single, {}, "title")
        self.assertEqual(len(catalogue), 1)
        cfg = rx.Config(train_negatives=50, rerank_cutoff_title=50, random_state=0)
        subsets = rx.sample_training_candidates(single, catalogue, toy_embeddings(single),
                                                toy_embeddings(catalogue), "title", cfg)
        self.assertTrue(all(len(s) == 1 for s in subsets))

    def test_features_and_metrics_work_with_two_candidates(self):
        queries = toy_queries(8)
        two = queries[queries["ObservedFamily"].isin(["software engineer", "data / bi analyst"])].reset_index(drop=True)
        two["_row"] = np.arange(len(two))
        catalogue = rx.build_catalogue(two, {"software engineer": ["python"]}, "family")
        self.assertEqual(len(catalogue), 2)
        cfg = rx.Config(oof_folds=2, random_state=0)
        idf = rx.skill_idf(two["SkillList"].tolist())
        X, y, qid, meta = rx.build_features(
            two, catalogue, toy_embeddings(two), toy_embeddings(catalogue), two, idf, "family", cfg
        )
        self.assertEqual(len(X), len(two) * 2)
        self.assertEqual(set(y.unique()) - {0, 2, 3}, set())
        per_query = rx.evaluate(y, np.zeros(len(X)), qid, "exact")
        self.assertEqual(len(per_query), len(two))


class TestLeakageDemonstration(unittest.TestCase):
    """The demonstration must actually reproduce each defect, or it proves nothing."""

    def setUp(self):
        self.queries = toy_queries()
        self.catalogue = rx.build_catalogue(self.queries, {}, "family")
        self.cat_emb = toy_embeddings(self.catalogue)
        self.query_emb = toy_embeddings(self.queries)

    def test_ladder_is_cumulative_and_ends_at_the_naive_protocol(self):
        flags = [rx.asdict(f) for f in rx.LEAK_LADDER]
        switches = ["title_in_text", "desired_match", "title_skills", "global_stats", "gt_insertion"]
        self.assertEqual(sum(flags[0][s] for s in switches), 0)       # corrected baseline
        self.assertTrue(all(flags[-1][s] for s in switches))          # full naive protocol
        for earlier, later in zip(flags, flags[1:]):                  # one defect added per step
            self.assertEqual(sum(later[s] for s in switches) - sum(earlier[s] for s in switches), 1)
            for switch in switches:
                if earlier[switch]:
                    self.assertTrue(later[switch], switch)

    def test_leaky_query_text_contains_the_observed_title(self):
        leaky = rx.leaky_profile_text(self.queries)
        clean = self.queries["ProfileText"].tolist()
        for text, row in zip(leaky, self.queries.itertuples(index=False)):
            self.assertIn(row.ObservedTitle.split()[0], text.lower())
        self.assertNotEqual(leaky, clean)

    def test_title_derived_skills_only_fill_empty_profiles(self):
        mapping = {"software engineer": ["java"], "cyber security": ["nmap"]}
        filled = rx.apply_title_derived_skills(self.queries, mapping)
        for before, after, observed in zip(self.queries["SkillList"], filled["SkillList"],
                                           filled["ObservedTitle"]):
            if before:
                self.assertEqual(before, after)                       # real skills are untouched
            else:
                self.assertEqual(after, mapping.get(observed, []))    # otherwise target-derived

    def test_desired_match_feature_is_a_perfect_label_detector(self):
        """This is why the feature has to go: it reproduces the target."""
        idf = rx.skill_idf(self.queries["SkillList"].tolist())
        cfg = rx.Config(oof_folds=2, random_state=0)
        X, y, qid, meta = rx.build_features(self.queries, self.catalogue, self.query_emb, self.cat_emb,
                                            self.queries, idf, "family", cfg)
        feature = rx.desired_match_feature(meta, "family")
        exact = (y.to_numpy() == 3)
        self.assertTrue(feature[exact].all())                         # every true outcome scores 1
        self.assertEqual(feature.sum(), (y.to_numpy() > 0).sum())     # and only relevant ones do

    def test_ground_truth_insertion_only_when_requested(self):
        observed = self.queries["ObservedFamily"].tolist()
        candidates = self.catalogue["Candidate"].tolist()
        without = rx.retrieval_subsets(self.query_emb, self.cat_emb, 1, observed, candidates,
                                       insert_ground_truth=False)
        with_gt = rx.retrieval_subsets(self.query_emb, self.cat_emb, 1, observed, candidates,
                                       insert_ground_truth=True)
        index = {c: i for i, c in enumerate(candidates)}
        self.assertTrue(all(len(s) == 1 for s in without))
        self.assertTrue(all(index[o] in s for s, o in zip(with_gt, observed)))
        # At least one query must have needed the insertion, or the test is vacuous.
        self.assertTrue(any(index[o] not in s for s, o in zip(without, observed)))

    def test_retrieval_subsets_respect_a_small_vocabulary(self):
        subsets = rx.retrieval_subsets(self.query_emb, self.cat_emb, 999)
        self.assertTrue(all(len(s) == len(self.catalogue) for s in subsets))


class TestAnnotationAgreement(unittest.TestCase):
    def setUp(self):
        self.queries = toy_queries(60)

    def test_sample_is_stratified_by_frequency(self):
        sample, codebook = rx.make_annotation_sample(self.queries, sample_size=20, seed=0)
        self.assertTrue(set(sample["stratum"]).issubset({label for label, _, _ in rx.FREQUENCY_STRATA}))
        self.assertEqual(len(sample), sample["normalized_title"].nunique())
        for column in ("annotator_a_family", "annotator_b_family"):
            self.assertTrue((sample[column] == "").all())             # labels start empty
        self.assertIn("model_family", sample.columns)
        self.assertIn(rx.UNSPECIFIED_FAMILY, set(codebook["family"]))
        self.assertTrue(set(rx.FAMILY_DESCRIPTIONS).issubset(set(codebook["family"])))

    def test_cohen_kappa_known_values(self):
        self.assertAlmostEqual(rx.cohen_kappa(["a", "b", "c"], ["a", "b", "c"]), 1.0, places=10)
        # Perfect disagreement between two labels used equally often.
        self.assertAlmostEqual(rx.cohen_kappa(["a", "a", "b", "b"], ["b", "b", "a", "a"]), -1.0, places=10)
        # Worked example: observed agreement 7/10; marginals A (0.6, 0.4) and
        # B (0.5, 0.5) give expected 0.5, so kappa = (0.7 - 0.5) / (1 - 0.5).
        a = ["a"] * 6 + ["b"] * 4
        b = ["a"] * 4 + ["b"] * 2 + ["a"] * 1 + ["b"] * 3
        self.assertAlmostEqual(rx.cohen_kappa(a, b), (0.7 - 0.5) / (1 - 0.5), places=10)

    def test_cohen_kappa_matches_scikit_learn(self):
        from sklearn.metrics import cohen_kappa_score

        rng = np.random.default_rng(0)
        labels = ["software engineer", "data engineer", "cyber security", "educator"]
        for _ in range(5):
            a = list(rng.choice(labels, size=40))
            b = list(rng.choice(labels, size=40))
            self.assertAlmostEqual(rx.cohen_kappa(a, b), cohen_kappa_score(a, b), places=10)

    def test_agreement_report_handles_empty_and_filled_sheets(self):
        import tempfile

        sample, _ = rx.make_annotation_sample(self.queries, sample_size=20, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = __import__("pathlib").Path(tmp) / "sheet.csv"
            sample.to_csv(path, index=False)
            empty = rx.taxonomy_agreement(path)
            self.assertEqual(float(empty["items"].max()), 0.0)

            filled = sample.copy()
            filled["annotator_a_family"] = filled["model_family"]
            filled["annotator_b_family"] = filled["model_family"]
            filled.loc[filled.index[:2], "annotator_b_family"] = "educator"
            filled.to_csv(path, index=False)
            report = rx.taxonomy_agreement(path)
            overall = report[(report["comparison"] == "annotator A vs annotator B") &
                             (report["subset"] == "all")].iloc[0]
            self.assertEqual(int(overall["items"]), len(filled))
            self.assertAlmostEqual(overall["raw_agreement"], 1 - 2 / len(filled), places=10)
            self.assertLess(overall["cohen_kappa"], 1.0)
            rules_vs_a = report[report["comparison"] == "rules vs annotator A"].iloc[0]
            self.assertAlmostEqual(rules_vs_a["raw_agreement"], 1.0, places=10)


class TestCaching(unittest.TestCase):
    def test_cache_key_depends_on_model_preprocessing_and_content(self):
        texts = ["alpha", "beta"]
        base = rx.embedding_cache_key("model-a", texts)
        self.assertNotEqual(base, rx.embedding_cache_key("model-b", texts))
        self.assertNotEqual(base, rx.embedding_cache_key("model-a", ["alpha", "gamma"]))
        self.assertNotEqual(base, rx.embedding_cache_key("model-a", ["alphabeta"]))
        self.assertEqual(base, rx.embedding_cache_key("model-a", list(texts)))

    def test_cache_key_changes_with_preprocess_version(self):
        texts = ["alpha"]
        before = rx.embedding_cache_key("model-a", texts)
        original = rx.PREPROCESS_VERSION
        try:
            rx.PREPROCESS_VERSION = original + "-changed"
            self.assertNotEqual(before, rx.embedding_cache_key("model-a", texts))
        finally:
            rx.PREPROCESS_VERSION = original


class TestPseudonymization(unittest.TestCase):
    def setUp(self):
        self.masker = rx.Pseudonymizer(salt="test-salt", enabled=True)

    def test_pseudonyms_are_stable_and_salt_dependent(self):
        first = self.masker.code("9000000001", "alumni")
        self.assertEqual(first, self.masker.code("9000000001", "alumni"))
        self.assertTrue(first.startswith("ALM-"))
        self.assertNotIn("9000000001", first)
        # A pseudonym must never be mistakable for, or match the pattern of, a NIM.
        self.assertTrue(first.split("-")[1][0].isalpha(), first)
        self.assertFalse(rx.BARE_ID_RE.search(first), first)
        other_salt = rx.Pseudonymizer(salt="different-salt", enabled=True)
        self.assertNotEqual(first, other_salt.code("9000000001", "alumni"))
        # Same person, different population label, different pseudonym space.
        self.assertNotEqual(first, self.masker.code("9000000001", "student"))

    def test_distinct_identifiers_get_distinct_pseudonyms(self):
        ids = [str(9000000001 + i) for i in range(500)]
        codes = {self.masker.code(i, "alumni") for i in ids}
        self.assertEqual(len(codes), len(ids))
        self.assertEqual(self.masker.collisions(), [])
        for code in codes:
            self.assertFalse(rx.BARE_ID_RE.search(code), code)

    def test_masking_removes_identifiers_from_every_column(self):
        frame = pd.DataFrame({
            "qid": ["9000000001", "9000000002"],
            "StudentID": ["9000000003", "9000000004"],
            "observed_family": ["software engineer", "cyber security"],
            "pair": ["9000000001 -> it support", "9000000002 -> data engineer"],
            "ndcg@5": [0.5, 0.25],
        })
        masked = self.masker.mask_frame(frame)
        text = masked.to_csv(index=False)
        for raw in ["9000000001", "9000000002", "9000000003", "9000000004"]:
            self.assertNotIn(raw, text)
        self.assertIn("software engineer", text)                     # analysis columns survive
        self.assertEqual(masked["ndcg@5"].tolist(), [0.5, 0.25])
        # Embedded identifiers are mapped consistently with the column version.
        self.assertIn(masked["qid"].iloc[0], masked["pair"].iloc[0])

    def test_free_text_scrubbing(self):
        self.assertEqual(rx.scrub_text("reach me at john.doe@binus.ac.id"), "reach me at [email]")
        self.assertEqual(rx.scrub_text("portfolio: nicholas-siswanto.carrd.co/home"), "portfolio: [url]")
        self.assertEqual(rx.scrub_text("wa 081234567890"), "wa [phone]")
        self.assertEqual(rx.scrub_text("ig @somehandle"), "ig [handle]")
        self.assertEqual(rx.scrub_text("python, sql, react"), "python, sql, react")

    def test_numeric_values_are_not_mistaken_for_identifiers(self):
        """Float text such as 0.037996862 must survive masking untouched."""
        frame = pd.DataFrame({"feature": ["skill_overlap"], "gain": ["0.037996862"],
                              "note": ["score 0.039495427 and 12345678901234"]})
        masked = self.masker.mask_frame(frame)
        self.assertEqual(masked["gain"].iloc[0], "0.037996862")
        self.assertIn("0.039495427", masked["note"].iloc[0])
        self.assertIn("12345678901234", masked["note"].iloc[0])
        self.assertFalse(rx.BARE_ID_RE.search("0.037996862"))
        self.assertTrue(rx.BARE_ID_RE.search("student 9000000001."))   # still catches a real NIM

    def test_masking_is_idempotent(self):
        """Masking an already-masked table must not alter it (folders get re-masked)."""
        frame = pd.DataFrame({
            "qid": ["9000000001", "9000000002"],
            "pair": ["9000000001 -> it support", "9000000002 -> data engineer"],
            "notes": ["wa 081234567890 and mail a@b.com", "score 0.037996862"],
        })
        once = self.masker.mask_frame(frame)
        twice = self.masker.mask_frame(once)
        pd.testing.assert_frame_equal(once, twice)
        self.assertNotIn("[phone]", once["qid"].iloc[0])
        self.assertIn("[phone]", once["notes"].iloc[0])
        self.assertIn("0.037996862", once["notes"].iloc[1])

    def test_disabled_masker_is_a_passthrough(self):
        off = rx.Pseudonymizer(salt="s", enabled=False)
        frame = pd.DataFrame({"qid": ["9000000001"]})
        self.assertEqual(off.mask_frame(frame)["qid"].iloc[0], "9000000001")

    def test_mask_directory_clears_identifier_cells(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            source = __import__("pathlib").Path(tmp) / "in"
            source.mkdir()
            pd.DataFrame({"qid": ["9000000001"], "score": [0.4],
                          "notes": ["contact 9000000002 at a@b.com"]}).to_csv(source / "x.csv", index=False)
            destination = __import__("pathlib").Path(tmp) / "out"
            report = rx.mask_directory(source, destination, self.masker)
            written = (destination / "x.csv").read_text(encoding="utf-8")
            self.assertNotIn("9000000001", written)
            self.assertNotIn("9000000002", written)
            self.assertIn("[email]", written)
            self.assertEqual(int(report["identifier_cells_after"].sum()), 0)
            self.assertGreater(int(report["identifier_cells_before"].sum()), 0)

    def test_scrub_notebook_clears_outputs(self):
        import tempfile

        notebook = {"cells": [
            {"cell_type": "code", "source": ["print(1)"], "execution_count": 3,
             "outputs": [{"text": ["9000000001"]}]},
            {"cell_type": "markdown", "source": ["text"]},
        ], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
        with tempfile.TemporaryDirectory() as tmp:
            path = __import__("pathlib").Path(tmp) / "nb.ipynb"
            out = __import__("pathlib").Path(tmp) / "nb.clean.ipynb"
            path.write_text(json.dumps(notebook), encoding="utf-8")
            stats = rx.scrub_notebook(path, out)
            self.assertEqual(stats["outputs_cleared"], 1)
            written = out.read_text(encoding="utf-8")
            self.assertNotIn("9000000001", written)
            self.assertIn("print(1)", written)


class TestRecordLevelRelease(unittest.TestCase):
    """The de-identified record file is the only per-person file in the bundle."""

    @staticmethod
    def make_queries(n_common=40, n_rare=3):
        rows = [{"ProgramKey": "computer science", "Cohort": "W70", "GPA": 3.6,
                 "Seniority": "unspecified", "HasSurvey": False,
                 "ObservedFamily": "software engineer"} for _ in range(n_common)]
        # A programme, cohort and seniority combination held by too few people to release.
        rows += [{"ProgramKey": "network technology", "Cohort": "W69", "GPA": 2.4,
                  "Seniority": "lead", "HasSurvey": True,
                  "ObservedFamily": "software engineer"} for _ in range(n_rare)]
        return pd.DataFrame(rows)

    def test_every_equivalence_class_reaches_k(self):
        records, classes, stats = rx.public_record_level(self.make_queries(), rx.Config(), k=5)
        sizes = records.groupby(rx.QI_COLUMNS, observed=True).size()
        self.assertGreaterEqual(int(sizes.min()), 5)
        self.assertEqual(int(classes["records"].min()), int(sizes.min()))
        self.assertEqual(stats["smallest_class"], int(sizes.min()))

    def test_records_below_k_are_dropped_not_generalised_away(self):
        records, _, stats = rx.public_record_level(self.make_queries(40, 3), rx.Config(), k=5)
        # The three rare rows cannot reach k even at the coarsest level, because
        # climbing merges them only with each other: the common rows are already final.
        self.assertEqual(stats["dropped_below_k"], 3)
        self.assertEqual(len(records), 40)
        self.assertNotIn("network technology", set(records["study_program"]))

    @staticmethod
    def make_mixed_seniority(n_common=40, n_rare=5):
        """Rare rows that share everything but seniority, so only that field must go."""
        rows = [{"ProgramKey": "computer science", "Cohort": "W70", "GPA": 3.6,
                 "Seniority": "unspecified", "HasSurvey": False,
                 "ObservedFamily": "software engineer"} for _ in range(n_common)]
        seniorities = ["lead", "senior", "junior", "manager", "principal"]
        rows += [{"ProgramKey": "network technology", "Cohort": "W69", "GPA": 2.4,
                  "Seniority": seniorities[i % len(seniorities)], "HasSurvey": True,
                  "ObservedFamily": "software engineer"} for i in range(n_rare)]
        return pd.DataFrame(rows)

    def test_a_record_climbs_only_one_rung_when_that_is_enough(self):
        records, _, stats = rx.public_record_level(self.make_mixed_seniority(), rx.Config(), k=5)
        self.assertEqual(stats["dropped_below_k"], 0)
        self.assertEqual(len(records), 45)
        rare = records[records["study_program"] == "network technology"]
        # Seniority alone was too specific, so it is dropped; programme and cohort survive.
        self.assertEqual(set(rare["seniority"]), {"any"})
        self.assertEqual(set(rare["cohort"]), {"W69"})
        self.assertEqual(set(rare["generalisation_level"]),
                         {"programme, cohort, GPA band, survey flag"})

    def test_cohort_is_kept_where_the_class_is_large_enough(self):
        records, _, stats = rx.public_record_level(self.make_mixed_seniority(), rx.Config(), k=5)
        self.assertEqual(stats["cohort_retained_rows"], 45)
        self.assertEqual(set(records["cohort"]), {"W70", "W69"})

    def test_identical_rare_rows_need_no_generalisation_at_all(self):
        # Five people sharing every field already form a valid class of k.
        records, _, stats = rx.public_record_level(self.make_queries(40, 5), rx.Config(), k=5)
        self.assertEqual(stats["dropped_below_k"], 0)
        self.assertEqual(set(records["generalisation_level"]),
                         {"programme, cohort, GPA band, seniority, survey flag"})

    def test_no_identifier_exact_gpa_or_pseudonym_survives(self):
        records, _, _ = rx.public_record_level(self.make_queries(), rx.Config(), k=5)
        self.assertEqual(list(records.columns),
                         ["record_id"] + rx.QI_COLUMNS + ["generalisation_level"])
        text = records.to_csv(index=False)
        self.assertNotIn("3.6", text)
        self.assertIsNone(rx.BARE_ID_RE.search(text))
        self.assertFalse(any(rx.PSEUDONYM_RE.search(str(v)) for v in records["record_id"]))

    def test_record_ids_are_a_shuffled_sequence(self):
        records, _, _ = rx.public_record_level(self.make_queries(), rx.Config(), k=5)
        self.assertEqual(list(records["record_id"]),
                         [f"REC-{n:05d}" for n in range(1, len(records) + 1)])

    def test_unclassified_titles_are_released_as_their_own_family(self):
        queries = self.make_queries(n_common=0, n_rare=0)
        queries = pd.DataFrame([{"ProgramKey": "computer science", "Cohort": "W70", "GPA": 3.6,
                                 "Seniority": "unspecified", "HasSurvey": False,
                                 "ObservedFamily": rx.UNSPECIFIED_FAMILY} for _ in range(7)])
        records, _, _ = rx.public_record_level(queries, rx.Config(), k=5)
        self.assertEqual(set(records["role_family"]), {rx.UNSPECIFIED_RELEASE_FAMILY})

    def test_checklist_reports_permission_as_outstanding(self):
        _, _, stats = rx.public_record_level(self.make_queries(), rx.Config(), k=5)
        checklist = rx.release_checklist(stats)
        permission = checklist[checklist["requirement"].str.contains("permission")]
        self.assertEqual(len(permission), 1)
        self.assertEqual(permission.iloc[0]["action"], "outstanding")
        self.assertIn("Exact GPA", set(checklist["requirement"]))

    def test_gpa_banding_handles_missing_and_edges(self):
        self.assertEqual(rx.gpa_band(float("nan"), rx.GPA_BANDS), "unknown")
        self.assertEqual(rx.gpa_band(3.50, rx.GPA_BANDS), ">= 3.50")
        self.assertEqual(rx.gpa_band(2.99, rx.GPA_BANDS), "2.75-2.99")
        self.assertEqual(rx.gpa_band(3.49, rx.GPA_BANDS_COARSE), "< 3.50")


class TestRunIdentity(unittest.TestCase):
    def test_file_fingerprint_detects_content_change(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = __import__("pathlib").Path(tmp) / "data.bin"
            path.write_bytes(b"alpha")
            first = rx.file_fingerprint(path)
            path.write_bytes(b"alphb")
            second = rx.file_fingerprint(path)
            self.assertNotEqual(first["sha256"], second["sha256"])
            self.assertEqual(first["bytes"], second["bytes"])

    def test_hardware_record_states_execution_environment(self):
        record = rx.hardware_record()
        for key in ("machine", "platform", "processor", "cpu_count", "execution", "gpu_available"):
            self.assertIn(key, record)
        self.assertIn(record["execution"], {"local CPU", "local GPU", "Google Colab"})
        self.assertIsInstance(record["gpu_available"], bool)

    def test_configure_output_paths_isolates_runs(self):
        import tempfile

        original = rx.TABLES
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = __import__("pathlib").Path(tmp) / "20260101-000000-abcdef"
                rx.configure_output_paths(run_dir)
                self.assertEqual(rx.TABLES, run_dir / "tables")
                self.assertTrue(rx.TABLES.exists() and rx.FIGURES.exists() and rx.LATEX.exists())
                self.assertEqual(rx.TABLES.parent, run_dir)      # summary lands in the run dir
        finally:
            rx.configure_output_paths(original.parent)


class TestConfigAudit(unittest.TestCase):
    def test_no_sensitive_or_post_outcome_field_is_read_as_a_feature(self):
        cfg = rx.Config()
        readers = [rx.ALUMNI_COLUMNS, rx.SURVEY_COLUMNS, rx.STUDENT_COLUMNS]
        feature_aliases = set()
        for mapping in readers:
            for key, aliases in mapping.items():
                if key in {"title", "status"}:          # target and survey filter, not features
                    continue
                feature_aliases.update(a.lower() for a in aliases)
        for field in list(cfg.sensitive_fields) + ["Industri", "Nama Perusahaan", "Level Jabatan"]:
            self.assertNotIn(field.lower(), feature_aliases, field)

    def test_scores_are_never_labelled_as_probabilities(self):
        source = (rx.ROOT / "run_experiment.py").read_text(encoding="utf-8")
        # The name may appear in prose (the audit table describes the old bug),
        # but never as a column or identifier the runner produces.
        for identifier in ['"RelativeScore"', "'RelativeScore'", '"confidence"', "'confidence'", "probability ="]:
            self.assertNotIn(identifier, source, identifier)


if __name__ == "__main__":
    unittest.main(verbosity=2)
