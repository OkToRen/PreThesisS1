#!/usr/bin/env python3
"""
Program-level structure and cohort drift in first-job role families.

Implements the analysis planned in Chapter III of the thesis proposal:

  RQ1  association between study program and first-job role family
  RQ2  drift of role-family distributions between graduation cohorts, per program
  RQ3  accuracy of a program-based ranker under chronological vs random evaluation
  RQ4  the same three analyses at several label granularities
       (role family; optional raw title; optional coarse groups)

Only numpy and pandas are required.

Input: one CSV row per alumnus with at least a role-family column, a study-program
column and a graduation-cohort column. Values "any", "suppressed", "unspecified"
and empty cells are treated as missing (this matches the k-anonymised public release).

Usage
-----
  python program_cohort_analysis.py --input alumni.csv \
      --family-col role_family --program-col study_program --cohort-col cohort \
      [--title-col job_title] [--coarse-map family_to_group.csv] \
      [--cohort-order W69,W70,W72] [--min-cell 20] [--perms 5000] [--boot 1000] \
      [--random-repeats 100] [--seed 42] [--outdir out]

  python program_cohort_analysis.py --selftest      # checks the code on synthetic data
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = {"", "any", "suppressed", "unspecified", "nan", "none", "<na>"}


# --------------------------------------------------------------------------- utils
def clean_col(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip()
    bad = t.isna() | t.str.lower().isin(MISSING)
    return t.mask(bad)


def holm(p) -> np.ndarray:
    """Holm step-down adjustment; NaN entries are ignored."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    vals = p[ok]
    m = len(vals)
    if m == 0:
        return out
    order = np.argsort(vals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * vals[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out


def perm_p(obs: float, null: np.ndarray) -> float:
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def entropy_rows(P: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(P > 0, P * np.log2(P), 0.0)
    return -t.sum(axis=-1)


def jsd_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence in bits (0..1), along the last axis."""
    M = 0.5 * (P + Q)
    return np.clip(entropy_rows(M) - 0.5 * entropy_rows(P) - 0.5 * entropy_rows(Q), 0.0, 1.0)


def jsd_counts(a: np.ndarray, b: np.ndarray) -> float:
    return float(jsd_rows(a / a.sum(), b / b.sum()))


def norm_entropy(counts: np.ndarray, K: int) -> float:
    p = counts / counts.sum()
    return float(entropy_rows(p) / np.log2(K)) if K > 1 else 0.0


# ----------------------------------------------------------- RQ1 association statistics
def assoc_stats(counts: np.ndarray):
    """counts: (b, R, K). Returns bias-corrected Cramer's V (b,), normalized MI (b,),
    and per-program JSD against the all-graduate distribution (b, R)."""
    n = counts.sum(axis=(1, 2))
    rows = counts.sum(axis=2)           # (b, R)
    cols = counts.sum(axis=1)           # (b, K)
    E = rows[:, :, None] * cols[:, None, :] / n[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.where(E > 0, (counts - E) ** 2 / E, 0.0).sum(axis=(1, 2))
    r = (rows > 0).sum(axis=1).astype(float)
    k = (cols > 0).sum(axis=1).astype(float)
    phi2 = chi2 / n
    phi2c = np.maximum(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    denom = np.minimum(kc - 1, rc - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        V = np.where(denom > 0, np.sqrt(phi2c / denom), 0.0)
    pij = counts / n[:, None, None]
    pi = rows / n[:, None]
    pj = cols / n[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = pij / (pi[:, :, None] * pj[:, None, :])
        mi = np.where(pij > 0, pij * np.log2(ratio), 0.0).sum(axis=(1, 2))
    hp, hf = entropy_rows(pi), entropy_rows(pj)
    with np.errstate(divide="ignore", invalid="ignore"):
        nmi = np.where(hp * hf > 0, mi / np.sqrt(hp * hf), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Pr = np.where(rows[:, :, None] > 0, counts / rows[:, :, None], 0.0)
    Q = (cols / n[:, None])[:, None, :]
    jsd = jsd_rows(Pr, Q)
    jsd = np.where(rows > 0, jsd, np.nan)
    return V, nmi, jsd


def to_counts(prog: np.ndarray, fam: np.ndarray, R: int, K: int) -> np.ndarray:
    return np.bincount(prog * K + fam, minlength=R * K).reshape(1, R, K).astype(float)


def rq1(df, fam_col, prog_col, min_cell, B, boot, rng, outdir):
    d = df.dropna(subset=[fam_col, prog_col]).copy()
    fam_codes, fam_names = pd.factorize(d[fam_col], sort=True)
    prog_codes, prog_names = pd.factorize(d[prog_col], sort=True)
    n, R, K = len(d), len(prog_names), len(fam_names)
    if n < 10 or R < 2 or K < 2:
        return {"status": "not enough rows with both program and family"}
    obs = to_counts(prog_codes, fam_codes, R, K)
    V0, nmi0, jsd0 = assoc_stats(obs)
    V0, nmi0, jsd0 = float(V0[0]), float(nmi0[0]), jsd0[0]

    Vn, Nn = np.empty(B), np.empty(B)
    Jn = np.empty((B, R))
    chunk = max(1, int(2e7 // (R * K)))
    done = 0
    while done < B:
        b = min(chunk, B - done)
        perm = np.stack([rng.permutation(prog_codes) for _ in range(b)])
        idx = (perm * K + fam_codes[None, :] + (np.arange(b) * R * K)[:, None]).ravel()
        cts = np.bincount(idx, minlength=b * R * K).reshape(b, R, K).astype(float)
        v, nm, js = assoc_stats(cts)
        Vn[done:done + b], Nn[done:done + b], Jn[done:done + b] = v, nm, js
        done += b

    # bootstrap interval for V
    Vb = np.empty(boot)
    for i in range(boot):
        s = rng.integers(0, n, n)
        Vb[i] = assoc_stats(to_counts(prog_codes[s], fam_codes[s], R, K))[0][0]
    vlo, vhi = np.percentile(Vb, [2.5, 97.5])

    overall = pd.DataFrame([{
        "n": n, "programs": R, "categories": K,
        "cramers_v_bias_corrected": V0, "v_ci_low": vlo, "v_ci_high": vhi,
        "v_null_mean": Vn.mean(), "v_perm_p": perm_p(V0, Vn),
        "nmi": nmi0, "nmi_null_mean": Nn.mean(), "nmi_perm_p": perm_p(nmi0, Nn),
    }])
    overall.to_csv(outdir / "rq1_overall.csv", index=False)

    rows_n = obs[0].sum(axis=1)
    p_raw = np.full(R, np.nan)
    recs = []
    for j, name in enumerate(prog_names):
        c = obs[0][j]
        eligible = rows_n[j] >= min_cell
        p_raw[j] = perm_p(jsd0[j], Jn[:, j]) if eligible else np.nan
        recs.append({
            "program": name, "n": int(rows_n[j]), "tested": bool(eligible),
            "jsd_vs_all": jsd0[j], "jsd_null_mean": float(Jn[:, j].mean()),
            "jsd_excess": jsd0[j] - float(Jn[:, j].mean()),
            "perm_p": p_raw[j],
            "normalized_entropy": norm_entropy(c, K),
            "top_family": fam_names[int(c.argmax())],
            "top_family_share": float(c.max() / c.sum()),
        })
    prog = pd.DataFrame(recs)
    prog["p_holm"] = holm(p_raw)
    prog.to_csv(outdir / "rq1_programs.csv", index=False)

    share_all = obs[0].sum(axis=0) / n
    lift = []
    for j, name in enumerate(prog_names):
        for k in range(K):
            if obs[0][j, k] > 0:
                share = obs[0][j, k] / rows_n[j]
                lift.append({"program": name, "family": fam_names[k], "count": int(obs[0][j, k]),
                             "program_share": share, "overall_share": share_all[k],
                             "lift": share / share_all[k]})
    pd.DataFrame(lift).sort_values(["program", "lift"], ascending=[True, False]).to_csv(
        outdir / "rq1_lift.csv", index=False)
    return {"status": "ok", **overall.iloc[0].to_dict()}


# ------------------------------------------------------------------------- RQ2 drift
def pair_test(xa, xb, K, B, boot, rng):
    ca = np.bincount(xa, minlength=K).astype(float)
    cb = np.bincount(xb, minlength=K).astype(float)
    obs = jsd_counts(ca, cb)
    pool = np.concatenate([xa, xb])
    na = len(xa)
    null = np.empty(B)
    for i in range(B):
        s = rng.permutation(pool)
        null[i] = jsd_counts(np.bincount(s[:na], minlength=K).astype(float),
                             np.bincount(s[na:], minlength=K).astype(float))
    bs = np.empty(boot)
    for i in range(boot):
        a = xa[rng.integers(0, na, na)]
        b = xb[rng.integers(0, len(xb), len(xb))]
        bs[i] = jsd_counts(np.bincount(a, minlength=K).astype(float),
                           np.bincount(b, minlength=K).astype(float))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return obs, null, lo, hi


def rq2(df, fam_col, prog_col, coh_col, cohorts, min_cell, B, boot, rng, outdir):
    d = df.dropna(subset=[fam_col, prog_col, coh_col]).copy()
    d = d[d[coh_col].isin(cohorts)]
    fam_codes, fam_names = pd.factorize(d[fam_col], sort=True)
    d["_f"] = fam_codes
    K = len(fam_names)
    if len(d) < 10 or len(cohorts) < 2:
        return {"status": "not enough rows with program, family and cohort"}
    # cell counts
    cells = pd.crosstab(d[prog_col], d[coh_col]).reindex(columns=cohorts, fill_value=0)
    cells.to_csv(outdir / "data_cell_counts.csv")

    recs = []
    eligible_sets = {}
    for prog, g in d.groupby(prog_col):
        groups = {c: g.loc[g[coh_col] == c, "_f"].to_numpy() for c in cohorts}
        for a, b in itertools.combinations(cohorts, 2):
            xa, xb = groups[a], groups[b]
            ok = len(xa) >= min_cell and len(xb) >= min_cell
            rec = {"program": prog, "cohort_a": a, "cohort_b": b, "n_a": len(xa), "n_b": len(xb),
                   "tested": ok}
            if len(xa) > 0 and len(xb) > 0:
                if ok:
                    obs, null, lo, hi = pair_test(xa, xb, K, B, boot, rng)
                    rec.update(jsd=obs, jsd_null_mean=float(null.mean()), jsd_excess=obs - float(null.mean()),
                               ci_low=lo, ci_high=hi, perm_p=perm_p(obs, null))
                    eligible_sets.setdefault(prog, []).append((a, b))
                else:
                    ca = np.bincount(xa, minlength=K).astype(float)
                    cb = np.bincount(xb, minlength=K).astype(float)
                    rec.update(jsd=jsd_counts(ca, cb))
            recs.append(rec)
    pairs = pd.DataFrame(recs)
    if "perm_p" not in pairs:
        pairs["perm_p"] = np.nan
    pairs["p_holm"] = holm(pairs["perm_p"].to_numpy())
    pairs.to_csv(outdir / "rq2_pairs.csv", index=False)

    # overall stratified test: permute cohort labels within program
    stat_parts = []
    for prog, prs in eligible_sets.items():
        g = d[d[prog_col] == prog]
        stat_parts.append((prog, prs, g[coh_col].to_numpy(), g["_f"].to_numpy()))

    def overall_stat(coh_arr_by_prog):
        num, den = 0.0, 0
        for (prog, prs, _, f), coh in zip(stat_parts, coh_arr_by_prog):
            vals = []
            for a, b in prs:
                ca = np.bincount(f[coh == a], minlength=K).astype(float)
                cb = np.bincount(f[coh == b], minlength=K).astype(float)
                vals.append(jsd_counts(ca, cb))
            num += len(f) * float(np.mean(vals))
            den += len(f)
        return num / den

    if stat_parts:
        obs = overall_stat([p[2] for p in stat_parts])
        null = np.array([overall_stat([rng.permutation(p[2]) for p in stat_parts]) for _ in range(B)])
        overall = pd.DataFrame([{"programs_tested": len(stat_parts), "weighted_mean_jsd": obs,
                                 "null_mean": float(null.mean()), "excess": obs - float(null.mean()),
                                 "perm_p": perm_p(obs, null)}])
    else:
        overall = pd.DataFrame([{"programs_tested": 0, "weighted_mean_jsd": np.nan, "null_mean": np.nan,
                                 "excess": np.nan, "perm_p": np.nan}])
    overall.to_csv(outdir / "rq2_overall.csv", index=False)

    # pooled share change, first vs last cohort, percentage points
    first, last = cohorts[0], cohorts[-1]
    sa = d[d[coh_col] == first]["_f"].value_counts(normalize=True)
    sb = d[d[coh_col] == last]["_f"].value_counts(normalize=True)
    chg = pd.DataFrame({"family": fam_names, f"share_{first}": [sa.get(i, 0.0) for i in range(K)],
                        f"share_{last}": [sb.get(i, 0.0) for i in range(K)]})
    chg["change_pp"] = 100 * (chg[f"share_{last}"] - chg[f"share_{first}"])
    chg.sort_values("change_pp", key=lambda s: s.abs(), ascending=False).to_csv(
        outdir / "rq2_share_change.csv", index=False)
    return {"status": "ok", **overall.iloc[0].to_dict()}


# ------------------------------------------------------------ RQ3 program-based ranker
def build_ranker(train_fam: pd.Series, train_prog: pd.Series):
    cand = sorted(train_fam.unique())
    g = train_fam.value_counts().to_dict()
    glob_order = sorted(cand, key=lambda l: (-g[l], l))
    glob_rank = {l: i + 1 for i, l in enumerate(glob_order)}
    per_prog = {}
    tp = pd.DataFrame({"f": train_fam.to_numpy(), "p": train_prog.to_numpy()}).dropna(subset=["p"])
    for p, grp in tp.groupby("p"):
        c = grp["f"].value_counts().to_dict()
        order = sorted(cand, key=lambda l: (-c.get(l, 0), -g[l], l))
        per_prog[p] = {l: i + 1 for i, l in enumerate(order)}
    return cand, glob_rank, per_prog


def eval_ranks(test_fam, test_prog, cand, glob_rank, per_prog, rng, seeds=20):
    K = len(cand)
    cset = set(cand)
    rk_prog, rk_glob = [], []
    for f, p in zip(test_fam, test_prog):
        if f not in cset:
            rk_prog.append(np.inf)
            rk_glob.append(np.inf)
            continue
        table = per_prog.get(p) if isinstance(p, str) else None
        rk_prog.append((table or glob_rank)[f])
        rk_glob.append(glob_rank[f])
    seen = np.array([f in cset for f in test_fam])
    # random ranking: expected over `seeds` draws, uniform rank among candidates
    rk_rand = np.where(seen[None, :], rng.integers(1, K + 1, (seeds, len(test_fam))), np.inf)
    return np.array(rk_prog), np.array(rk_glob), rk_rand, seen


def metrics_from_ranks(r: np.ndarray) -> dict:
    hit = (r <= 5).astype(float)
    ndcg = np.where(r <= 5, 1.0 / np.log2(np.where(np.isfinite(r), r, 2) + 1), 0.0)
    rr = np.where(np.isfinite(r), 1.0 / np.where(np.isfinite(r), r, 1), 0.0)
    return {"hit5": hit, "ndcg5": ndcg, "mrr": rr}


def boot_ci(x: np.ndarray, boot, rng):
    n = len(x)
    m = np.array([x[rng.integers(0, n, n)].mean() for _ in range(boot)])
    return np.percentile(m, [2.5, 97.5])


def rq3(df, fam_col, prog_col, coh_col, cohorts, boot, repeats, rng, outdir):
    d = df.dropna(subset=[fam_col, coh_col]).copy()
    d = d[d[coh_col].isin(cohorts)].reset_index(drop=True)
    if len(cohorts) < 2 or len(d) < 20:
        return {"status": "not enough rows with family and cohort"}
    metric_rows, gap_rows = [], []
    for i in range(1, len(cohorts)):
        train_c, test_c = cohorts[:i], cohorts[i]
        label = f"train {'+'.join(train_c)} -> test {test_c}"
        tr = d[d[coh_col].isin(train_c)]
        te = d[d[coh_col] == test_c]
        if len(tr) == 0 or len(te) == 0:
            continue
        cand, gr, pp = build_ranker(tr[fam_col], tr[prog_col])
        rk, rg, rr, seen = eval_ranks(te[fam_col].tolist(), te[prog_col].tolist(), cand, gr, pp, rng)
        chrono_scores = {}
        for name, ranks in (("program_ranker", rk), ("global_popularity", rg)):
            for mname, v in metrics_from_ranks(ranks).items():
                lo, hi = boot_ci(v, boot, rng)
                metric_rows.append({"scheme": "chronological", "split": label, "method": name,
                                    "metric": mname, "value": v.mean(), "ci_low": lo, "ci_high": hi,
                                    "n_test": len(te), "coverage": seen.mean()})
                if name == "program_ranker":
                    chrono_scores[mname] = v.mean()
        for mname in ("hit5", "ndcg5", "mrr"):
            vals = np.mean([metrics_from_ranks(r)[mname].mean() for r in rr])
            metric_rows.append({"scheme": "chronological", "split": label, "method": "random_ranking",
                                "metric": mname, "value": vals, "ci_low": np.nan, "ci_high": np.nan,
                                "n_test": len(te), "coverage": seen.mean()})
        # random evaluation: same pool, same test size, repeated
        pool = d[d[coh_col].isin(list(train_c) + [test_c])].reset_index(drop=True)
        nte = len(te)
        rand_scores = {m: [] for m in ("hit5", "ndcg5", "mrr")}
        cov = []
        for _ in range(repeats):
            idx = rng.permutation(len(pool))
            te_i, tr_i = idx[:nte], idx[nte:]
            tr2, te2 = pool.iloc[tr_i], pool.iloc[te_i]
            cand2, gr2, pp2 = build_ranker(tr2[fam_col], tr2[prog_col])
            rk2, _, _, seen2 = eval_ranks(te2[fam_col].tolist(), te2[prog_col].tolist(), cand2, gr2, pp2,
                                          rng, seeds=1)
            cov.append(seen2.mean())
            for mname, v in metrics_from_ranks(rk2).items():
                rand_scores[mname].append(v.mean())
        for mname, arr in rand_scores.items():
            arr = np.array(arr)
            lo, hi = np.percentile(arr, [2.5, 97.5])
            metric_rows.append({"scheme": "random", "split": label, "method": "program_ranker",
                                "metric": mname, "value": arr.mean(), "ci_low": lo, "ci_high": hi,
                                "n_test": nte, "coverage": float(np.mean(cov))})
            gap_rows.append({"split": label, "metric": mname, "random_score": arr.mean(),
                             "chronological_score": chrono_scores[mname],
                             "drift_cost": arr.mean() - chrono_scores[mname],
                             "random_split_interval_low": lo - chrono_scores[mname],
                             "random_split_interval_high": hi - chrono_scores[mname]})
    pd.DataFrame(metric_rows).to_csv(outdir / "rq3_metrics.csv", index=False)
    gap = pd.DataFrame(gap_rows)
    gap.to_csv(outdir / "rq3_drift_cost.csv", index=False)
    return {"status": "ok", "drift_cost_ndcg5": gap[gap.metric == "ndcg5"]["drift_cost"].tolist()}


# ----------------------------------------------------------------------- driver
def run_level(df, level, fam_col, prog_col, coh_col, cohorts, args, outroot):
    outdir = Path(outroot) / level
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n_fam = df[fam_col].notna().sum()
    cover = pd.DataFrame([{
        "level": level, "rows": len(df), "rows_with_label": int(n_fam),
        "rows_with_program": int(df[prog_col].notna().sum()),
        "rows_with_cohort": int(df[coh_col].notna().sum()),
        "rows_with_all_three": int(df[[fam_col, prog_col, coh_col]].notna().all(axis=1).sum()),
        "categories": int(df[fam_col].nunique()),
        "share_singletons": float((df[fam_col].value_counts() == 1).mean()) if n_fam else np.nan,
    }])
    cover.to_csv(outdir / "data_coverage.csv", index=False)
    res = {"level": level, "coverage": cover.iloc[0].to_dict()}
    res["rq1"] = rq1(df, fam_col, prog_col, args.min_cell, args.perms, args.boot, rng, outdir)
    res["rq2"] = rq2(df, fam_col, prog_col, coh_col, cohorts, args.min_cell, args.perms, args.boot, rng, outdir)
    res["rq3"] = rq3(df, fam_col, prog_col, coh_col, cohorts, args.boot, args.random_repeats, rng, outdir)
    return res


def prepare(df, args):
    df = df.copy()
    df["_family"] = clean_col(df[args.family_col])
    df["_program"] = clean_col(df[args.program_col])
    df["_cohort"] = clean_col(df[args.cohort_col])
    levels = [("family", "_family")]
    if args.title_col:
        df["_title"] = clean_col(df[args.title_col])
        levels.append(("raw_title", "_title"))
    if args.coarse_map:
        m = pd.read_csv(args.coarse_map)
        mapping = dict(zip(m.iloc[:, 0].astype(str).str.strip(), m.iloc[:, 1].astype(str).str.strip()))
        df["_coarse"] = df["_family"].map(mapping)
        levels.append(("coarse_groups", "_coarse"))
    if args.cohort_order:
        cohorts = [c.strip() for c in args.cohort_order.split(",")]
    else:
        cohorts = sorted(df["_cohort"].dropna().unique())
    return df, levels, cohorts


def write_summary(results, outroot, cohorts, args):
    L = [f"# Program-level structure and cohort drift: summary\n",
         f"Cohort order: {', '.join(cohorts)}. Minimum cell size {args.min_cell}. "
         f"Permutations {args.perms}, bootstrap {args.boot}, random-split repeats {args.random_repeats}, "
         f"seed {args.seed}.\n"]
    for r in results:
        L.append(f"\n## Level: {r['level']}\n")
        c = r["coverage"]
        L.append(f"- Rows {c['rows']}, with label {c['rows_with_label']}, with program {c['rows_with_program']}, "
                 f"with cohort {c['rows_with_cohort']}, with all three {c['rows_with_all_three']}; "
                 f"{c['categories']} categories.")
        q1 = r["rq1"]
        if q1.get("status") == "ok":
            L.append(f"- RQ1: Cramer's V (bias-corrected) {q1['cramers_v_bias_corrected']:.3f} "
                     f"(95% CI {q1['v_ci_low']:.3f} to {q1['v_ci_high']:.3f}; permutation-null mean "
                     f"{q1['v_null_mean']:.3f}), permutation p = {q1['v_perm_p']:.4f}; "
                     f"normalized MI {q1['nmi']:.3f}.")
        else:
            L.append(f"- RQ1: {q1.get('status')}")
        q2 = r["rq2"]
        if q2.get("status") == "ok" and q2.get("programs_tested", 0) > 0:
            L.append(f"- RQ2: size-weighted mean JSD between cohorts {q2['weighted_mean_jsd']:.3f} "
                     f"(null mean {q2['null_mean']:.3f}), permutation p = {q2['perm_p']:.4f}, "
                     f"over {int(q2['programs_tested'])} program(s) with enough graduates.")
        elif q2.get("status") == "ok":
            L.append("- RQ2: no program has the minimum cell size in two cohorts; pair JSD is descriptive only.")
        else:
            L.append(f"- RQ2: {q2.get('status')}")
        q3 = r["rq3"]
        if q3.get("status") == "ok":
            L.append("- RQ3: drift cost (random minus chronological NDCG@5) per split: "
                     + ", ".join(f"{x:+.3f}" for x in q3["drift_cost_ndcg5"]))
        else:
            L.append(f"- RQ3: {q3.get('status')}")
    (Path(outroot) / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return "\n".join(L)


# --------------------------------------------------------------------- self-test
def synthetic(effect: bool, drift: bool, seed=0, n_per=(120, 150, 130), n_prog=6, K=12):
    rng = np.random.default_rng(seed)
    fams = [f"fam{i:02d}" for i in range(K)]
    base = rng.dirichlet(np.ones(K) * 2.0)
    prog_dist = {}
    for p in range(n_prog):
        prog_dist[p] = rng.dirichlet(np.ones(K) * 0.4) * 0.8 + 0.2 * base if effect else base
    rows = []
    cohorts = ["C1", "C2", "C3"]
    for ci, c in enumerate(cohorts):
        for p in range(n_prog):
            dist = prog_dist[p].copy()
            if drift and p == 0 and ci == 2:        # program 0 shifts in the last cohort
                dist = np.roll(dist, 4)
            n = n_per[ci] // n_prog * 1
            n = max(n, 25)
            for f in rng.choice(K, size=n, p=dist):
                rows.append({"role_family": fams[f], "study_program": f"prog{p}", "cohort": c})
    return pd.DataFrame(rows)


def selftest():
    import tempfile
    ns = argparse.Namespace(min_cell=20, perms=1000, boot=200, random_repeats=30, seed=42,
                            family_col="role_family", program_col="study_program", cohort_col="cohort",
                            title_col=None, coarse_map=None, cohort_order=None)
    ok = True
    with tempfile.TemporaryDirectory() as td:
        res, tabs = {}, {}
        for name, eff, dr in (("effect_and_drift", True, True), ("effect_no_drift", True, False),
                              ("null", False, False)):
            df, levels, cohorts = prepare(synthetic(eff, dr, n_per=(360, 450, 390)), ns)
            res[name] = run_level(df, "family", "_family", "_program", "_cohort", cohorts, ns, Path(td) / name)
            base = Path(td) / name / "family"
            tabs[name] = {"pairs": pd.read_csv(base / "rq2_pairs.csv"),
                          "metrics": pd.read_csv(base / "rq3_metrics.csv")}

        def chrono(name, method):
            m = tabs[name]["metrics"]
            m = m[(m.scheme == "chronological") & (m.method == method) & (m.metric == "ndcg5")]
            return float(m["value"].mean())

        a, b, c = res["effect_and_drift"], res["effect_no_drift"], res["null"]
        pa = tabs["effect_and_drift"]["pairs"]
        # leakage guard: a test label never seen in training must score zero, not be added to the catalogue
        cand, gr, pp = build_ranker(pd.Series(["a", "a", "b"]), pd.Series(["p1", "p1", "p2"]))
        rk, _, _, seen = eval_ranks(["c"], ["p1"], cand, gr, pp, np.random.default_rng(0), seeds=1)
        checks = [
            ("RQ1 detects the program effect", a["rq1"]["v_perm_p"] < 0.01 and b["rq1"]["v_perm_p"] < 0.01),
            ("RQ1 finds nothing in the null data", c["rq1"]["v_perm_p"] > 0.05),
            ("RQ2 overall test flags injected drift", a["rq2"]["perm_p"] < 0.05),
            ("RQ2 overall test is quiet without drift", b["rq2"]["perm_p"] > 0.05 and c["rq2"]["perm_p"] > 0.05),
            ("RQ2 pair test finds the drifting program (prog0, C2 vs C3)",
             float(pa[(pa.program == "prog0") & (pa.cohort_a == "C2") & (pa.cohort_b == "C3")]["perm_p"].iloc[0]) < 0.05),
            ("RQ3 program ranker beats global popularity when programs differ",
             chrono("effect_no_drift", "program_ranker") - chrono("effect_no_drift", "global_popularity") > 0.02),
            ("RQ3 program ranker has no real edge in the null data",
             abs(chrono("null", "program_ranker") - chrono("null", "global_popularity")) < 0.03),
            ("Evaluation never adds an unseen test label to the candidate list", (not seen[0]) and np.isinf(rk[0])),
        ]
        for label, passed in checks:
            print(("PASS  " if passed else "FAIL  ") + label)
            ok &= bool(passed)
        print("\nKey values (synthetic data, so only the pattern matters):")
        for name in res:
            r = res[name]
            print(f"  {name:18s} V={r['rq1']['cramers_v_bias_corrected']:.3f} p={r['rq1']['v_perm_p']:.4f} | "
                  f"RQ2 overall p={r['rq2']['perm_p']:.4f} | drift cost NDCG@5={np.round(r['rq3']['drift_cost_ndcg5'], 3)}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input")
    ap.add_argument("--family-col", default="role_family")
    ap.add_argument("--program-col", default="study_program")
    ap.add_argument("--cohort-col", default="cohort")
    ap.add_argument("--title-col", default=None, help="optional raw job-title column (granularity level 2)")
    ap.add_argument("--coarse-map", default=None, help="optional CSV: role_family,group (granularity level 3)")
    ap.add_argument("--cohort-order", default=None, help="comma-separated, earliest first (default: sorted)")
    ap.add_argument("--min-cell", type=int, default=20)
    ap.add_argument("--perms", type=int, default=5000)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--random-repeats", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="program_cohort_results")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.input:
        ap.error("--input is required (or use --selftest)")
    df = pd.read_csv(args.input)
    df, levels, cohorts = prepare(df, args)
    results = []
    for name, col in levels:
        print(f"running level: {name}", flush=True)
        results.append(run_level(df, name, col, "_program", "_cohort", cohorts, args, args.outdir))
    print(write_summary(results, args.outdir, cohorts, args))
    Path(args.outdir, "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
