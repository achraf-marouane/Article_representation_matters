#!/usr/bin/env python3
"""
build_dataset.py — Construct the refactoring detection dataset.

Pipeline:
  1. Mine function-level before/after code pairs from 24 Python repositories
  2. Compute 5 binary quality dimensions per pair:
       D1: Cyclomatic Complexity decrease
       D2: Lines of Code decrease
       D3: Nesting Depth decrease
       D4: Maintainability Index increase (>1 point)
       D5: Refactor Intent (24-keyword regex on commit message)
  3. Label: y=1 if >=3 dimensions improve AND 0 dimensions regress
  4. Stratified sample to 6,000 pairs (maintaining per-repo positive rate)

Outputs:
  - dim_data.pkl : All mined pairs with per-dimension metric values (intermediate)
  - dataset.csv  : Final 6,000-pair dataset used in experiments

Usage:
    python build_dataset.py

Dependencies:
    pip install pydriller radon pandas
"""

import ast, csv, hashlib, os, pickle, random, re, sys, time
from collections import Counter, defaultdict

import pandas as pd

try:
    from pydriller import Repository
    import radon.complexity as radon_cc
    from radon.metrics import mi_visit
except ImportError:
    print("Install dependencies: pip install pydriller radon pandas")
    sys.exit(1)

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════
REPOS = [
    "https://github.com/pytest-dev/pytest",
    "https://github.com/psf/requests",
    "https://github.com/pallets/flask",
    "https://github.com/pallets/click",
    "https://github.com/django/django",
    "https://github.com/psf/black",
    "https://github.com/pyca/cryptography",
    "https://github.com/encode/httpx",
    "https://github.com/pallets/werkzeug",
    "https://github.com/aio-libs/aiohttp",
    "https://github.com/pallets/jinja",
    "https://github.com/encode/starlette",
    "https://github.com/tiangolo/fastapi",
    "https://github.com/python-poetry/poetry",
    "https://github.com/pydantic/pydantic",
    "https://github.com/scrapy/scrapy",
    "https://github.com/tornadoweb/tornado",
    "https://github.com/paramiko/paramiko",
    "https://github.com/celery/celery",
    "https://github.com/sqlalchemy/sqlalchemy",
    "https://github.com/mitmproxy/mitmproxy",
    "https://github.com/encode/uvicorn",
    "https://github.com/python-attrs/attrs",
    "https://github.com/marshmallow-code/marshmallow",
]

MAX_PER_REPO = 5000   # safety cap per repo
MIN_LOC = 3           # minimum function size
MAX_LOC = 500         # skip very long functions
MAX_COMMITS = 8000    # per repo
TARGET_SAMPLES = 6000 # final dataset size
SEED = 42

OUT_DIM_PKL = "dim_data.pkl"
OUT_CSV     = "dataset.csv"

# 24-pattern refactor-intent regex (AlOmar et al. taxonomy + common SE terms)
REFACTOR_KEYWORDS = re.compile(
    r"\b(refactor|clean[- ]?up|simplif|rename|extract|restructur|reorganiz|"
    r"readabil|improv|tidy|polish|dedup|inline|encapsulat|modular|"
    r"decompos|consolidat|rework|rewrite|streamlin|optimiz|reduc.*complex|"
    r"remov.*(dead|unused))\b|DRY",
    re.IGNORECASE,
)


# ═══════════════════════════════════════════════════════════════════
# METRIC HELPERS
# ═══════════════════════════════════════════════════════════════════
def safe_cc(code: str) -> float:
    """Average cyclomatic complexity via radon."""
    try:
        blocks = radon_cc.cc_visit(code)
        return sum(b.complexity for b in blocks) / max(len(blocks), 1)
    except Exception:
        return 0.0

def safe_mi(code: str) -> float:
    """Maintainability Index via radon."""
    try:
        return mi_visit(code, True)
    except Exception:
        return 0.0

def count_loc(code: str) -> int:
    return len([l for l in code.splitlines() if l.strip()])

def max_nesting(code: str) -> int:
    """Maximum nesting depth (indentation-based, 4-space tabs)."""
    depths = []
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            depths.append(indent)
    if not depths:
        return 0
    base = min(depths)
    return max((d - base) for d in depths) // 4


# ═══════════════════════════════════════════════════════════════════
# FUNCTION EXTRACTION
# ═══════════════════════════════════════════════════════════════════
def extract_functions(source: str) -> dict:
    """Return {func_name: source_code} for top-level and method defs."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    funcs = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            try:
                code = ast.get_source_segment(source, node)
                if code:
                    funcs[node.name] = code
            except Exception:
                pass
    return funcs


# ═══════════════════════════════════════════════════════════════════
# DIMENSION COMPUTATION & LABELING
# ═══════════════════════════════════════════════════════════════════
def has_refactor_intent(msg: str) -> bool:
    """Check if commit message signals refactoring intent."""
    return bool(REFACTOR_KEYWORDS.search(msg or ""))

def quality_improved(cc_b, cc_a, loc_b, loc_a, nd_b, nd_a, mi_b, mi_a) -> bool:
    """True if at least one metric-based dimension improved."""
    return (cc_a < cc_b) or (loc_a < loc_b) or (nd_a < nd_b) or (mi_a > mi_b + 1.0)

def compute_label(cc_b, cc_a, loc_b, loc_a, nd_b, nd_a, mi_b, mi_a, intent):
    """Apply 3-of-5 labeling rule.

    Five binary dimensions:
      D1 (CC):      improve if CC decreases,       regress if CC increases
      D2 (LOC):     improve if LOC decreases,      regress if LOC increases
      D3 (Nesting): improve if nesting decreases,  regress if nesting increases
      D4 (MI):      improve if MI increases >1 pt,  regress if MI decreases >1 pt
      D5 (Intent):  improve if refactor intent detected, never regresses

    Returns: (y, d1, d2, d3, d4, d5, n_regress)
      y = 1  iff  n_improve >= 3  AND  n_regress == 0
    """
    # Improvement flags
    d1_imp = int(cc_a < cc_b)
    d2_imp = int(loc_a < loc_b)
    d3_imp = int(nd_a < nd_b)
    d4_imp = int(mi_a > mi_b + 1.0)
    d5_imp = int(intent)

    # Regression flags (D5 cannot regress — absence of intent is neutral)
    d1_reg = int(cc_a > cc_b)
    d2_reg = int(loc_a > loc_b)
    d3_reg = int(nd_a > nd_b)
    d4_reg = int(mi_a < mi_b - 1.0)

    n_improve = d1_imp + d2_imp + d3_imp + d4_imp + d5_imp
    n_regress = d1_reg + d2_reg + d3_reg + d4_reg
    y = 1 if (n_improve >= 3 and n_regress == 0) else 0

    return y, d1_imp, d2_imp, d3_imp, d4_imp, d5_imp, n_regress


# ═══════════════════════════════════════════════════════════════════
# PHASE 1 — MINE ALL FUNCTION PAIRS
# ═══════════════════════════════════════════════════════════════════
def mine_repo(url: str, seen_hashes: set) -> list:
    """Mine function-level before/after pairs from one repository."""
    repo_name = url.rstrip("/").split("/")[-1]
    rows = []
    commit_count = 0
    t0 = time.time()

    print(f"\n{'='*60}")
    print(f"Mining: {repo_name}")
    print(f"{'='*60}")

    try:
        for commit in Repository(url, only_modifications_with_file_types=[".py"],
                                  num_workers=4).traverse_commits():
            commit_count += 1
            if commit_count > MAX_COMMITS or len(rows) >= MAX_PER_REPO:
                break
            if commit_count % 500 == 0:
                elapsed = time.time() - t0
                print(f"  {repo_name}: {commit_count} commits, "
                      f"{len(rows)} pairs, {elapsed:.0f}s")

            msg = commit.msg or ""
            intent = has_refactor_intent(msg)

            for mod in commit.modified_files:
                if not mod.filename.endswith(".py"):
                    continue
                if mod.source_code is None or mod.source_code_before is None:
                    continue

                try:
                    funcs_before = extract_functions(mod.source_code_before)
                    funcs_after  = extract_functions(mod.source_code)
                except Exception:
                    continue

                for fname in set(funcs_before) & set(funcs_after):
                    cb, ca = funcs_before[fname], funcs_after[fname]
                    if cb.strip() == ca.strip():
                        continue

                    loc_b, loc_a = count_loc(cb), count_loc(ca)
                    if loc_b < MIN_LOC or loc_a < MIN_LOC:
                        continue
                    if loc_b > MAX_LOC or loc_a > MAX_LOC:
                        continue

                    h = hashlib.md5((cb + ca).encode()).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    cc_b, cc_a = round(safe_cc(cb), 2), round(safe_cc(ca), 2)
                    mi_b, mi_a = round(safe_mi(cb), 2), round(safe_mi(ca), 2)
                    nd_b, nd_a = max_nesting(cb), max_nesting(ca)
                    qi = quality_improved(cc_b, cc_a, loc_b, loc_a,
                                          nd_b, nd_a, mi_b, mi_a)
                    y, d1, d2, d3, d4, d5, n_worsen = compute_label(
                        cc_b, cc_a, loc_b, loc_a,
                        nd_b, nd_a, mi_b, mi_a, intent)

                    rows.append({
                        "repo": repo_name,
                        "commit": commit.hash[:12],
                        "file_path": mod.new_path or mod.old_path,
                        "func_name": fname,
                        "code_before": cb,
                        "code_after": ca,
                        "commit_msg": msg[:200],
                        "refactor_intent": int(intent),
                        "quality_improved": int(qi),
                        "cc_before": cc_b,
                        "cc_after": cc_a,
                        "loc_before": loc_b,
                        "loc_after": loc_a,
                        "nesting_before": nd_b,
                        "nesting_after": nd_a,
                        "mi_before": mi_b,
                        "mi_after": mi_a,
                        "d1": d1, "d2": d2, "d3": d3,
                        "d4": d4, "d5": d5,
                        "n_worsen": n_worsen,
                        "y": y,
                    })

    except Exception as e:
        print(f"  ERROR mining {repo_name}: {e}")

    elapsed = time.time() - t0
    pos = sum(1 for r in rows if r["y"] == 1)
    print(f"  {repo_name}: {len(rows)} pairs, {pos} positive "
          f"({100*pos/max(len(rows),1):.1f}%), {elapsed:.0f}s")
    return rows


# ═══════════════════════════════════════════════════════════════════
# PHASE 2 — SAVE INTERMEDIATE DIMENSION DATA
# ═══════════════════════════════════════════════════════════════════
def save_dim_data(all_rows: list, path: str):
    """Save per-dimension binary flags for all mined pairs.

    Columns: valid (always 1 for parseable pairs), n_worsen (regression count),
    d1..d5 (binary improvement flags for dimensions 1-5).
    """
    df = pd.DataFrame(all_rows)
    dim_df = pd.DataFrame({
        "valid": 1,
        "n_worsen": df["n_worsen"],
        "d1": df["d1"],
        "d2": df["d2"],
        "d3": df["d3"],
        "d4": df["d4"],
        "d5": df["d5"],
    })
    dim_df.to_pickle(path)
    print(f"\nSaved dimension data: {path} ({len(dim_df)} rows)")
    print(f"  Fire rates: D1={dim_df['d1'].mean():.1%}, D2={dim_df['d2'].mean():.1%}, "
          f"D3={dim_df['d3'].mean():.1%}, D4={dim_df['d4'].mean():.1%}, D5={dim_df['d5'].mean():.1%}")


# ═══════════════════════════════════════════════════════════════════
# PHASE 3 — STRATIFIED SAMPLING
# ═══════════════════════════════════════════════════════════════════
def stratified_sample(all_rows: list, target: int, seed: int) -> list:
    """Sample `target` pairs maintaining per-repo positive rate.

    All positives are kept (they are ~2.4% of raw data).
    Negatives are downsampled proportionally per repository.
    """
    df = pd.DataFrame(all_rows)
    positives = df[df["y"] == 1]
    negatives = df[df["y"] == 0]
    n_neg_needed = target - len(positives)

    if n_neg_needed <= 0:
        return positives.sample(n=target, random_state=seed).to_dict("records")

    if n_neg_needed >= len(negatives):
        return all_rows

    # Sample negatives proportionally per repo
    neg_sampled = (
        negatives
        .groupby("repo", group_keys=False)
        .apply(lambda g: g.sample(
            n=min(len(g), max(1, round(len(g) / len(negatives) * n_neg_needed))),
            random_state=seed))
    )

    # Adjust to exact count
    if len(neg_sampled) > n_neg_needed:
        neg_sampled = neg_sampled.sample(n=n_neg_needed, random_state=seed)
    elif len(neg_sampled) < n_neg_needed:
        remaining = negatives.drop(neg_sampled.index)
        extra = remaining.sample(n=n_neg_needed - len(neg_sampled),
                                 random_state=seed)
        neg_sampled = pd.concat([neg_sampled, extra])

    result = pd.concat([positives, neg_sampled]).sample(
        frac=1, random_state=seed).reset_index(drop=True)
    return result.to_dict("records")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
def main():
    all_rows = []
    seen = set()

    # Phase 1: Mine all repositories
    for url in REPOS:
        rows = mine_repo(url, seen)
        all_rows.extend(rows)
        pos = sum(1 for r in all_rows if r["y"] == 1)
        print(f"  RUNNING TOTAL: {len(all_rows)} pairs, {pos} positive "
              f"({100*pos/max(len(all_rows),1):.1f}%)")

    total = len(all_rows)
    pos = sum(1 for r in all_rows if r["y"] == 1)
    print(f"\n{'='*60}")
    print(f"RAW MINING COMPLETE: {total} pairs, "
          f"{pos} positive ({100*pos/total:.1f}%)")
    print(f"{'='*60}")

    # Phase 2: Save intermediate dimension data
    save_dim_data(all_rows, OUT_DIM_PKL)

    # Phase 3: Stratified sample to target size
    sampled = stratified_sample(all_rows, TARGET_SAMPLES, SEED)

    # Write final CSV (d1–d5 and n_worsen are saved in dim_data.pkl;
    # the experiment script only needs the columns below)
    csv_fields = [
        "repo", "commit", "file_path", "func_name",
        "code_before", "code_after", "commit_msg",
        "refactor_intent", "quality_improved",
        "cc_before", "cc_after", "loc_before", "loc_after",
        "nesting_before", "nesting_after", "mi_before", "mi_after", "y",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sampled)

    total = len(sampled)
    pos = sum(1 for r in sampled if r["y"] == 1)
    print(f"\nFINAL DATASET: {OUT_CSV}")
    print(f"  Total:    {total}")
    print(f"  Positive: {pos} ({100*pos/total:.1f}%)")
    print(f"  Negative: {total - pos} ({100*(total-pos)/total:.1f}%)")

    repo_counts = Counter(r["repo"] for r in sampled)
    repo_pos = Counter(r["repo"] for r in sampled if r["y"] == 1)
    print(f"\nPer-repo breakdown:")
    for repo, cnt in sorted(repo_counts.items(), key=lambda x: -x[1]):
        p = repo_pos.get(repo, 0)
        print(f"  {repo:20s}: {cnt:5d} total, {p:4d} pos ({100*p/cnt:.1f}%)")


if __name__ == "__main__":
    main()
