
#!/usr/bin/env python3
"""
PR Review Comment Classifier & Scoring

Inputs:
  - CSV file with columns: developer, reviewer, comment, codeDiff

Outputs:
  - out/annotated_comments.csv            (original + bucket + score + model_response)
  - out/developer_summary.csv             (who has lowest scores, averages, index)
  - out/reviewer_summary.csv              (who reviews most thoroughly)
  - out/bucket_stats.csv                  (global distribution of buckets and severities)

Usage:
  python pr_review_scoring.py --input data.csv --model gpt-4o-mini --outdir out

Environment:
  - Set OPENAI_API_KEY in your environment.

Notes:
  - If OPENAI_API_KEY is not set, runs in --dry-run mode using simple keyword heuristics.
  - Buckets & severity weights are configurable below.
"""

import os
import sys
import json
import time
import argparse
import math
from typing import Dict, Any, Tuple, Optional

import pandas as pd

# ---------- Configurable Buckets & Weights ----------
BUCKET_WEIGHTS = {
    "Logic/Bug": -5,          # -5 critical crash/data loss) or -3 (minor bug/safety)
    "Performance": -4,
    "Code Structure/Design": -3,
    "Backward compatibility missing": -5,
    "Style/Formatting": -1,
    "Naming": -2,
    "Documentation": -1,
    "Other/Positive": 0
}

# High-impact buckets (used in reviewer thoroughness scoring)
HIGH_IMPACT = {"Logic/Bug", "Performance", "Code Structure/Design", "Backward compatibility missing"}

# ---------- Prompt Template ----------
SYSTEM_PROMPT = """You are a senior code reviewer. You classify PR review comments paired with a related code diff hunk.
Always produce strict JSON with keys: bucket, score, rationale.
- bucket must be one of: [Style/Formatting, Naming, Backward compatibility missing, Documentation, Logic/Bug, Performance, Code Structure/Design, Other/Positive]
- score is a numeric penalty (negative for issues, 0 for Other/Positive) based on:
  Style/Formatting: -1
  Naming: -2
  Backward compatibility missing: -3
  Documentation: -1
  Logic/Bug: -5 (critical crash/data loss) or -3 (minor bug/safety)
  Performance: -4
  Code Structure/Design: -3
  Other/Positive: 0
Keep rationale to one sentence, concise.
"""

USER_PROMPT_TEMPLATE = """PR Review Comment:
{comment}

Code Diff (unified):
{diff}

Return JSON only.
"""

# ---------- Fallback Heuristic Classifier (no API key) ----------
KEYWORD_RULES = [
    ("Backward compatibility missing", ["do not use existing field", "existing field null", "not backward compatible", "handle empty"]),
    ("Logic/Bug", ["null", "npe", "bug", "incorrect", "fix", "off by one", "race", "leak"]),
    ("Performance", ["optimize", "slow", "performance", "complexity", "big-o", "latency"]),
    ("Naming", ["rename", "typo", "spelling", "name better"]),
    ("Style/Formatting", ["format", "indent", "spacing", "lint", "style", "prettier"]),
    ("Documentation", ["doc", "comment", "readme", "javadoc", "kdoc"]),
    ("Code Structure/Design", ["refactor", "duplicate", "duplication", "restructure", "coupling", "cohesion"]),
]

def heuristic_classify(comment: str, code_diff: str):
    text = f"{comment} {code_diff}".lower()
    for bucket, keywords in KEYWORD_RULES:
        if any(k in text for k in keywords):
            score = BUCKET_WEIGHTS[bucket]
            return bucket, score, f"Heuristic matched: {bucket}"
    return "Other/Positive", 0, "Heuristic default"

# ---------- OpenAI API Wrapper ----------
def load_openai_client():
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        # Modern OpenAI Python SDK
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=api_key)
        return client
    except Exception as e:
        print(f"[warn] Could not initialize OpenAI client: {e}")
        return None

def call_openai_classify(client, model: str, comment: str, code_diff: str, max_retries: int = 3):
    """
    Calls Chat Completions with response_format JSON to get {bucket, score, rationale}.
    On failure, falls back to heuristic classifier.
    """
    prompt_user = USER_PROMPT_TEMPLATE.format(comment=comment.strip(), diff=(code_diff or "").strip())

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_user},
                ],
            )
            content = resp.choices[0].message.content
            data = json.loads(content)
            bucket = str(data.get("bucket", "Other/Positive")).strip()
            score = int(float(data.get("score", 0)))
            rationale = str(data.get("rationale", "")).strip()

            # Normalize bucket, clamp score to our weights if needed
            if bucket not in BUCKET_WEIGHTS:
                bucket = "Other/Positive"
            if bucket == "Logic/Bug":
                if score <= -4:
                    score = -5
                elif score > -3:
                    score = -3
            if bucket != "Logic/Bug":
                score = max(score, BUCKET_WEIGHTS[bucket])
                score = min(score, 0)

            return bucket, score, rationale or "OK"
        except Exception as e:
            wait = 2 ** (attempt - 1)
            print(f"[warn] OpenAI call failed (attempt {attempt}/{max_retries}): {e}. Retrying in {wait}s...", flush=True)
            time.sleep(wait)

    # Fallback
    return heuristic_classify(comment, code_diff)

# ---------- Aggregation Metrics ----------
def summarize_developers(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("developer").agg(
        comments=("comment", "count"),
        meaningful_comments=("score", lambda s: (s < 0).sum()),
        total_penalty=("score", "sum"),
        avg_penalty_per_comment=("score", "mean"),
        avg_penalty_meaningful=("score", lambda s: s[s<0].mean() if (s<0).any() else 0),
    ).reset_index()

    grouped["cleanliness_index"] = (100 + (grouped["avg_penalty_per_comment"] * 10)).clip(lower=0, upper=100)
    grouped["rank_by_cleanliness"] = grouped["avg_penalty_per_comment"].rank(ascending=False, method="min")
    return grouped.sort_values(["rank_by_cleanliness", "cleanliness_index"], ascending=[True, False])

def summarize_reviewers(df: pd.DataFrame) -> pd.DataFrame:
    def diversity(series):
        return series.nunique()

    agg = df.groupby("reviewer").agg(
        comments=("comment", "count"),
        meaningful_comments=("score", lambda s: (s < 0).sum()),
        avg_severity=("score", lambda s: (-s[s<0]).mean() if (s<0).any() else 0.0),
        high_impact_rate=("bucket", lambda b: (b.isin(list({"Logic/Bug","Performance","Code Structure/Design","Tests Missing"}))).mean() if len(b)>0 else 0.0),
        bucket_diversity=("bucket", diversity),
    ).reset_index()

    agg["meaningful_rate"] = agg["meaningful_comments"] / agg["comments"].replace(0, 1)
    max_div = max(1, agg["bucket_diversity"].max())
    agg["bucket_diversity_norm"] = agg["bucket_diversity"] / max_div

    agg["thoroughness_score"] = (
        0.40 * agg["avg_severity"] +
        0.30 * agg["meaningful_rate"] +
        0.20 * agg["high_impact_rate"] +
        0.10 * agg["bucket_diversity_norm"]
    ) * 100

    agg["rank_by_thoroughness"] = agg["thoroughness_score"].rank(ascending=False, method="min")
    return agg.sort_values(["rank_by_thoroughness", "thoroughness_score"], ascending=[True, False])

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Classify PR review comments into buckets and compute scores.")
    parser.add_argument("--input", required=True, help="Path to CSV with columns: developer, reviewer, comment, codeDiff")
    parser.add_argument("--outdir", default="out", help="Directory to write outputs")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model (e.g., gpt-4o, gpt-4o-mini)")
    parser.add_argument("--dry-run", action="store_true", help="Use heuristic classifier instead of API (or auto if no OPENAI_API_KEY)")
    parser.add_argument("--limit", type=int, default=0, help="Optional: limit number of rows for a quick run")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.input)

    required_cols = {"developer", "reviewer", "comment", "codeDiff"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"[error] Missing required columns: {missing}")
        sys.exit(1)

    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    client = None if args.dry_run else load_openai_client()
    use_api = client is not None and not args.dry_run
    if not use_api:
        print("[info] Using heuristic classifier (no API key or --dry-run).")

    buckets, scores, rationales = [], [], []
    for i, row in df.iterrows():
        comment = str(row["comment"])
        diff = str(row.get("codeDiff", "") or "")
        if use_api:
            bucket, score, rationale = call_openai_classify(client, args.model, comment, diff)
        else:
            bucket, score, rationale = heuristic_classify(comment, diff)
        buckets.append(bucket)
        scores.append(score)
        rationales.append(rationale)

        if (i+1) % 25 == 0:
            print(f"[progress] Classified {i+1} rows...")

    df["bucket"] = buckets
    df["score"] = scores
    df["rationale"] = rationales

    annotated_path = os.path.join(args.outdir, "annotated_comments.csv")
    df.to_csv(annotated_path, index=False)

    dev_summary = summarize_developers(df)
    rev_summary = summarize_reviewers(df)

    dev_path = os.path.join(args.outdir, "developer_summary.csv")
    rev_path = os.path.join(args.outdir, "reviewer_summary.csv")
    bucket_stats_path = os.path.join(args.outdir, "bucket_stats.csv")

    dev_summary.to_csv(dev_path, index=False)
    rev_summary.to_csv(rev_path, index=False)

    bucket_stats = df.groupby("bucket").agg(
        count=("bucket", "count"),
        avg_score=("score", "mean")
    ).reset_index().sort_values("count", ascending=False)
    bucket_stats.to_csv(bucket_stats_path, index=False)

    print(f"\n[done] Wrote:\n  - {annotated_path}\n  - {dev_path}\n  - {rev_path}\n  - {bucket_stats_path}")
    if len(dev_summary) > 0:
        best = dev_summary.iloc[0]
        print(f"\n[highlight] Cleanest developer by avg_penalty_per_comment: {best['developer']} "
              f"(avg_penalty={best['avg_penalty_per_comment']:.2f}, comments={int(best['comments'])}, "
              f"cleanliness_index={best['cleanliness_index']:.1f})")
    if len(rev_summary) > 0:
        top = rev_summary.iloc[0]
        print(f"[highlight] Most thorough reviewer: {top['reviewer']} "
              f"(thoroughness_score={top['thoroughness_score']:.1f}, comments={int(top['comments'])})")

if __name__ == "__main__":
    main()
