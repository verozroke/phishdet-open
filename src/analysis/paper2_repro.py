from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from src.analysis.paper2_ablation import FEATURE_GROUPS
from src.features.mode_a import BRAND_TOKENS, EXTENDED_FEATURES, SUSPICIOUS_TOKENS
from src.models.baselines import TFIDF_PARAMS

FEATURE_DEFS: dict[str, tuple[str, str]] = {
    "url_length": ("int", "Length of the canonical URL in characters."),
    "host_length": ("int", "Length of the host name."),
    "path_length": ("int", "Length of the path component."),
    "query_length": ("int", "Length of the query string (without the question mark)."),
    "n_query_params": ("int", "Number of query parameters: count of '&' plus one; 0 if the query is empty."),
    "n_dots_host": ("int", "Number of dots in the host name."),
    "n_hyphens_host": ("int", "Number of hyphens in the host name."),
    "n_hyphens_registered": ("int", "Number of hyphens in the first label of the registered domain (ICANN section of the Public Suffix List)."),
    "n_digits_host": ("int", "Number of digits in the host name."),
    "digit_letter_ratio_host": ("float", "Digits divided by letters in the host name; if there are no letters, 1 when digits are present and 0 otherwise."),
    "n_subdomain_levels": ("int", "Number of labels to the left of the registered domain; 0 if none."),
    "path_depth": ("int", "Number of '/' characters in the path."),
    "n_pct_encoded": ("int", "Number of '%' characters in the URL."),
    "has_ip": ("binary", "Host is an IPv4 literal or a bracketed IPv6 literal."),
    "has_port": ("binary", "URL contains an explicit non-default port."),
    "has_punycode": ("binary", "Host contains the substring 'xn--'."),
    "has_at_symbol": ("binary", "The authority part of the URL contains '@'."),
    "has_double_slash_path": ("binary", "The path contains '//'."),
    "host_entropy": ("float", "Shannon entropy (bits) of the character distribution of the host name."),
    "path_entropy": ("float", "Shannon entropy (bits) of the character distribution of the path."),
    "url_entropy": ("float", "Shannon entropy (bits) of the character distribution of the whole URL."),
    "host_token_max_len": ("int", "Length of the longest token of the host name."),
    "path_token_max_len": ("int", "Length of the longest token of the path and query."),
    "path_token_mean_len": ("float", "Mean token length of the path and query; 0 if there are no tokens."),
    "n_suspicious_tokens": ("int", "Number of host, path and query tokens that belong to the list of 50 suspicious tokens (whole-token match)."),
    "brand_in_subdomain": ("binary", "A token of the subdomain part belongs to the list of 48 brand names."),
    "brand_in_path": ("binary", "A token of the path or query belongs to the brand list."),
    "brand_in_registered": ("binary", "The first label of the registered domain equals a brand name."),
    "is_homepage": ("binary", "The path is empty or '/' and there is no query string."),
    "tld_length": ("int", "Length of the last label of the host name."),
    "is_platform_hosted": ("binary", "Host is a subdomain of a hosting platform: a private suffix of the Public Suffix List or one of two listed platform domains."),
}

MODEL_PARAMS: tuple[tuple[str, str, str], ...] = (
    ("Decision tree", "A", "scikit-learn DecisionTreeClassifier, default parameters, random_state=42"),
    ("Random forest", "A", "scikit-learn RandomForestClassifier, n_estimators=200, other parameters default, random_state=42"),
    ("Gradient boosting", "A", "scikit-learn GradientBoostingClassifier, default parameters, random_state=42"),
    ("XGBoost", "A", "XGBClassifier, tree_method='hist', eval_metric='logloss', other parameters default, random_state=42"),
    ("LightGBM", "A", "LGBMClassifier, deterministic=True, force_row_wise=True, other parameters default, random_state=42"),
    ("CatBoost", "A", "CatBoostClassifier, default parameters, random_seed=42"),
    ("N-gram LR", "B", "TfidfVectorizer + LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=42); vectorizer fitted on the training part of each split"),
    ("Voting / Voting*", "A+B", "0.5 * P(random forest or CatBoost) + 0.5 * P(n-gram LR)"),
    ("Stacking / Stacking*", "A+B", "LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42) on out-of-fold probabilities of the two branches; inner 3-fold split grouped by registered domain, seed 42"),
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def feed_history(repo: Path) -> dict[str, Any]:
    if not repo.exists():
        return {}
    first = _git(repo, "rev-list", "--max-parents=0", "HEAD").splitlines()[-1]
    return {"repository": "https://github.com/openphish/public_feed",
            "first_commit": first, "first_commit_time": _git(repo, "show", "-s", "--format=%cI", first),
            "last_commit": _git(repo, "rev-parse", "HEAD"),
            "last_commit_time": _git(repo, "show", "-s", "--format=%cI", "HEAD"),
            "commits": int(_git(repo, "rev-list", "--count", "HEAD")),
            "commits_touching_feed": int(_git(repo, "rev-list", "--count", "HEAD", "--", "feed.txt"))}


def collect(root: Path = Path(".")) -> dict[str, Any]:
    man = json.loads((root / "data/corpus/corpus_v2/manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((root / "results/paper2/meta.json").read_text(encoding="utf-8"))
    cc = json.loads((root / "data/interim/benign_cc/corpus_v2/_meta.json").read_text(encoding="utf-8"))
    cfg = man["config"]
    out: dict[str, Any] = {
        "corpus": {"rows": man["rows"], "file_sha256": man["output_sha256"], "content_sha256": man["content_sha256"],
                   "built_at": man["built_at"], "code_version": man["code_version"], "seed": cfg["seed"],
                   "window": [cfg["window_start"], cfg["window_end"]], "manifest_sha256": meta["manifest_sha256"]},
        "inputs_sha256": man["inputs_sha256"],
        "tranco": {"list_id": man["tranco_list_id"], "permalink": f"https://tranco-list.eu/list/{man['tranco_list_id']}",
                   "sha256_top1m": cc["tranco_sha256"], "top_n": cc["tranco_top_n"]},
        "common_crawl": {"crawls": cc["crawls"], "index": "columnar URL index (cc-index-table), subset=warc",
                         "sampler_version": cc["sampler_version"],
                         "platform_sampler_version": cc["platform_sampler_version"]},
        "openphish": feed_history(root / "data/external/openphish_public_feed.git"),
        "psl_snapshot": man["psl_snapshot"],
        "versions_corpus_build": man["versions"], "versions_experiments": meta["versions"],
        "experiments": {"seed": meta["config"]["seed"], "group_col": meta["config"]["group_col"],
                        "groups": meta["groups"], "fold_fingerprints_gkf": meta["protocols"]["gkf"]["fold_fingerprints"],
                        "repeat_seeds": {f"r{r}": meta["config"]["seed"] + r for r in range(5)},
                        "stacking_inner_splits": meta["config"]["stacking_inner_splits"]},
    }
    return out


def sources_md(c: dict[str, Any]) -> str:
    op = c["openphish"]
    lines = ["# Data sources and checksums", "",
             "Generated by `python -m src.analysis.paper2_repro` from the corpus manifest and the experiment metadata.",
             "", "## Phishing class: OpenPhish public feed history", ""]
    if op:
        lines += [f"- Repository: {op['repository']}",
                  f"- First commit: `{op['first_commit']}` ({op['first_commit_time']})",
                  f"- Last commit used: `{op['last_commit']}` ({op['last_commit_time']})",
                  f"- Commits in the clone: {op['commits']}; versions of `feed.txt`: {op['commits_touching_feed']}",
                  "- First-seen time of an address: commit time of the first version that contains it."]
    lines += ["", "## Benign class: Common Crawl columnar index", "",
              f"- Index: {c['common_crawl']['index']}", "- Crawls (one per month of the window): "
              + ", ".join(c["common_crawl"]["crawls"]),
              f"- Sampler versions: general {c['common_crawl']['sampler_version']}, platforms "
              f"{c['common_crawl']['platform_sampler_version']}", "", "## Popularity list: Tranco", "",
              f"- List ID: `{c['tranco']['list_id']}` ({c['tranco']['permalink']}), top {c['tranco']['top_n']:,} domains",
              f"- SHA-256 of the `rank,domain` file: `{c['tranco']['sha256_top1m']}`", "",
              "## Domain boundaries", "", f"- Public Suffix List snapshot: `{c['psl_snapshot']}` (bundled with the library)",
              "", "## Corpus", "", f"- Window: {c['corpus']['window'][0]} to {c['corpus']['window'][1]} (end exclusive)",
              f"- Rows: {c['corpus']['rows']:,}", f"- Sampling seed: {c['corpus']['seed']}",
              f"- SHA-256 of the Parquet file: `{c['corpus']['file_sha256']}`",
              f"- Content hash (independent of Parquet chunking): `{c['corpus']['content_sha256']}`",
              f"- Built at {c['corpus']['built_at']} with code version `{c['corpus']['code_version']}`", "",
              "### Input tables", ""]
    lines += [f"- `{k}`: `{v}`" for k, v in c["inputs_sha256"].items()]
    e = c["experiments"]
    lines += ["", "## Experiments", "", f"- Model seed: {e['seed']}; grouping column: `{e['group_col']}` "
              f"({e['groups']:,} groups)", "- Fold assignment: deterministic, by hash of the group; seeds of the "
              "five repetitions: " + ", ".join(f"{k} = {v}" for k, v in e["repeat_seeds"].items()),
              f"- Inner folds for stacking and threshold selection: {e['stacking_inner_splits']}, grouped, seed {e['seed']}",
              "", "### Fold fingerprints (SHA-256 of the fold assignment)", ""]
    lines += [f"- {k}: `{v}`" for k, v in e["fold_fingerprints_gkf"].items()]
    lines += ["", "## Library versions", "", "- Corpus build: " + ", ".join(f"{k} {v}" for k, v in
                                                                              c["versions_corpus_build"].items()),
              "- Experiments: " + ", ".join(f"{k} {v}" for k, v in c["versions_experiments"].items()), ""]
    return "\n".join(lines)


def features_md() -> str:
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    lines = ["# Representation A: 31 structural-lexical features", "",
             "Tokens are maximal runs of Latin letters and digits in the lower-cased string. Entropy is Shannon "
             "entropy of the character distribution. The registered domain is determined with the ICANN section of "
             "the Public Suffix List.", "", "| No. | Feature | Group | Type | Definition |", "|---|---|---|---|---|"]
    for i, f in enumerate(EXTENDED_FEATURES, start=1):
        typ, text = FEATURE_DEFS[f]
        lines.append(f"| {i} | `{f}` | {group_of[f]} | {typ} | {text} |")
    lines += ["", f"Suspicious tokens ({len(SUSPICIOUS_TOKENS)}): " + ", ".join(sorted(SUSPICIOUS_TOKENS)) + ".", "",
              f"Brand names ({len(BRAND_TOKENS)}): " + ", ".join(sorted(BRAND_TOKENS)) + ".", "",
              "# Representation B: character n-grams", "",
              "TF-IDF vector of character n-grams of the lower-cased canonical URL: "
              + ", ".join(f"{k}={v!r}" for k, v in TFIDF_PARAMS.items()) + "; other parameters default.", "",
              "# Models", "", "| Model | Repr. | Parameters |", "|---|---|---|"]
    lines += [f"| {n} | {r} | {p} |" for n, r, p in MODEL_PARAMS]
    lines += ["", "# Search spaces", "",
              "CatBoost (Optuna TPE, seed 42, 50 trials per split, objective: out-of-fold log-loss on inner grouped "
              "folds): depth 4 to 8; iterations 300 to 1500 (step 100); learning_rate 0.02 to 0.3 (log scale); "
              "l2_leaf_reg 1 to 10 (log scale); random_strength 0.1 to 10 (log scale); bagging_temperature 0 to 1.", "",
              "N-gram model (random search, 20 of 60 configurations including the default, same objective): "
              "C in {0.1, 0.3, 1, 3, 10}; n-gram range in {(2, 5), (3, 5), (3, 6)}; vocabulary size in "
              "{300,000; 1,000,000}; sublinear_tf in {False, True}.", ""]
    return "\n".join(lines)


def write_all(out: Path, root: Path = Path(".")) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    c = collect(root)
    (out / "checksums.json").write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "SOURCES.md").write_text(sources_md(c), encoding="utf-8")
    (out / "FEATURES.md").write_text(features_md(), encoding="utf-8")
    (out / "suspicious_tokens.txt").write_text("\n".join(sorted(SUSPICIOUS_TOKENS)) + "\n", encoding="utf-8")
    (out / "brand_tokens.txt").write_text("\n".join(sorted(BRAND_TOKENS)) + "\n", encoding="utf-8")
    return c


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--out", type=Path, default=Path("docs/reproducibility"))
    args = ap.parse_args(argv)
    c = write_all(args.out)
    print(json.dumps({"corpus": c["corpus"], "tranco": c["tranco"], "openphish": c["openphish"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
