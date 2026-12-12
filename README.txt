Ensemble models for detecting phishing URLs: code and results
=============================================================

Code, configurations, tests and per-split results of the study "Ensemble
Models for Detecting Phishing Links under Domain-Grouped and Temporal
Evaluation".


1. What is in this repository
-----------------------------

src/collector, src/data
    Collection of the feed history, sampling from Common Crawl,
    canonicalization, corpus assembly, artifact checks.
src/features, src/models, src/evaluation
    Structural-lexical features, models, splits, metrics, statistical tests.
src/experiments, src/analysis
    Experiment runs and all analyses.
configs/
    Corpus and experiment configurations (platform list, seeds, sampling
    parameters, search spaces).
tests/
    Unit tests.
docs/reproducibility/
    checksums.json            source identifiers and checksums (Tranco list
                              ID, Common Crawl crawl IDs, commit range of the
                              feed history, Public Suffix List snapshot,
                              corpus and input hashes)
    features.csv              definitions of the 31 structural-lexical features
    suspicious_tokens.txt     dictionary of 50 suspicious tokens
    brand_tokens.txt          dictionary of 48 brand names
results/
    Per-split metrics, statistical tests, fold fingerprints and summary
    tables of every experiment (CSV and JSON).
data/corpus/corpus_v2/
    Build manifest and the report of the artifact checks (counts only).
logs/pip_freeze_paper2.txt
    Package versions of the reported runs.
DATA_CARD.txt
    Description of the corpus: composition, collection, checks, limitations.
LICENSE
    MIT license for the code.


2. What is not in this repository
---------------------------------

The URLs of the corpus are not redistributed: the terms of use of the
OpenPhish feed prohibit their transfer to third parties. For the same reason
the repository contains no per-row probabilities, fold assignments or trained
models. The MIT license covers the code and the result tables; it does not
cover data of the OpenPhish feed, Common Crawl or the Tranco list, which stay
under the terms of their providers.


3. Installation
---------------

Python 3.11 or later.

    python -m venv .venv
    . .venv/bin/activate
    pip install -e ".[dev,experiments,corpus]"


4. Synthetic run (no data needed)
---------------------------------

    python -m src.experiments.paper2 --config configs/paper2.yaml --smoke --no-mlflow

The command builds a synthetic corpus and executes the whole pipeline (eleven
models, grouped cross-validation, temporal protocols, statistical tests,
tables) in a few minutes. Its numbers are not meaningful; the run only shows
that the pipeline works.


5. Tests
--------

    pytest


6. Rebuilding the corpus from the public sources
------------------------------------------------

The identifiers of all sources are in docs/reproducibility/checksums.json.

    # history of the OpenPhish public feed (git repository) -> first-seen times
    python -m src.collector.backfill_git
    python -m src.collector.export

    # Tranco list of 28 September 2026 (list ID N2PGW)
    python -m src.data.fetch_tranco --date 2026-09-28

    # benign candidates from the Common Crawl columnar index (12 crawls)
    python -m src.data.benign_cc --config configs/corpus_v2.yaml

    # assembly (1:2 class ratio in every month) and artifact checks
    python -m src.data.build_corpus --config configs/corpus_v2.yaml
    python -m src.data.corpus_report --dir data/corpus/corpus_v2

The assembly is deterministic: the same inputs, configuration and seed give
the same content. The content hash of the result can be compared with
"content_sha256" in docs/reproducibility/checksums.json. The feed history
must be cut at the last commit listed there, because the public feed keeps
growing.

With the corpus in place, the experiments are run by

    python -m src.experiments.paper2 --config configs/paper2.yaml

and the further analyses by the modules in src/experiments and src/analysis
(each module states its command in its command-line help).


7. Result files behind the tables and figures of the paper
----------------------------------------------------------

Table 1 (corpus by month)
    data/corpus/corpus_v2/manifest.json
Table 2 (domain-grouped comparison of eleven models)
    results/paper2/gkf/per_split.csv, results/paper2/gkf/stats_*.csv
Table 3 (tuned n-gram model, all n-gram models trained to convergence)
    results/paper2_revision/r2_tol1e-06/summary.csv
Section 4.3 (n-gram model trained to convergence on all 25 splits)
    results/paper2_revision/conv_tol1e-06/per_split.csv,
    results/paper2_revision/conv_tol1e-06/diff_vs_default.csv
Sections 5.1 and 6 (extended grid of C for the tuned n-gram model)
    results/paper2_revision/r2_cgrid/curve.csv,
    results/paper2_revision/r2_cgrid/rule_check.json
Table 4 (operating point at a false positive rate of 1%)
    results/paper2_e6/summary.csv
Table 5 (threshold procedures on the months after training)
    results/paper2_revision/threshold/c2_summary.csv
Table 6 (temporal protocols)
    results/paper2/gkf/per_split.csv,
    results/paper2/temporal_expanding/per_split.csv,
    results/paper2/temporal_fixed/per_split.csv
Table 7 (sensitivity analyses)
    results/paper2_revision/sources/summary.csv
Table 8 (external validation on a second feed)
    results/paper2_revision/r3/external.csv,
    results/paper2_revision/r3_pt_after_2026-09-30/external.csv
Figure 3 (recall by month after the fixed cut-off)
    results/paper2/temporal_fixed/per_split.csv
Figure 4 (random against grouped splitting)
    results/paper2/random_kfold/random_vs_gkf.csv
Figure 5 (feature groups)
    results/paper2_ablation/summary.csv, results/paper2_explain/
Tuning of the boosted model
    results/paper2_e4/
Precision at other phishing shares
    results/paper2_prevalence/
Further analyses of the revision (drift against training size, external
validation, label checks, ensemble diagnostics)
    results/paper2_revision/


8. Reproducing the reported values
----------------------------------

Package versions of the reported runs are listed in
logs/pip_freeze_paper2.txt. The main tables were computed with the default
stopping tolerance of scikit-learn for the logistic regression on character
n-grams; with it, the optimizer stops before full convergence and the
probabilities differ slightly between machines, so reruns on other hardware
reproduce the reported values approximately.
