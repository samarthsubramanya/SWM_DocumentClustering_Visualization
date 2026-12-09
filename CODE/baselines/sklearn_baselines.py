"""Textbook scikit-learn baselines on the same 17,090 cleaned 20 Newsgroups posts. No LLM, no embeddings.

1. Unsupervised clustering, after the scikit-learn example "Clustering text documents using k-means":
   TF-IDF -> k-means, and TF-IDF -> LSA (100-d) -> k-means, k = 20, three seeds.
2. Supervised classification, after the example "Classification of text documents using sparse features":
   TF-IDF -> linear classifiers, trained on the train split and scored on the test split.
   Labels are used here, so this is an upper bound on how well the newsgroups can be recovered from words,
   not a clustering method.

Usage (from CODE/):  python baselines/sklearn_baselines.py
Writes EVALUATIONS/baselines/sklearn-baselines-<time>.json and .md.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.ingest import load_20ng  # same cleaning and filtering as the main pipeline  # noqa: E402

OUT = ROOT.parent / "EVALUATIONS" / "baselines"
SEEDS = (42, 43, 44)
K = 20


def tfidf():
    # Settings from the scikit-learn k-means text example.
    return TfidfVectorizer(max_df=0.5, min_df=5, stop_words="english")


def cluster_scores(y, pred, X=None, seed=0):
    s = {
        "nmi": metrics.normalized_mutual_info_score(y, pred),
        "ari": metrics.adjusted_rand_score(y, pred),
        "homogeneity": metrics.homogeneity_score(y, pred),
        "completeness": metrics.completeness_score(y, pred),
        "v_measure": metrics.v_measure_score(y, pred),
        "purity": float(metrics.cluster.contingency_matrix(y, pred).max(axis=0).sum() / len(y)),
    }
    if X is not None:
        s["silhouette"] = metrics.silhouette_score(X, pred, metric="cosine", sample_size=5000, random_state=seed)
    return s


def clustering(texts, y):
    X = tfidf().fit_transform(texts)
    runs = {}
    for name in ("tfidf__kmeans", "tfidf_lsa100__kmeans"):
        per_seed = []
        for seed in SEEDS:
            t = time.time()
            Z = X
            if "lsa" in name:
                Z = make_pipeline(TruncatedSVD(n_components=100, random_state=seed), Normalizer(copy=False)).fit_transform(X)
            pred = KMeans(n_clusters=K, n_init=5, max_iter=100, random_state=seed).fit_predict(Z)
            per_seed.append(cluster_scores(y, pred, Z, seed) | {"seconds": time.time() - t,
                                                                 "cluster_sizes": np.bincount(pred, minlength=K).tolist()})
        runs[name] = per_seed
        print(name, "NMI", [round(r["nmi"], 3) for r in per_seed])
    return {"n_docs": len(y), "n_features": X.shape[1], "runs": runs}


def classification(train, test):
    vec = tfidf()
    Xtr, Xte = vec.fit_transform([d["text"] for d in train]), vec.transform([d["text"] for d in test])
    ytr, yte = np.array([d["label"] for d in train]), np.array([d["label"] for d in test])
    models = {
        "ridge": RidgeClassifier(tol=1e-2, solver="sparse_cg"),
        "linear_svc": LinearSVC(C=0.1),
        "logistic_regression": LogisticRegression(C=5, max_iter=1000),
        "complement_nb": ComplementNB(alpha=0.1),
    }
    out = {}
    for name, m in models.items():
        t = time.time()
        pred = m.fit(Xtr, ytr).predict(Xte)
        out[name] = {"accuracy": metrics.accuracy_score(yte, pred),
                     "macro_f1": metrics.f1_score(yte, pred, average="macro"),
                     "nmi": metrics.normalized_mutual_info_score(yte, pred),
                     "ari": metrics.adjusted_rand_score(yte, pred),
                     "seconds": time.time() - t}
        print(name, {k: round(v, 3) for k, v in out[name].items()})
    best = max(out, key=lambda n: out[n]["accuracy"])
    pred = models[best].predict(Xte)
    names = sorted({d["label_name"]: d["label"] for d in train}.items(), key=lambda t: t[1])
    out["per_class_f1_" + best] = dict(zip([n for n, _ in names], metrics.f1_score(yte, pred, average=None).round(3).tolist()))
    return {"n_train": len(train), "n_test": len(test), "models": out}


def mean_sd(rows, key):
    v = [r[key] for r in rows]
    return f"{np.mean(v):.3f} ± {np.std(v):.3f}"


def markdown(r):
    c, s = r["clustering"], r["classification"]
    lines = ["# scikit-learn baselines on 20 Newsgroups\n",
             f"{c['n_docs']:,} cleaned posts (same filter as the pipeline), TF-IDF with {c['n_features']:,} terms, k = {K}, seeds {list(SEEDS)}.\n",
             "## Unsupervised clustering (labels used only to score)\n",
             "| Run | NMI | ARI | Homogeneity | Completeness | Purity | Silhouette |", "|---|---|---|---|---|---|---|"]
    for name, rows in c["runs"].items():
        lines.append(f"| {name} | " + " | ".join(mean_sd(rows, k) for k in
                     ("nmi", "ari", "homogeneity", "completeness", "purity", "silhouette")) + " |")
    lines += ["", "## Supervised classification (trained on labels; an upper bound, not clustering)\n",
              f"Train {s['n_train']:,} posts, test {s['n_test']:,} posts (by-date split).\n",
              "| Model | Accuracy | Macro F1 | NMI | ARI |", "|---|---|---|---|---|"]
    for name, m in s["models"].items():
        if not name.startswith("per_class"):
            lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['nmi']:.3f} | {m['ari']:.3f} |")
    per = next(v for k, v in s["models"].items() if k.startswith("per_class"))
    lines += ["", "Weakest classes (F1): " + ", ".join(f"{n} {f:.2f}" for n, f in sorted(per.items(), key=lambda t: t[1])[:5])]
    return "\n".join(lines) + "\n"


def main():
    docs = load_20ng("all")
    texts, y = [d["text"] for d in docs], np.array([d["label"] for d in docs])
    report = {"clustering": clustering(texts, y),
              "classification": classification([d for d in docs if d["split"] == "train"],
                                               [d for d in docs if d["split"] == "test"])}
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"sklearn-baselines-{time.strftime('%Y%m%d-%H%M%S')}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    stem.with_suffix(".md").write_text(markdown(report))
    print(markdown(report), f"\nReport: {stem}.json / .md")


if __name__ == "__main__":
    main()
