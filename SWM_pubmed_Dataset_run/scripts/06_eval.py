#!/usr/bin/env python3
"""Phase 1 evaluation (PLAN.md section 5), split like scripts/05_kg.py so the LLM part can run on Sol
without Postgres / Neo4j:

  local:  python scripts/06_eval.py export                  # DB + caches -> data/eval/bundle/
          rsync -a data/eval/bundle <sol>:<repo>/data/eval/
  Sol:    sbatch scripts/sol/eval_judge.sbatch              # python scripts/06_eval.py run
  local:  rsync -a <sol>:<repo>/eval/reports/ eval/reports/
  local:  python scripts/06_eval.py text2cypher             # KGAgent validity + execution accuracy (needs Neo4j)

`run` computes faithfulness (re-embeds with the run's SBERT model) and the LLM-judge metrics (Voyager /
any OpenAI-compatible endpoint, one or several judge models) and writes eval/reports/phase1-*.{json,md}.
Judgments are cached under data/cache/eval/, so an interrupted run resumes.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import numpy as np  # noqa: E402

from swm import corpus, corpus_dir  # noqa: E402
from swm import evaluate as ev  # noqa: E402

DEFAULT_BUNDLE = ROOT / "data" / "eval" / corpus_dir() / "bundle"  # data/eval/pubmed/bundle for PubMed
DEFAULT_QUESTIONS = ROOT / "eval" / (f"text2cypher-{corpus_dir()}.yaml" if corpus_dir() else "text2cypher.yaml")
REPORTS = ROOT / "eval" / "reports"
PARTS = ("faithfulness", "plausibility", "triples", "labels")


def export(args) -> None:
    from tqdm import tqdm

    from swm import db, explain, kg, represent

    run_id = args.run or db.default_run()
    runs = db.query("SELECT run_id, algo, embedding, metrics FROM runs ORDER BY run_id")
    embedding = next(r["embedding"] for r in runs if r["run_id"] == run_id)
    rows = db.query(
        """SELECT dc.doc_id, dc.cluster_id, dc.is_noise, d.text, e.evidence
           FROM doc_cluster dc JOIN documents d ON d.id = dc.doc_id
           JOIN explanations e ON e.run_id = dc.run_id AND e.doc_id = dc.doc_id
           WHERE dc.run_id = %s ORDER BY dc.doc_id""", (run_id,))
    if not rows:
        raise SystemExit(f"No evidence for {run_id}; run scripts/04_explain.py --run {run_id} first.")
    info = {r["cluster_id"]: r for r in db.query(
        "SELECT cluster_id, keywords, label FROM cluster_info WHERE run_id = %s", (run_id,))}
    bundle = {"corpus": corpus(), "run_id": run_id, "embedding": embedding, "seed": args.seed, "n_docs": len(rows),
              "runs": [{k: r[k] for k in ("run_id", "algo", "embedding", "metrics")} for r in runs]}
    args.out.mkdir(parents=True, exist_ok=True)

    # --- faithfulness: sampled non-noise docs with cited terms visible to the encoder + centroids
    if embedding in represent.SBERT_MODELS:
        ids, X = represent.load(embedding)
        pos = {d: i for i, d in enumerate(ids)}
        order = [pos[r["doc_id"]] for r in rows]
        cids, C = ev.cluster_centroids(X[order], [r["cluster_id"] for r in rows], [r["is_noise"] for r in rows])
        np.save(args.out / "centroids.npy", C)
        np.save(args.out / "centroid_ids.npy", cids)
        usable = []
        for r in rows:
            cited = [] if r["is_noise"] else ev.cited_terms(r["evidence"]["term_hits"], r["text"])
            if cited:
                usable.append({"doc_id": r["doc_id"], "cluster_id": r["cluster_id"],
                               "text": r["text"][:ev.TEXT_CAP], "cited": cited})
        bundle["faithfulness_items"] = ev.sample(usable, args.n_faith, args.seed)
    else:
        print(f"WARNING: {embedding} is not an SBERT model; faithfulness needs one to re-embed. Skipped.")
        bundle["faithfulness_items"] = []

    # --- plausibility: LLM rationales (cached by 04_explain, generated here when missing)
    by_id = {r["doc_id"]: r for r in rows}
    items = []
    for doc_id in tqdm(ev.sample(by_id, args.n_plaus, args.seed), desc="rationales"):
        r = by_id[doc_id]
        text = explain.rationale(doc_id, run_id)
        e = r["evidence"]
        items.append({"doc_id": doc_id, "text": r["text"], "cluster_keywords": e["cluster_keywords"],
                      "term_hits": e["term_hits"], "margin": e["margin"], "rationale": text,
                      "rationale_source": "llm" if explain.cached_rationale(doc_id, run_id) else "template"})
    bundle["plausibility_items"] = items

    # --- KG: conformance + duplicate rate over the extraction cache, sampled triples to judge
    onto = kg.load_ontology()
    reps = kg.representative_docs(run_id, args.docs_per_cluster)
    docs = [{"id": r["doc_id"], "text": r["text"]} for r in reps]
    entities, relations, stats = kg.cached_extract(docs, onto)
    kept = stats.get("entities", 0) + stats.get("relations", 0)
    entities_n, _ = kg.normalize(entities, relations)
    text_of = {d["id"]: d["text"] for d in docs}
    judged = kept + stats.get("rejected", 0)  # 0 before 05_kg has run: conformance unknown, not 0
    bundle["kg"] = {"docs": len(docs), "stats": stats, "ontology_conformance": kept / judged if judged else None,
                    "duplicate_rate": ev.duplicate_rate(entities_n), "n_relations": len(relations)}
    if stats.get("unreachable_docs"):
        print(f"WARNING: {stats['unreachable_docs']} of {len(docs)} docs have no cached extraction (run 05_kg.py).")
    bundle["triples"] = [{**t, "text": text_of[t["doc_id"]]} for t in ev.sample(relations, args.n_triples, args.seed)]

    # --- label preference: KG PageRank entities (without the c-TF-IDF term it carries) vs c-TF-IDF top
    # terms, and PageRank vs plain degree on the same per-cluster graph (GraphML from 05_kg)
    import networkx as nx

    samples = {}
    for r in kg.representative_docs(run_id, 5):
        samples.setdefault(r["cluster_id"], []).append(" ".join(r["text"].split())[:400])
    clusters = []
    for c, i in sorted(info.items()):
        if not (i["label"] and samples.get(c)):
            continue
        gpath = kg.graphml_path(run_id, c)
        degree = kg.degree_label(nx.read_graphml(gpath)) if gpath.exists() else None
        kg_label = kg.label_entities(i["label"])
        clusters.append({"cluster_id": c, "kg_label": kg_label, "degree_label": degree,
                         "ctfidf_label": ", ".join(t for t, _ in i["keywords"][:3]),
                         "pagerank_degree_overlap": None if degree is None else ev.label_overlap(kg_label, degree),
                         "samples": samples[c]})
    bundle["clusters"] = clusters
    if not clusters:
        print("WARNING: no KG cluster labels (run 05_kg.py); label preference skipped.")

    (args.out / "bundle.json").write_text(json.dumps(bundle, indent=1, default=str))
    print(f"Bundle for {run_id} ({embedding}) in {args.out}: {len(bundle['faithfulness_items'])} faithfulness docs, "
          f"{len(items)} explanations, {len(bundle['triples'])} triples, {len(bundle['clusters'])} clusters.")


def run(args) -> None:
    from swm import kg
    from swm.llm import BadOutput, structured

    bundle = json.loads((args.bundle / "bundle.json").read_text())
    if bundle.get("corpus", "20ng") != corpus():
        raise SystemExit(f"Bundle is {bundle.get('corpus', '20ng')!r} but SWM_CORPUS is {corpus()!r}; "
                         "set SWM_CORPUS to match (it picks the prompts' wording and the seed reports).")
    judges = [m.strip() for m in (args.judges or os.getenv("LLM_MODEL", "")).split(",") if m.strip()]
    only = set(args.only or PARTS)
    report = {"corpus": corpus(), "run_id": bundle["run_id"], "embedding": bundle["embedding"], "judges": judges,
              "judge_is_proxy_for_human_raters": True, "created": time.strftime("%Y-%m-%d %H:%M:%S")}

    # clustering table straight from the runs recorded at export time
    report["clustering"] = {r["run_id"]: r["metrics"] for r in bundle["runs"]}
    report["best_nmi"] = report["clustering"].get(bundle["run_id"], {}).get("nmi")  # the evaluated run, not the best of the grid
    report["kg"] = bundle["kg"]

    if only & {"plausibility", "triples", "labels"}:
        if not judges:
            raise SystemExit("No judge model: set LLM_MODEL or pass --judges a,b (LLM_PROVIDER=openai for Voyager).")
        for m in judges:  # fail fast (ConfigError / unreachable) on a bad key or model id before the long calls
            try:
                structured("Reply with a JSON object.", ev.LabelChoice, attempts=1, model=m)
            except BadOutput:
                pass  # the model answered, which is all this probes

    if "faithfulness" in only and bundle["faithfulness_items"]:
        from swm.represent import encode_docs

        C = np.load(args.bundle / "centroids.npy")
        cids = np.load(args.bundle / "centroid_ids.npy")
        report["faithfulness"] = ev.faithfulness(
            bundle["faithfulness_items"], cids, C, lambda t: encode_docs(t, bundle["embedding"]),
            draws=args.random_draws, seed=bundle["seed"])

    if "plausibility" in only:
        items = bundle["plausibility_items"]
        by_judge = {m: ev.judge_all(m, "plausibility", [ev.plausibility_prompt(i) for i in items],
                                    ev.Plausibility, args.workers) for m in judges}
        report["plausibility"] = ev.summarize_plausibility(by_judge)
        report["plausibility"]["rationales_from_llm"] = float(np.mean([i["rationale_source"] == "llm" for i in items]))
        report["plausibility"]["items"] = [
            {"doc_id": i["doc_id"], "rationale": i["rationale"],
             "scores": {m: (by_judge[m][k] or {}).get("score") for m in judges},
             "reasons": {m: (by_judge[m][k] or {}).get("reason") for m in judges}}
            for k, i in enumerate(items)]

    if "triples" in only and bundle["triples"]:
        onto = kg.load_ontology()
        by_judge = {m: ev.judge_all(m, "triple", [ev.triple_prompt(t, onto) for t in bundle["triples"]],
                                    ev.TripleCheck, args.workers) for m in judges}
        report["triples"] = ev.summarize_triples(by_judge)
        report["triples"]["items"] = [
            {k2: t[k2] for k2 in ("doc_id", "source", "relation", "target")}
            | {"correct": {m: (by_judge[m][k] or {}).get("correct") for m in judges}}
            for k, t in enumerate(bundle["triples"])]

    if "labels" in only and bundle["clusters"]:
        report["labels"] = {}
        for comparison in ev.LABEL_PAIRS:
            wins, per = [], {}
            for m in judges:
                jobs = [(c["cluster_id"], pr, first) for c in bundle["clusters"]
                        for pr, first in ev.label_prompts(c, comparison)]
                if not jobs:
                    continue
                outs = ev.judge_all(m, f"label-{comparison}", [pr for _, pr, _ in jobs], ev.LabelChoice, args.workers)
                per[m] = [(o["better"] == "A") == first for (_, _, first), o in zip(jobs, outs) if o]
                wins += per[m]
            n = sum(1 for c in bundle["clusters"] if ev.label_prompts(c, comparison))
            report["labels"][comparison] = ev.summarize_labels(wins, n, per)
        overlaps = [c["pagerank_degree_overlap"] for c in bundle["clusters"] if c.get("pagerank_degree_overlap") is not None]
        report["labels"]["pagerank_degree_overlap_mean"] = float(np.mean(overlaps)) if overlaps else None

    # multi-seed clustering stability, if 03_cluster --seeds wrote reports for this corpus (20NG names
    # start with the date, others with the corpus). Merged oldest -> newest, so a rerun of one embedding
    # replaces only that embedding's rows.
    tag = f"{corpus_dir()}-" if corpus_dir() else "[0-9]"
    seed_reports = sorted(REPORTS.glob(f"clustering-seeds-{tag}*.json"))
    if seed_reports:
        merged = [json.loads(p.read_text()) for p in seed_reports]
        report["clustering_seeds"] = {**merged[-1], "runs": {k: v for m in merged for k, v in m["runs"].items()}}

    report["targets"] = ev.check_targets(report)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"phase1-{corpus_dir() + '-' if corpus_dir() else ''}{time.strftime('%Y%m%d-%H%M%S')}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str))
    stem.with_suffix(".md").write_text(markdown(report))
    print(markdown(report))
    print(f"Report: {stem}.json / .md")


def eval_text2cypher(questions_path: Path) -> dict:
    import asyncio

    import yaml

    from src.agents.kg_agent import MAX_ROWS, text2cypher
    from swm import kg

    spec = yaml.safe_load(questions_path.read_text())
    if spec.get("corpus", "20ng") != corpus():
        raise SystemExit(f"{questions_path.name} is for {spec.get('corpus', '20ng')}, but SWM_CORPUS is {corpus()}.")
    # Neo4j holds one corpus's graph; gold queries against the other corpus would score nonsense.
    graph = kg.read_query("MATCH (d:Document) RETURN coalesce(d.corpus, '20ng') AS corpus, count(*) AS n", 10)
    if corpus() not in {r["corpus"] for r in graph}:
        raise SystemExit(f"Neo4j holds {graph or 'no graph'}, not {corpus()}; run scripts/05_kg.py with "
                         f"SWM_CORPUS={corpus()} first.")
    questions = spec["questions"]
    results = []
    loop = asyncio.new_event_loop()      # one loop for all questions: the shared LLM client is bound to it
    asyncio.set_event_loop(loop)
    for q in questions:
        gold = kg.read_query(q["gold"], MAX_ROWS + 1)
        t = time.time()
        out = loop.run_until_complete(text2cypher(q["question"]))
        valid = out["rows"] is not None
        results.append({
            "id": q["id"], "pattern": q["pattern"], "question": q["question"],
            "gold_cypher": q["gold"].strip(), "cypher": out["cypher"],
            "valid": valid,
            "valid_first_try": valid and out["attempts"] == 1,
            "attempts": out["attempts"],
            "correct": valid and kg.same_results(out["rows"], gold),
            "gold_empty": not gold,               # empty == empty proves little
            "gold_truncated": len(gold) > MAX_ROWS,
            "problems": out["problems"],
            "seconds": round(time.time() - t, 1),
        })
        r = results[-1]
        print(f"{r['id']} {'OK ' if r['correct'] else 'BAD' if r['valid'] else 'INV'} "
              f"attempts={r['attempts']} {r['question']}")

    def rate(rows, field):
        return round(sum(r[field] for r in rows) / max(len(rows), 1), 3)

    informative = [r for r in results if not r["gold_empty"] and not r["gold_truncated"]]
    by_pattern = defaultdict(list)
    for r in informative:
        by_pattern[r["pattern"]].append(r)
    from swm.llm import model_name

    return {
        "corpus": corpus(), "model": model_name(), "questions_file": questions_path.name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_questions": len(results),
        "n_informative": len(informative),
        "validity": rate(results, "valid"),                     # some attempt passed validation + ran
        "validity_first_try": rate(results, "valid_first_try"),  # before any repair
        "execution_accuracy": rate(informative, "correct"),     # same rows as the gold query
        "accuracy_by_pattern": {p: rate(rs, "correct") for p, rs in sorted(by_pattern.items())},
        "excluded": [r["id"] for r in results if r["gold_empty"] or r["gold_truncated"]],
        "results": results,
    }


def text2cypher(args) -> None:
    report = eval_text2cypher(args.questions)
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"text2cypher-{corpus_dir() + '-' if corpus_dir() else ''}{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    print(f"Report: {path}")


def markdown(r: dict) -> str:
    def f(v):
        return "n/a" if v is None else v if isinstance(v, str) else f"{v:.3f}"

    out = [f"# Phase 1 evaluation ({r.get('corpus', '20ng')}): {r['run_id']}", "",
           f"Judges (LLM stand-in for human raters): {', '.join(r['judges']) or 'none'}", "",
           "## Targets (PLAN.md section 5)", "", "| metric | value | target | |", "|---|---|---|---|"]
    out += [f"| {k} | {f(t['value'])} | >= {t['target']} | {'n/a' if t['pass'] is None else 'PASS' if t['pass'] else 'FAIL'} |"
            for k, t in r["targets"].items()]
    out += ["", "## Clustering runs", "", "| run | NMI | ARI | NMI core | NMI reassigned | purity | silhouette | DBCV | noise |",
            "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {k} | {f(m.get('nmi'))} | {f(m.get('ari'))} | {f(m.get('nmi_core'))} | {f(m.get('nmi_assigned'))} | "
            f"{f(m.get('purity'))} | {f(m.get('silhouette'))} | {f(m.get('dbcv'))} | {f(m.get('noise_rate'))} |"
            for k, m in r["clustering"].items()]
    if fa := r.get("faithfulness"):
        out += ["", "## Faithfulness (delete cited terms vs equal number of random terms)", "",
                f"- docs: {fa['n']} (skipped {fa.get('skipped', 0)}); tokens deleted per doc {f(fa.get('tokens_deleted_mean'))}, "
                "random deletions matched on token count",
                f"- centroid-margin drop: cited {f(fa['margin_drop_cited'])} vs random "
                f"{f(fa['margin_drop_random'])} (ratio {f(fa['margin_ratio'])}, 95% CI {fa.get('margin_ratio_ci95')}, "
                f"Wilcoxon p {fa.get('wilcoxon_p_cited_greater')})",
                f"- median per-doc difference (cited - random margin drop): {f(fa.get('margin_drop_diff_median'))}; "
                f"mean {f(fa.get('margin_drop_diff_mean'))}, 95% CI {fa.get('margin_drop_diff_ci95')}",
                f"- assignment flips among docs whose nearest centroid was their own cluster "
                f"({f(1 - fa['base_margin_negative']) if fa.get('base_margin_negative') is not None else 'n/a'} of docs): "
                f"cited {f(fa.get('flips_cited_base_ok'))} vs random {f(fa.get('flips_random_base_ok'))} "
                f"(flip ratio {f(fa.get('flip_ratio'))}; target >= 2)",
                f"- own-centroid cosine drop: cited {f(fa['sim_drop_cited'])} vs random {f(fa['sim_drop_random'])} "
                f"(ratio {f(fa['sim_ratio'])})", f"- docs where cited hurts more: {f(fa['frac_cited_hurts_more'])}",
                f"- assignment flips (margin < 0): cited {f(fa['assignment_flips_cited'])} vs random "
                f"{f(fa['assignment_flips_random'])}"]
    if p := r.get("plausibility"):
        out += ["", "## Explanation plausibility (LLM judges, 1-5)", "", f"- mean {f(p['mean'])} over {p['n_items']} "
                f"explanations; Krippendorff alpha {f(p['krippendorff_alpha'])}; LLM-written rationales "
                f"{f(p['rationales_from_llm'])}", f"- by judge: {p['mean_by_judge']}"]
    if t := r.get("triples"):
        out += ["", "## KG triple precision", "", f"- precision {f(t['precision'])} over {t['n_triples']} triples; "
                f"by judge {t['precision_by_judge']}"]
    k = r["kg"]
    out += ["", "## KG extraction", "", f"- ontology conformance {f(k['ontology_conformance'])}; entity duplicate rate "
            f"{f(k['duplicate_rate'])}; {k['n_relations']} relations from {k['docs']} docs; stats {k['stats']}"]
    if lab := r.get("labels"):
        out += ["", "## Cluster labels (pairwise, both presentation orders)", ""]
        for comparison, v in lab.items():
            if isinstance(v, dict):
                out.append(f"- {comparison}: tested label preferred {f(v['preferred'])} over {v['n_clusters']} clusters "
                           f"({v['n_judgments']} judgments); by judge {v['preferred_by_judge']}")
        out.append(f"- PageRank vs degree label overlap (Jaccard): {f(lab.get('pagerank_degree_overlap_mean'))}")
    if cs := r.get("clustering_seeds"):
        out += ["", f"## Clustering stability over seeds {cs['seeds']}", "", "| run | NMI | ARI | DBCV |", "|---|---|---|---|"]
        for run_id, m in cs["runs"].items():
            g = lambda k: f"{m[k]['mean']:.3f} ± {m[k]['std']:.3f}" if k in m else "n/a"
            out.append(f"| {run_id} | {g('nmi')} | {g('ari')} | {g('dbcv')} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export", help="DB + caches -> bundle (needs Postgres; run 04_explain and 05_kg first)")
    e.add_argument("--run", help="run_id (default: SWM_RUN_ID or best NMI)")
    e.add_argument("--out", type=Path, default=DEFAULT_BUNDLE)
    e.add_argument("--n-faith", type=int, default=200)
    e.add_argument("--n-plaus", type=int, default=100, help="explanations to judge (PLAN: 100)")
    e.add_argument("--n-triples", type=int, default=200, help="triples to judge (PLAN: 200)")
    e.add_argument("--docs-per-cluster", type=int, default=30, help="must match the 05_kg.py run")
    e.add_argument("--seed", type=int, default=42)
    e.set_defaults(fn=export)

    r = sub.add_parser("run", help="faithfulness + LLM judging from a bundle (no Postgres / Neo4j)")
    r.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    r.add_argument("--out", type=Path, default=REPORTS)
    r.add_argument("--judges", help="comma-separated judge model ids (default: LLM_MODEL); >=2 enables alpha")
    r.add_argument("--only", nargs="+", choices=PARTS, help="subset of evaluations")
    r.add_argument("--workers", type=int, default=8, help="concurrent judge requests")
    r.add_argument("--random-draws", type=int, default=3, help="random-deletion draws per doc")
    r.set_defaults(fn=run)

    t = sub.add_parser("text2cypher", help="KGAgent validity + execution accuracy on gold questions (needs Neo4j)")
    t.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="default: the SWM_CORPUS question set")
    t.set_defaults(fn=text2cypher)

    args = p.parse_args()
    args.fn(args)
