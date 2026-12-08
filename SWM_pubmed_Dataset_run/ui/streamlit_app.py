"""Linked dashboard: UMAP scatter <-> cluster panel <-> KG subgraph (PyVis) <-> explanation
card, plus a chat box routed to the harness agents.

Static views read Postgres / Neo4j (GraphML fallback) directly; only the "Generate rationale"
button and the chat call an LLM.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # streamlit puts ui/ on the path, not the repo root
load_dotenv(ROOT / ".env")

from swm import corpus, db, explain, kg  # noqa: E402

# One corpus per app process (SWM_CORPUS), like every pipeline stage: caches, ontology and prompts
# are picked at import time. PubMed: SWM_CORPUS=pubmed POSTGRES_DB=swm_pubmed streamlit run ui/streamlit_app.py
CORPUS_UI = {
    "20ng": {"title": "Explainable News Clustering", "gold": "newsgroup", "gold_set": "20 Newsgroups labels"},
    "pubmed": {"title": "Explainable PubMed Clustering", "gold": "MeSH topic",
               "gold_set": "MeSH topics the abstracts were fetched by"},
}
UI = CORPUS_UI.get(corpus(), {"title": f"Explainable Clustering ({corpus()})", "gold": "label",
                              "gold_set": "gold labels"})

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
QUERY_ENDPOINT = f"{API_BASE_URL}/api/v1/query"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

AGENT_LABELS = {
    "cluster": "Cluster",
    "explain": "Explain",
    "kg": "Knowledge Graph (Text2Cypher)",
    "ingest": "Ingest",
    "none": "No Suitable Agent",
}
# Entity colours in ontology order: news.yaml gives Person red, Organization blue, Location green,
# Event orange, Artifact purple, Topic brown; medical.yaml gives Disease red, Gene blue, Treatment green,
# Outcome orange.
PALETTE = ("#e15759", "#4e79a7", "#59a14f", "#f28e2b", "#b07aa1", "#9c755f", "#76b7b2", "#edc948")
TYPE_COLORS = dict(zip(kg.load_ontology()["entities"], PALETTE))
# Postal addresses from 20NG signatures / catalogue listings: kept in the graph, hidden in the view.
# Other corpora have no signatures, and the pattern could hide real entities there.
ADDRESS_RE = (re.compile(r"\b\d{5}(-\d{4})?\b|\b[a-z]\d[a-z]\s?\d[a-z]\d\b|,\s*[a-z]{2}\s+\d", re.I)
              if corpus() == "20ng" else re.compile(r"(?!)"))  # (?!) never matches
GRAPH_MAX_NODES = 25
# Centroid-margin cutoff for a "weak" assignment, per corpus: PubMed's 20 topics sit closer together
# (bge k-means margin quartiles 0.03 / 0.05 / 0.07), so 0.15 would flag every abstract; 0.03 flags the
# least-separated quarter.
WEAK_MARGIN = {"20ng": 0.15, "pubmed": 0.03}.get(corpus(), 0.15)

st.set_page_config(page_title=UI["title"], layout="wide")
st.title(UI["title"])

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================================
# Data access (cached)
# ==========================================================

@st.cache_data(ttl=60)
def load_runs() -> pd.DataFrame:
    rows = db.query("SELECT run_id, metrics FROM runs ORDER BY (metrics->>'nmi')::float DESC NULLS LAST")
    return pd.DataFrame([{"run_id": r["run_id"], **r["metrics"]} for r in rows])


@st.cache_data
def load_points(run_id: str) -> pd.DataFrame:
    return pd.DataFrame(db.query(
        """SELECT dc.doc_id, dc.cluster_id, dc.is_noise, dc.x, dc.y, d.label_name
           FROM doc_cluster dc JOIN documents d ON d.id = dc.doc_id WHERE dc.run_id = %s""",
        (run_id,),
    ))


@st.cache_data(ttl=60)
def load_clusters(run_id: str) -> dict[int, dict]:
    return {r["cluster_id"]: r for r in db.query(
        "SELECT cluster_id, size, keywords, label FROM cluster_info WHERE run_id = %s ORDER BY cluster_id",
        (run_id,),
    )}


@st.cache_data(ttl=300)
def load_subgraph(run_id: str, cluster_id: int):
    return kg.cluster_subgraph(run_id, cluster_id)


@st.cache_data(ttl=60)
def db_sources() -> list[str]:
    return [r["source"] for r in db.query("SELECT source FROM documents GROUP BY source")]


def show_gold() -> bool:
    return bool(st.session_state.get("show_gold", False))


def display_id(doc_id: str) -> str:
    """Opaque id for the UI: real 20NG ids (train/sci.space/60151) carry the gold newsgroup."""
    return doc_id if show_gold() else "doc-" + hashlib.sha1(doc_id.encode()).hexdigest()[:8]


def doc_text(doc_id: str) -> dict | None:
    rows = db.query("SELECT text, label_name FROM documents WHERE id = %s", (doc_id,))
    return rows[0] if rows else None


# ==========================================================
# Views
# ==========================================================

def cluster_name(c: int, info: dict) -> str:
    return f"{c} — {info['label'] or ', '.join(t for t, _ in info['keywords'][:3])}"


def readable_subgraph(nodes: list[dict], edges: list[dict]) -> tuple[list[dict], list[dict], int]:
    """View-only filter: drop address-like entities, keep the most frequent ones and, when the
    graph has relations, drop entities without any. Returns (nodes, edges, n_hidden)."""
    kept = [n for n in nodes if not ADDRESS_RE.search(n["name"])]
    kept = sorted(kept, key=lambda n: -n["freq"])[:GRAPH_MAX_NODES]
    ids = {n["id"] for n in kept}
    es = [e for e in edges if e["source"] in ids and e["target"] in ids]
    linked = {e["source"] for e in es} | {e["target"] for e in es}
    if len(linked) >= 5:  # enough structure to show; isolated nodes only add clutter
        kept = [n for n in kept if n["id"] in linked or n["freq"] >= 3]
    return kept, es, len(nodes) - len(kept)


def pyvis_html(nodes: list[dict], edges: list[dict]) -> str:
    from pyvis.network import Network

    net = Network(height="460px", width="100%", directed=True, cdn_resources="in_line")
    # Many disconnected entities: strong central gravity keeps the layout compact so the
    # auto-fit zoom doesn't shrink labels to nothing.
    net.barnes_hut(gravity=-2500, central_gravity=1.2, spring_length=90)
    for n in nodes:
        net.add_node(n["id"], label=n["name"], title=f'{n["type"]} · {n["freq"]} docs',
                     color=TYPE_COLORS.get(n["type"], "#999999"),
                     # explicit size: vis.js hides labels of small `value`-scaled nodes
                     size=10 + 3 * min(n["freq"], 10), font={"size": 14})
    ids = {n["id"] for n in nodes}
    for e in edges:
        if e["source"] in ids and e["target"] in ids:
            net.add_edge(e["source"], e["target"], title=e["relation"], label=e["relation"])
    return net.generate_html()


def scatter(run_id: str, points: pd.DataFrame) -> None:
    st.subheader("Embedding map")
    df = points.assign(cluster=points["cluster_id"].astype(str), doc=points["doc_id"].map(display_id))
    fig = px.scatter(
        df, x="x", y="y", color="cluster", custom_data=["doc_id"],
        hover_data={"doc": True, "cluster": True, "label_name": show_gold(), "doc_id": False, "x": False, "y": False},
        render_mode="webgl", height=560,
    )
    fig.update_traces(marker={"size": 3})
    fig.update_layout(showlegend=False, margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      xaxis={"visible": False}, yaxis={"visible": False})
    event = st.plotly_chart(fig, on_select="rerun", selection_mode="points",
                            key=f"scatter-{run_id}", use_container_width=True)
    if event and event.selection.points:
        st.session_state.doc_id = event.selection.points[0]["customdata"][0]


def cluster_panel(run_id: str, clusters: dict[int, dict], cluster_id: int) -> None:
    info = clusters[cluster_id]
    st.markdown(f"**{info['label'] or 'Unlabeled (run 05_kg.py)'}** · {info['size']} docs")
    st.bar_chart(pd.DataFrame(info["keywords"][:10], columns=["term", "weight"]).set_index("term"),
                 horizontal=True, height=260, sort=False)
    nodes, edges, source = load_subgraph(run_id, cluster_id)
    if nodes:
        nodes, edges, hidden = readable_subgraph(nodes, edges)
        components.html(pyvis_html(nodes, edges), height=480)
        legend = " ".join(f'<span style="color:{c}">●</span> {t}' for t, c in TYPE_COLORS.items())
        st.markdown(legend, unsafe_allow_html=True)
        st.caption(f"Top {len(nodes)} entities by document frequency ({hidden} more hidden: addresses, "
                   f"unconnected or rare). Node size = documents mentioning it. Source: {source}.")
    else:
        st.info("No knowledge graph for this cluster yet; run scripts/05_kg.py for this run.")


def explanation_card(run_id: str, doc_id: str) -> None:
    try:
        ev = explain.evidence(doc_id, run_id)
    except LookupError as exc:
        st.info(str(exc))
        return

    st.markdown(f"**{display_id(doc_id)}** → cluster {ev['cluster_id']}"
                + (" *(noise, assigned to nearest centroid)*" if ev["is_noise"] else ""))
    hits_n = len(ev["term_hits"])
    weak = ev["margin"] is not None and ev["margin"] < WEAK_MARGIN or hits_n <= 1
    strength = "weak" if weak else "strong"
    margin_txt = "-" if ev["margin"] is None else ("0.00" if abs(ev["margin"]) < 0.005 else f"{ev['margin']:.2f}")
    plural = "s" if hits_n != 1 else ""
    (st.warning if weak else st.success)(
        f"Evidence: **{strength}** ({hits_n} cluster term{plural} in the text, "
        f"margin {margin_txt}; weak = margin < {WEAK_MARGIN} or ≤ 1 term). "
        "Weak assignments are the ones most likely to change when evidence is removed.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cosine to centroid", f"{ev['own_centroid_sim']:.2f}")
    c2.metric("Margin vs runner-up", margin_txt,
              help=f"Runner-up cluster: {ev['runner_up_cluster']}")
    if ev["membership_prob"] is not None:
        c3.metric("Membership prob.", f"{ev['membership_prob']:.2f}")
    else:
        c3.metric("Membership prob.", "n/a", help="Only density-based (HDBSCAN) runs give membership probabilities.")

    hits = ", ".join(f"`{h['term']}`×{h['count']}" for h in ev["term_hits"][:10])
    st.markdown(f"**Cluster terms in this document:** {hits or 'none'}")
    st.markdown("**Nearest exemplars:** " + (", ".join(
        f"`{display_id(e['doc_id'])}` ({e['similarity']:.2f})" for e in ev["exemplars"]) or "none"))

    entities = kg.doc_entities(doc_id)
    if entities:
        st.markdown("**KG entities:** " + ", ".join(entities))

    cached = explain.cached_rationale(doc_id, run_id)
    st.markdown("**Rationale**")
    st.write(cached or explain.template_rationale(ev, entities))
    if not cached and st.button("Generate LLM rationale", key=f"rationale-{doc_id}"):
        with st.spinner("Asking the LLM (validated against the evidence)..."):
            st.write(explain.rationale(doc_id, run_id, kg_entities=entities))

    if doc := doc_text(doc_id):
        with st.expander("Document text"):
            if show_gold():
                st.caption(f"Gold {UI['gold']} (reference only, never used by the pipeline): {doc['label_name']}")
            st.text(doc["text"][:5000])


def dashboard() -> None:
    sources = db_sources()
    if sources and corpus() not in sources:  # e.g. SWM_CORPUS=pubmed but POSTGRES_DB still the 20NG database
        st.error(f"SWM_CORPUS is {corpus()!r}, but database {os.getenv('POSTGRES_DB', 'swm')!r} holds "
                 f"{', '.join(sources)} documents. Point POSTGRES_DB at the {corpus()} database "
                 "(PubMed: POSTGRES_DB=swm_pubmed) and restart.")
        return
    runs = load_runs()
    if runs.empty:
        st.info("No clustering runs yet. Run scripts/01_ingest.py → 03_cluster.py.")
        return

    with st.sidebar:
        st.header("Run")
        run_ids = runs["run_id"].tolist()
        default = db.default_run()
        run_id = st.selectbox("Clustering run", run_ids,
                              index=run_ids.index(default) if default in run_ids else 0)
        with st.expander("All runs"):
            st.dataframe(runs.set_index("run_id").round(3))
        st.toggle(f"Show gold {UI['gold']}s", key="show_gold",
                  help=f"Reveal the {UI['gold_set']} in ids and hovers. Off by default: the pipeline "
                       "never sees them, and the views should not either.")

    st.caption(f"Run: `{run_id}` · labels are used only for the scores below")
    metrics = runs.set_index("run_id").loc[run_id]
    keys = ("nmi", "ari", "purity", "silhouette", "dbcv", "noise_rate")
    names = {"noise_rate": "Noise", "dbcv": "DBCV"}
    helps = {"silhouette": "Assumes convex clusters; favours k-means / agglomerative.",
             "dbcv": "Density-based validity (no labels); favours HDBSCAN-style clusters."}
    for col, key in zip(st.columns(len(keys)), keys):
        value = metrics.get(key)
        col.metric(names.get(key, key.upper()), "–" if value is None or pd.isna(value) else f"{value:.3f}",
                   help=helps.get(key))

    points, clusters = load_points(run_id), load_clusters(run_id)
    st.session_state.setdefault("doc_id", "")
    left, right = st.columns([3, 2])
    with left:
        scatter(run_id, points)
        shown = display_id(st.session_state["doc_id"]) if st.session_state.get("doc_id") else ""
        typed = st.text_input("Document", value=shown, placeholder="click a point, or paste a doc-… id").strip()
        if typed != shown:
            by_display = dict(zip(points["doc_id"].map(display_id), points["doc_id"]))
            st.session_state.doc_id = by_display.get(typed, typed)

    selected = points.loc[points["doc_id"] == st.session_state.doc_id, "cluster_id"]
    options = sorted(clusters)
    with right:
        st.subheader("Cluster")
        if options:
            cluster_id = st.selectbox(
                "Cluster", options, format_func=lambda c: cluster_name(c, clusters[c]),
                index=options.index(int(selected.iloc[0])) if not selected.empty else 0,
            )
            cluster_panel(run_id, clusters, cluster_id)

    st.subheader("Why is this document here?")
    if st.session_state.doc_id:
        explanation_card(run_id, st.session_state.doc_id)
    else:
        st.caption("Select a point in the map to see its explanation.")


# ==========================================================
# Chat (ported from the harness UI)
# ==========================================================

def backend_healthy() -> bool:
    try:
        r = httpx.get(HEALTH_ENDPOINT, timeout=5.0)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except (httpx.HTTPError, ValueError):
        return False


def send_query(query: str) -> dict[str, Any]:
    r = httpx.post(QUERY_ENDPOINT, json={"query": query}, timeout=None)
    r.raise_for_status()
    return r.json()


def render_assistant(msg: dict[str, Any]) -> None:
    st.markdown(msg["content"])
    if msg.get("agent"):
        st.caption(f"Handled by {AGENT_LABELS.get(msg['agent'], msg['agent'])}")
        with st.expander("Execution details"):
            st.json(msg.get("metadata", {}))


def chat() -> None:
    st.subheader("Ask the agents")
    healthy = backend_healthy()
    if not healthy:
        st.warning(f"Agent API unavailable at {API_BASE_URL}; start uvicorn src.api.app:app.")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            render_assistant(m) if m["role"] == "assistant" else st.markdown(m["content"])

    if prompt := st.chat_input("Ask about clusters, explanations or the graph...", disabled=not healthy):
        prompt = prompt.strip()
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Working on your request..."):
                try:
                    resp = send_query(prompt)
                except httpx.HTTPStatusError as exc:
                    msg = {"role": "assistant", "content": f"Backend request failed (HTTP {exc.response.status_code})."}
                except httpx.RequestError:
                    msg = {"role": "assistant", "content": "Could not communicate with the API."}
                else:
                    msg = {"role": "assistant", "content": resp.get("answer", ""),
                           "agent": resp.get("agent"), "metadata": resp.get("metadata", {})}
            st.session_state.messages.append(msg)
            render_assistant(msg)


with st.sidebar:
    st.header("Agents")
    st.markdown("\n".join(f"- **{v}**" for k, v in AGENT_LABELS.items() if k != "none"))
    st.caption(f"API: {API_BASE_URL}")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []

try:
    dashboard()
except Exception as exc:  # Postgres down / schema missing: keep the chat usable
    st.error(f"Dashboard unavailable: {exc}")

chat()