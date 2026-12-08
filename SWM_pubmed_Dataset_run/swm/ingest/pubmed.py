"""PubMed loader (Optional B): 20 MeSH disease topics x 2,500 abstracts, via NCBI E-utilities.

Returns docs in the same shape as load_20ng: {id, text, label, label_name, split, source}.
Run the PubMed pipeline in its own database (run ids don't include the corpus):

    SWM_CORPUS=pubmed POSTGRES_DB=swm_pubmed python scripts/01_ingest.py --corpus pubmed
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from tqdm import tqdm

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

# One MeSH disease heading per ground-truth class, mirroring 20NG's 20 groups. Some are
# deliberately close (three cancers; Alzheimer/Parkinson; asthma/COPD; hypertension/MI/stroke;
# TB/HIV/malaria) so the benchmark keeps hard cases, the way 20NG does with its comp.* groups.
TOPICS = [
    "Breast Neoplasms",
    "Colorectal Neoplasms",
    "Lung Neoplasms",
    "Alzheimer Disease",
    "Parkinson Disease",
    "Stroke",
    "Schizophrenia",
    "Major Depressive Disorder",  # MeSH renamed this from "Depressive Disorder, Major"
    "Diabetes Mellitus, Type 2",
    "Hypertension",
    "Myocardial Infarction",
    "Asthma",
    "Pulmonary Disease, Chronic Obstructive",
    "COVID-19",
    "Tuberculosis",
    "Malaria",
    "HIV Infections",
    "Osteoarthritis",
    "Psoriasis",
    "Glaucoma",
]

# The selected PMIDs are committed, so every teammate ingests exactly the same abstracts
# even though the live PubMed search keeps changing.
PMID_FILE = ROOT / "data" / "pubmed_pmids.tsv"

_INLINE_SPACE = re.compile(r"[ \t\f\v]+")
_BLANK_RUNS = re.compile(r"\n{3,}")

# Markup NCBI leaves inside titles/abstracts (<i>, <sup>, <sub>, MathML, ...). Matched by
# exact tag name with only key="value" attributes, so "p < 0.05" or "a<b and c>d" survive.
_TAG_ATTRS = r'(?:\s+[\w:.-]+\s*=\s*"[^"]*")*\s*/?>'
_BLOCK_TAGS = re.compile(r"</?(?:sec|title|p)" + _TAG_ATTRS, re.IGNORECASE)
_INLINE_TAGS = re.compile(
    r"</?(?:i|b|u|em|strong|sup|sub|inf|italic|bold|sc|"
    r"math|mi|mo|mn|ms|mrow|msub|msup|msubsup|mover|munder|munderover|mtext|mspace|"
    r"mfenced|mfrac|msqrt|mroot|mstyle|mtable|mtr|mtd|semantics|annotation)" + _TAG_ATTRS,
    re.IGNORECASE,
)


def _entrez():
    from Bio import Entrez

    # NCBI asks for a contact email (Biopython only warns without one); an API key raises
    # the rate limit from 3 to 10 requests/second. Both optional, both from .env.
    Entrez.email = os.getenv("NCBI_EMAIL") or None
    Entrez.api_key = os.getenv("NCBI_API_KEY") or None
    return Entrez


def _read(Entrez, handle, **kwargs):
    try:
        return Entrez.read(handle, **kwargs)
    finally:
        handle.close()


def _clean(text: str) -> str:
    """Drop NCBI markup (block tags -> line breaks, CO<sub>2</sub> -> CO2); keep paragraphs."""
    text = _INLINE_TAGS.sub("", _BLOCK_TAGS.sub("\n", text))
    lines = (_INLINE_SPACE.sub(" ", ln).strip() for ln in text.splitlines())
    return _BLANK_RUNS.sub("\n\n", "\n".join(lines)).strip()


def _is_major(element) -> bool:
    return getattr(element, "attributes", {}).get("MajorTopicYN") == "Y"


def parse_article(rec) -> dict:
    """One `PubmedArticle` from Entrez.read -> flat dict."""
    cit = rec["MedlineCitation"]
    art = cit["Article"]
    pub_date = art["Journal"]["JournalIssue"]["PubDate"]
    mesh, major = [], []
    for heading in cit.get("MeshHeadingList", []):
        name = str(heading["DescriptorName"])
        mesh.append(name)
        # MEDLINE marks a heading major on the descriptor or on any of its qualifiers.
        if _is_major(heading["DescriptorName"]) or any(_is_major(q) for q in heading.get("QualifierName", [])):
            major.append(name)
    return {
        "pmid": str(cit["PMID"]),
        "title": _clean(str(art.get("ArticleTitle", ""))),
        # Structured abstracts arrive as labelled sections (BACKGROUND, METHODS, ...): keep the
        # text, drop the labels (boilerplate shared by every doc).
        "abstract": _clean("\n\n".join(str(p) for p in art.get("Abstract", {}).get("AbstractText", []))),
        "journal": str(art["Journal"].get("Title", "")),
        "year": str(pub_date.get("Year") or pub_date.get("MedlineDate", ""))[:4],
        "mesh": mesh,
        "mesh_major": major,
    }


def _fetch(Entrez, pmids: list[str], batch: int = 200) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for i in tqdm(range(0, len(pmids), batch), desc="PubMed efetch", unit="batch"):
        handle = Entrez.efetch(db="pubmed", id=",".join(pmids[i:i + batch]), retmode="xml")
        for rec in _read(Entrez, handle)["PubmedArticle"]:
            parsed = parse_article(rec)
            records[parsed["pmid"]] = parsed
    return records


def _doc(rec: dict, topic: str) -> dict:
    return {
        "id": f"pubmed/{rec['pmid']}",
        "text": f"{rec['title']}\n\n{rec['abstract']}".strip().replace("\x00", ""),
        "label": TOPICS.index(topic),
        "label_name": topic,
        "split": None,
        "source": "pubmed",
    }


def _select(Entrez, per_topic: int, min_tokens: int, date_range: str) -> list[tuple[dict, str]]:
    """Search each topic, keep single-topic articles with a real abstract, trim to per_topic."""
    candidates: dict[str, list[str]] = {}
    for topic in TOPICS:
        # :noexp = this exact heading, not its narrower terms, so the single-topic check below
        # can see every selected topic by name.
        term = f'"{topic}"[MeSH Major Topic:noexp] AND hasabstract AND english[lang] AND {date_range}[dp]'
        # Over-fetch: some candidates are dropped as multi-topic or too short
        # (Tuberculosis loses ~20% to TB/HIV and TB/COVID-19 co-topic papers).
        candidates[topic] = list(_read(Entrez, Entrez.esearch(db="pubmed", term=term,
                                                              retmax=int(per_topic * 1.5)))["IdList"])
        if not candidates[topic]:
            # NLM renames MeSH headings every year; an old name silently matches nothing.
            raise ValueError(f"PubMed search for {topic!r} found nothing. Check the current MeSH "
                             "heading at https://meshb.nlm.nih.gov and update TOPICS.")

    records = _fetch(Entrez, list(dict.fromkeys(p for ids in candidates.values() for p in ids)))
    kept_all = []
    for topic, ids in candidates.items():
        kept = []
        for pmid in ids:
            rec = records.get(pmid)
            # Single-label ground truth: drop articles where another selected topic is also major.
            if rec is None or (set(rec["mesh_major"]) & set(TOPICS)) - {topic}:
                continue
            if len(f"{rec['title']} {rec['abstract']}".split()) >= min_tokens:
                kept.append((rec, topic))
        if len(kept) < per_topic:
            log.warning("pubmed: only %d usable abstracts for %r", len(kept), topic)
        kept_all += kept[:per_topic]
    return kept_all


def load_pubmed(per_topic: int = 2500, min_tokens: int = 20, date_range: str = "2020:2024",
                refresh: bool = False, pmid_file: Path = PMID_FILE) -> list[dict]:
    """Title + abstract per doc, labelled with the one MeSH topic it was selected for.

    Re-fetches exactly the PMIDs in `pmid_file` (about 10 minutes for 50k; an NCBI_API_KEY makes
    it ~3x faster). refresh=True searches PubMed again and rewrites the file.
    """
    Entrez = _entrez()
    pmid_file = Path(pmid_file)
    if pmid_file.exists() and not refresh:
        rows = [ln.split("\t") for ln in pmid_file.read_text().splitlines()[1:] if ln]
        records = _fetch(Entrez, [pmid for pmid, _ in rows])
        if missing := sum(pmid not in records for pmid, _ in rows):
            log.warning("pubmed: %d listed PMIDs no longer returned by NCBI", missing)
        return [_doc(records[pmid], topic) for pmid, topic in rows if pmid in records]

    selected = _select(Entrez, per_topic, min_tokens, date_range)
    pmid_file.parent.mkdir(parents=True, exist_ok=True)
    pmid_file.write_text("pmid\ttopic\n" + "".join(f"{rec['pmid']}\t{topic}\n" for rec, topic in selected))
    return [_doc(rec, topic) for rec, topic in selected]
