"""ponytail: one smoke test per stage as it lands, not a full suite up front."""


def test_ontology_yaml_loads():
    import yaml

    with open("ontology/news.yaml") as f:
        onto = yaml.safe_load(f)
    assert "entities" in onto and "relations" in onto
    assert "Person" in onto["entities"]
    assert "mentions" in onto["relations"]


def test_parse_pubmed_article():
    """PubMed parser on a hand-built Entrez.read record (no network) -> 20NG-shaped doc."""
    from swm.ingest.pubmed import TOPICS, _doc, parse_article

    class E(str):  # mimics Bio.Entrez StringElement: a str with .attributes
        def __new__(cls, value, **attributes):
            obj = super().__new__(cls, value)
            obj.attributes = attributes
            return obj

    rec = {"MedlineCitation": {
        "PMID": E("12345"),
        "Article": {
            "ArticleTitle": E("Metformin  and <i>E. coli</i> CO<sub>2</sub>."),
            "Abstract": {"AbstractText": [E("Background text.", Label="BACKGROUND"),
                                          E("HbA1c fell (p < 0.05; a<b and c>d).", Label="RESULTS")]},
            "Journal": {"Title": E("Diabetes Care"),
                        "JournalIssue": {"PubDate": {"MedlineDate": "2021 Jan-Feb"}}},
        },
        "MeshHeadingList": [
            {"DescriptorName": E("Diabetes Mellitus, Type 2", MajorTopicYN="N"),
             "QualifierName": [E("drug therapy", MajorTopicYN="Y")]},
            {"DescriptorName": E("Humans", MajorTopicYN="N")},
        ],
    }}
    out = parse_article(rec)
    assert out["title"] == "Metformin and E. coli CO2."  # markup stripped
    # section labels dropped; plain-text "<" comparisons left alone
    assert out["abstract"] == "Background text.\n\nHbA1c fell (p < 0.05; a<b and c>d)."
    assert out["year"] == "2021"
    assert out["mesh_major"] == ["Diabetes Mellitus, Type 2"]  # major via its qualifier
    doc = _doc(out, "Diabetes Mellitus, Type 2")
    assert doc["id"] == "pubmed/12345" and doc["source"] == "pubmed"
    assert doc["label_name"] == "Diabetes Mellitus, Type 2" and TOPICS[doc["label"]] == doc["label_name"]
    assert doc["text"].startswith("Metformin and E. coli CO2.\n\nBackground text.")


def test_corpus_switch(monkeypatch):
    """SWM_CORPUS picks the documents' source; empty (as in .env.example) means 20ng."""
    from swm import ingest

    monkeypatch.setenv("SWM_CORPUS", "")
    assert ingest.corpus() == "20ng"
    monkeypatch.setenv("SWM_CORPUS", "pubmed")
    assert ingest.corpus() == "pubmed"


def test_prompts_follow_corpus(monkeypatch):
    """20NG prompts stay byte-identical (cached judgments still hit); PubMed never calls an abstract a post."""
    import re
    import string

    from swm import for_corpus
    from swm.evaluate import LABEL_PROMPT, PLAUSIBILITY_PROMPT
    from swm.explain import RATIONALE_PROMPT

    monkeypatch.setenv("SWM_CORPUS", "20ng")
    for p in (RATIONALE_PROMPT, PLAUSIBILITY_PROMPT, LABEL_PROMPT):
        assert for_corpus(p) == p
    monkeypatch.setenv("SWM_CORPUS", "pubmed")
    fields = lambda s: {f for _, f, _, _ in string.Formatter().parse(s) if f}
    for p in (RATIONALE_PROMPT, PLAUSIBILITY_PROMPT, LABEL_PROMPT):
        out = for_corpus(p)
        assert fields(out) == fields(p)  # placeholders untouched ({posts} stays {posts})
        prose = re.sub(r"\{\w*\}", "", out).lower()
        assert "post" not in prose and "news" not in prose and "abstract" in prose
    assert for_corpus(RATIONALE_PROMPT).startswith("You explain why a PubMed abstract was placed in a cluster.")
    assert for_corpus(LABEL_PROMPT).format(posts="- x", a="A", b="B").startswith("Below are abstracts")


def test_ontologies_follow_corpus_and_are_consistent(monkeypatch):
    """Each corpus's ontology: endpoints defined, every entity type linkable to its document by exactly
    one Document relation (the loader links every entity that way), and news-only prompt rules stay out."""
    from swm import kg

    for corpus_name, fname in kg.ONTOLOGIES.items():
        monkeypatch.setenv("SWM_CORPUS", corpus_name)
        assert kg.default_ontology().name == fname
        onto = kg.load_ontology()
        for rel, spec in onto["relations"].items():
            assert spec.get("descriptor"), rel
            assert set(spec["source"] + spec["target"]) <= set(onto["entities"]) | {"Document"}, rel
        doc_rels = [(t, r) for r, s in onto["relations"].items() if s["source"] == ["Document"] for t in s["target"]]
        assert sorted(t for t, _ in doc_rels) == sorted(onto["entities"]), corpus_name  # each type once
        assert ("partOf" in kg._prompt(onto, "x")) == ("partOf" in onto["relations"])


def test_text2cypher_questions_match_their_ontology(monkeypatch):
    """Each corpus's Text2Cypher question set: unique ids, its own corpus tag, and gold queries that use
    only that corpus's labels / relationship types (a typo would make the gold silently empty)."""
    import re
    from pathlib import Path

    import yaml

    from swm import kg

    files = {"20ng": "text2cypher.yaml", "pubmed": "text2cypher-pubmed.yaml"}
    for corpus_name, fname in files.items():
        monkeypatch.setenv("SWM_CORPUS", corpus_name)
        onto = kg.load_ontology()
        spec = yaml.safe_load((Path("eval") / fname).read_text())
        assert spec.get("corpus", "20ng") == corpus_name, fname
        qs = spec["questions"]
        assert len({q["id"] for q in qs}) == len(qs), fname
        for q in qs:
            assert {"id", "pattern", "question", "gold"} <= set(q), q
            labels = set(re.findall(r"\(\w*:(\w+)", q["gold"]))
            rels = set(re.findall(r"\[\w*:(\w+)", q["gold"]))
            assert labels <= set(onto["entities"]) | {"Document"}, (fname, q["id"], labels)
            assert rels <= set(onto["relations"]), (fname, q["id"], rels)
