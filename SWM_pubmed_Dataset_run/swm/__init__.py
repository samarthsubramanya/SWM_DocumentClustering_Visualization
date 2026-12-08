"""Explainable document clustering. One corpus per pipeline run, chosen by SWM_CORPUS (20ng | pubmed)."""

import os
import re


def corpus() -> str:
    """The corpus every stage works on: SWM_CORPUS, default (and when empty) 20ng."""
    return os.getenv("SWM_CORPUS") or "20ng"


def corpus_dir() -> str:
    """Sub-folder for a corpus's caches/reports: "" for 20NG (paths unchanged), else the corpus name."""
    return "" if corpus() == "20ng" else corpus()


# LLM prompts are written for 20NG posts; another corpus swaps in its own document noun so the model
# is not told an abstract is a news-group post. 20NG prompts stay byte-identical (judge caches still hit).
_DOC_NOUNS = {"pubmed": [("news-group post", "PubMed abstract"), ("news-group corpus", "PubMed corpus"),
                         ("posts", "abstracts"), ("Posts", "Abstracts"), ("post", "abstract"), ("Post", "Abstract")]}


def for_corpus(prompt: str) -> str:
    """Prose only: a word inside {braces} is a str.format placeholder ({posts}) and stays as written."""
    for old, new in _DOC_NOUNS.get(corpus(), []):
        prompt = re.sub(rf"(?<!\{{)\b{old}\b(?!\}})", new, prompt)
    return prompt
