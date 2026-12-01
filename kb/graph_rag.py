"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import ENTITY_TYPES, canon, load
from .retriever import BM25, get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    text = canon(question)
    labels = []
    for node, data in g.nodes(data=True):
        node_type = data.get("type")
        if node_type != "Symbol" and node_type not in ENTITY_TYPES:
            continue
        label = canon(data.get("label") or node)
        if not label:
            continue
        if len(label.split()) == 1 and len(label) < 4:
            continue                            # "api", "pdf" etc. are too noisy as seeds
        labels.append((len(label), label, node))
    labels.sort(key=lambda row: (-row[0], row[1]))          # longest label first: "map mode" before "map"

    found: list[str] = []
    used_labels: set[str] = set()
    for _, label, node in labels:
        if label in used_labels:
            continue
        pattern = r"(?<![a-z0-9.])" + re.escape(label) + r"(?![a-z0-9.])"
        if re.search(pattern, text):
            used_labels.add(label)
            found.append(node)

    for chunk in get_retriever().search(question, k_pages):
        node = f"page:{chunk['slug']}"
        if node in g and node not in found:
            found.append(node)
    return found


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seeds_set = set(start)
    visited = set(start)
    frontier = list(dict.fromkeys(start))
    traversed: list[tuple] = []
    seen_edges: set[tuple] = set()
    for _ in range(hops):
        next_frontier: list[str] = []
        for node in frontier:
            if node not in seeds_set and g.degree(node) > HUB_DEGREE:
                continue                        # hub: reached but never expanded
            incident = list(g.out_edges(node, data=True)) + list(g.in_edges(node, data=True))
            for u, v, data in incident:
                if data.get("relation") in SKIP_RELATIONS:
                    continue                    # structural edges connect everything
                key = (u, v, data.get("relation"), data.get("source"))
                if key not in seen_edges:
                    seen_edges.add(key)
                    traversed.append((u, v, data))
                other = v if u == node else u       # walk edges in both directions
                if other not in visited:
                    visited.add(other)
                    next_frontier.append(other)
        frontier = next_frontier
    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    question_tokens = set(tokenize(question))
    interesting = {"RELATED", "LINKS_TO", "MENTIONS", "SIMILAR_TO"}
    kept = []
    for u, v, data in edges:
        if data.get("layer") != "llm" and data.get("relation") not in interesting:
            continue
        kept.append((_edge_score(data, question_tokens, g, u, v), u, v, data))
    kept.sort(key=lambda row: -row[0])
    kept = kept[:MAX_FACTS]

    facts: list[str] = []
    cited: dict[str, int] = {}
    for _, u, v, data in kept:
        line = f"{_label(g, u)} -[{data.get('relation')}]-> {_label(g, v)}"
        source = data.get("source", "")
        if source:
            line += f"   [{source}]"
            cited[source] = cited.get(source, 0) + 1
        if data.get("evidence"):
            line += f' "{data["evidence"]}"'
        facts.append(line)

    reached = [node[len("page:"):] for node in nodes if node.startswith("page:")]
    ranked_pages = sorted(dict.fromkeys(reached + list(cited)),
                          key=lambda slug: (-cited.get(slug, 0), slug))[:MAX_PAGES]

    passages, used = [], []
    for slug in ranked_pages:
        text = _best_passage(slug, question)
        if text:
            passages.append(f"[{slug}] {text}")
            used.append(slug)

    context = "Knowledge graph facts:\n" + ("\n".join(facts) or "(no facts)")
    if passages:
        context += "\n\nPassages:\n\n" + "\n\n".join(passages)
    return context, used


def _best_passage(slug: str, question: str) -> str:
    """Best BM25 chunk of one page for the question (that page may be outside the global top-k)."""
    chunks = [c for c in get_retriever().chunks if c["slug"] == slug]
    if not chunks:
        return ""
    bm = BM25([tokenize(c["text"]) for c in chunks])
    ranked = bm.top(tokenize(question), 1)
    return chunks[ranked[0][0]]["text"] if ranked else chunks[0]["text"]


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
