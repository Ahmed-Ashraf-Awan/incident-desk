"""Lexical retrieval over the policy corpus.

BM25 in plain Python, with no service dependency and no extra packages. The course
material lists an embedding model on Lehmus, but ``GET /v1/models`` served only chat
models while this was built, so an embedding-backed retriever would have made the
submission unrunnable. Over a six-document corpus of numbered clauses, where the useful
query terms are the substance and the mechanism ("solvent", "drain", "interlock"), lexical
matching is adequate and fully reproducible.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import POLICY_DIR

CLAUSE_HEADING = re.compile(r"^###\s+([A-Z]{3,5}-\d+\.\d+)\s+(.+?)\s*$", re.M)
TOKEN = re.compile(r"[a-z0-9]+")

# Short list, chosen for this corpus. Dropping these stops "the" and "is" from dominating
# the term statistics of a corpus this small.
STOPWORDS = frozenset(
    (  # noqa: SIM905 - one wrapped string reads better here than 55 quoted items
        "a an and are as at be been before being by for from has have if in into is it its "
        "not of on or that the their them then there these this to under until up was were "
        "what when where which who with within without any every each all also only same other"
    ).split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, crude plural stripping."""
    out: list[str] = []
    for raw in TOKEN.findall(text.lower()):
        if raw in STOPWORDS or len(raw) < 2:
            continue
        # "solvents" and "solvent" should match; anything shorter is left alone.
        if len(raw) > 4 and raw.endswith("s") and not raw.endswith("ss"):
            raw = raw[:-1]
        out.append(raw)
    return out


@dataclass(frozen=True)
class Clause:
    """One numbered policy clause."""

    clause_id: str
    title: str
    text: str
    source: str

    def as_dict(self) -> dict[str, str]:
        return {
            "clause_id": self.clause_id,
            "title": self.title,
            "text": self.text,
            "source": self.source,
        }


def _parse_policy_file(path: Path) -> list[Clause]:
    """Split one policy document into its numbered clauses."""
    body = path.read_text(encoding="utf-8")
    matches = list(CLAUSE_HEADING.finditer(body))
    clauses: list[Clause] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        clauses.append(
            Clause(
                clause_id=m.group(1),
                title=m.group(2).strip(),
                text=" ".join(body[start:end].split()),
                source=path.name,
            )
        )
    return clauses


class PolicyIndex:
    """BM25 index over policy clauses.

    Scoring uses the standard Robertson/Sparck Jones form with k1=1.5 and b=0.75. The
    clause id and title are indexed alongside the body so that a query naming a clause
    directly still finds it.
    """

    K1 = 1.5
    B = 0.75

    def __init__(self, clauses: list[Clause]) -> None:
        if not clauses:
            raise RuntimeError(f"No policy clauses found under {POLICY_DIR}. Is data/policies/ present?")
        self.clauses = clauses
        self.by_id = {c.clause_id: c for c in clauses}
        self._docs = [tokenize(f"{c.clause_id} {c.title} {c.text}") for c in clauses]
        self._lens = [len(d) for d in self._docs]
        self._avg_len = sum(self._lens) / len(self._lens)
        self._tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for doc in self._docs:
            counts: dict[str, int] = {}
            for tok in doc:
                counts[tok] = counts.get(tok, 0) + 1
            self._tf.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[tuple[Clause, float]]:
        """Return the top_k clauses for a query, best first. Zero-score clauses are dropped."""
        q = tokenize(query)
        scored: list[tuple[Clause, float]] = []
        for i, clause in enumerate(self.clauses):
            tf, length = self._tf[i], self._lens[i]
            score = 0.0
            for term in q:
                f = tf.get(term)
                if not f:
                    continue
                denom = f + self.K1 * (1 - self.B + self.B * length / self._avg_len)
                score += self._idf.get(term, 0.0) * f * (self.K1 + 1) / denom
            if score > 0:
                scored.append((clause, round(score, 4)))
        scored.sort(key=lambda pair: (-pair[1], pair[0].clause_id))
        return scored[: max(1, min(top_k, 8))]

    def get(self, clause_id: str) -> Clause | None:
        """Exact lookup. Case and whitespace tolerant, nothing else."""
        return self.by_id.get(clause_id.strip().upper())

    def exists(self, clause_id: str) -> bool:
        return self.get(clause_id) is not None

    @property
    def clause_ids(self) -> list[str]:
        return sorted(self.by_id)


@lru_cache(maxsize=1)
def policy_index() -> PolicyIndex:
    """Build the index once per process."""
    clauses: list[Clause] = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        clauses.extend(_parse_policy_file(path))
    return PolicyIndex(clauses)
