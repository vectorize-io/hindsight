"""Fusion keeps every arm's signal on the merged candidate (#6991).

A fact found by semantic and temporal must still carry the temporal arm's
proximity, or the reranker's temporal boost reads a neutral 0.5.
"""

import pytest

from hindsight_api.engine.search.fusion import interleave_fusion, reciprocal_rank_fusion
from hindsight_api.engine.search.types import RetrievalResult


def _r(**scores: float) -> RetrievalResult:
    return RetrievalResult(id="x", text="Alice hiked the Dolomites", fact_type="world", **scores)


@pytest.mark.parametrize("fuse", [reciprocal_rank_fusion, interleave_fusion])
def test_merged_candidate_carries_every_arms_score(fuse):
    semantic = _r(similarity=0.9)
    bm25 = _r(bm25_score=3.2)
    graph = _r(activation=0.4)
    temporal = _r(temporal_score=0.87, temporal_proximity=0.87)

    [merged] = fuse([[semantic], [bm25], [graph], [temporal]])

    r = merged.retrieval
    assert (r.similarity, r.bm25_score, r.activation) == (0.9, 3.2, 0.4)
    assert (r.temporal_score, r.temporal_proximity) == (0.87, 0.87)
    # The arms' own results are untouched (the trace reports them per arm).
    assert semantic.temporal_proximity is None
