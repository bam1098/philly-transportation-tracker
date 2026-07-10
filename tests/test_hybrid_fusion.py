from src.retrieval.hybrid import reciprocal_rank_fusion


def test_rrf_favors_items_ranked_high_in_both_lists():
    vector_ranked = ["a", "b", "c"]
    bm25_ranked = ["a", "c", "b"]

    fused = reciprocal_rank_fusion([vector_ranked, bm25_ranked])
    fused_ids = [chunk_id for chunk_id, _score in fused]

    assert fused_ids[0] == "a"  # ranked #1 in both lists


def test_rrf_surfaces_item_only_found_by_one_method():
    vector_ranked = ["a", "b"]
    bm25_ranked = ["c", "d"]  # "c" found only via keyword match, not vector search

    fused = reciprocal_rank_fusion([vector_ranked, bm25_ranked])
    fused_ids = {chunk_id for chunk_id, _score in fused}

    assert fused_ids == {"a", "b", "c", "d"}


def test_rrf_score_decreases_with_rank():
    ranked = ["a", "b", "c"]
    fused = dict(reciprocal_rank_fusion([ranked]))

    assert fused["a"] > fused["b"] > fused["c"]
