from eval.ablate import apply_overrides

BASE = {
    "chunking": {"strategy": "clause", "max_tokens": 400, "headers": True},
    "retrieval": {"method": "hybrid", "reranker": {"enabled": True, "model": "m"}},
}


def test_dotted_keys_change_one_field_without_touching_the_base() -> None:
    config = apply_overrides(BASE, {"retrieval.reranker.enabled": False, "chunking.headers": False})
    assert config["retrieval"]["reranker"] == {"enabled": False, "model": "m"}
    assert config["chunking"] == {"strategy": "clause", "max_tokens": 400, "headers": False}
    assert BASE["retrieval"]["reranker"]["enabled"] is True  # base is not mutated


def test_dict_values_replace_the_whole_section() -> None:
    config = apply_overrides(BASE, {"chunking": {"strategy": "fixed", "max_tokens": 500}})
    assert config["chunking"] == {"strategy": "fixed", "max_tokens": 500}
