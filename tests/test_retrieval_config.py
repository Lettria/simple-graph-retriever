"""RetrievalConfig: the names used before 1.0.0rc36 still work."""

import warnings

import pytest

from simple_graph_retriever.models import RetrievalConfig


def test_old_names_set_the_new_fields():
    with pytest.warns(DeprecationWarning, match="max_chunks"):
        config = RetrievalConfig(
            use_chunks=False,
            max_chunks=5,
            chunk_score_threshold=0.1,
            chunk_score_drop_off_pct=0.3,
        )
    assert config.use_nodes is False
    assert config.max_seed_nodes == 5
    assert config.node_score_threshold == 0.1
    assert config.node_score_drop_off_pct == 0.3


def test_old_names_work_in_json():
    with pytest.warns(DeprecationWarning):
        config = RetrievalConfig.model_validate_json('{"max_chunks": 5}')
    assert config.max_seed_nodes == 5


def test_the_new_name_wins_and_the_input_is_left_alone():
    values = {"max_chunks": 5, "max_seed_nodes": 7}
    with pytest.warns(DeprecationWarning):
        assert RetrievalConfig.model_validate(values).max_seed_nodes == 7
    assert values == {"max_chunks": 5, "max_seed_nodes": 7}


def test_new_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = RetrievalConfig(use_nodes=True, max_seed_nodes=3)
    assert config.max_seed_nodes == 3
    assert "use_chunks" not in config.model_dump()
