# -*- coding: utf-8 -*-
"""Unit tests for agents.preprocess.extractor_agent.

These tests focus on the upgraded rule engine behaviors:
1) stronger English dependency regex,
2) multi-parent path expansion,
3) cycle/self-reference safety in DFS,
4) single-path LLM response schema normalization.
"""

from agents.preprocess.extractor_agent import (
    _normalize_single_path_response,
    build_technical_paths,
    parse_and_classify_claims,
)


def test_parse_claim_dependencies_with_ranges_and_lists() -> None:
    claims_text = """
    1. A device comprising a sensor.
    2. The device according to claim 1, further comprising a filter.
    3. The device according to claims 1-2, wherein the filter is adaptive.
    4. The device as recited in claims 1, 2 and 3, further comprising a controller.
    """

    claims_info = parse_and_classify_claims(claims_text)

    assert claims_info["1"]["is_independent"] is True
    assert claims_info["2"]["depends_on"] == ["1"]
    assert claims_info["3"]["depends_on"] == ["1", "2"]
    assert claims_info["4"]["depends_on"] == ["1", "2", "3"]


def test_build_paths_with_multi_parent_dependency() -> None:
    claims_text = """
    1. A system comprising a processor.
    2. A method comprising receiving data.
    3. The system according to claims 1 or 2, further comprising encrypting output.
    """

    claims_info = parse_and_classify_claims(claims_text)
    log: list[str] = []
    paths = build_technical_paths(claims_info, log)

    # Claim 3 should branch from both parents.
    assert ["1", "3"] in paths
    assert ["2", "3"] in paths
    assert log == []


def test_build_paths_ignores_self_reference() -> None:
    claims_text = """
    1. A composition comprising polymer A.
    2. The composition according to claim 2, wherein polymer A is cross-linked.
    """

    claims_info = parse_and_classify_claims(claims_text)
    log: list[str] = []
    paths = build_technical_paths(claims_info, log)

    # Self dependency on claim 2 is ignored; claim 2 should degrade to a root path.
    assert ["2"] in paths
    assert any("references itself" in item for item in log)


def test_build_paths_handles_cycle_without_recursion_error() -> None:
    # Build an explicit cycle by hand to validate DFS cycle protection.
    claims_info = {
        "1": {"text": "c1", "depends_on": ["2"], "is_independent": False},
        "2": {"text": "c2", "depends_on": ["1"], "is_independent": False},
    }

    log: list[str] = []
    paths = build_technical_paths(claims_info, log)

    assert len(paths) > 0
    assert any("No root claims detected" in item for item in log)
    assert any(("Cycle detected" in item) or ("Back-edge" in item) for item in log)


def test_normalize_single_path_response_schema_fallback() -> None:
    parsed = {
        "technical_paths": [],
        "uncertainty_score": "not-a-number",
    }
    expected_path = {
        "path_id": "path_7",
        "claims_chain": ["1", "7"],
        "raw_text_chain": "[Claim 1]: ...\n[Claim 7]: ...",
    }

    local_log: list[str] = []
    normalized, uncertainty = _normalize_single_path_response(
        parsed=parsed,
        expected_path=expected_path,
        local_log=local_log,
        ctx="test",
    )

    assert normalized["path_id"] == "path_7"
    assert normalized["claims_chain"] == ["1", "7"]
    assert normalized["text"] == expected_path["raw_text_chain"]
    assert normalized["technical_keywords"] == []
    assert uncertainty == 1.0
    assert any("Missing technical_paths payload" in item for item in local_log)
