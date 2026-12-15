"""Offline unit tests for reirt-biobudget MedGemma 2 multimodal legacy parser and MCP tool runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from reirt_biobudget.ir import AbstentionError, Modality, RadiobiologyModel
from reirt_biobudget.medgemma_adapter import (
    OllamaMedGemmaClient,
    parse_legacy_summary_with_medgemma,
    run_medgemma_mcp_session,
)


def test_medgemma_legacy_parser_handles_cgy_prose_and_tg263_normalization() -> None:
    note = (
        "Outside consult: patient underwent definitive head-and-neck IMRT to 7000 cGy in 35 fx "
        "approximately 2 years ago. Cervical cord point max 4210 cGy; brainstem max 48.2 Gy; "
        "left parotid gland mean dose 24.5 Gy."
    )

    def fake_chat(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        assert "7000 cGy" in messages[-1]["content"]
        return {
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "prescription_gy": 70.0,
                        "n_fractions": 35,
                        "modality": "photon",
                        "beam_energy_label": "6 MV IMRT",
                        "months_before_reirt": 24.0,
                        "global_dmax_gy": 74.2,
                        "prescription_quote": "7000 cGy in 35 fx",
                        "oar_constraints": [
                            {"oar": "cervical cord", "metric": "Dmax", "value_gy": 42.1, "quote": "Cervical cord point max 4210 cGy"},
                            {"oar": "brainstem", "metric": "Dmax", "value_gy": 48.2, "quote": "brainstem max 48.2 Gy"},
                            {"oar": "left parotid gland", "metric": "Dmean", "value_gy": 24.5, "quote": "left parotid gland mean dose 24.5 Gy"},
                        ],
                    }
                ),
            }
        }

    rec = parse_legacy_summary_with_medgemma(note, client=OllamaMedGemmaClient(chat_fn=fake_chat))
    assert rec.prescription_gy == 70.0
    assert rec.n_fractions == 35
    assert rec.months_before_reirt == 24.0
    assert rec.modality is Modality.PHOTON
    assert rec.model is RadiobiologyModel.LQ
    by_oar = {c.tg263_name: (c.metric_name, c.value) for c in rec.oar_constraints}
    assert by_oar["SpinalCord"] == ("Dmax", 42.1)
    assert by_oar["Brainstem"] == ("Dmax", 48.2)
    assert by_oar["Parotid_L"] == ("Dmean", 24.5)


def test_medgemma_legacy_parser_enforces_hard_abstention_gates() -> None:
    # 1. Missing fractionation -> hard ABSTAIN
    def missing_fx(_m: Any, _t: Any) -> dict[str, Any]:
        return {"message": {"content": json.dumps({"prescription_gy": 60.0, "n_fractions": None, "oar_constraints": []})}}

    with pytest.raises(AbstentionError) as exc1:
        parse_legacy_summary_with_medgemma("Prior RT 60 Gy.", client=OllamaMedGemmaClient(chat_fn=missing_fx))
    assert exc1.value.code == "LEGACY_MISSING_FRACTIONATION"

    # 2. Conflicting OAR doses -> hard ABSTAIN
    def conflict_oar(_m: Any, _t: Any) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "prescription_gy": 70.0,
                        "n_fractions": 35,
                        "oar_constraints": [
                            {"oar": "SpinalCord", "metric": "Dmax", "value_gy": 41.0, "quote": "41 Gy"},
                            {"oar": "cord", "metric": "Dmax", "value_gy": 52.0, "quote": "52 Gy"},
                        ],
                    }
                )
            }
        }

    with pytest.raises(AbstentionError) as exc2:
        parse_legacy_summary_with_medgemma("70 Gy/35 fx; cord 41 Gy vs 52 Gy", client=OllamaMedGemmaClient(chat_fn=conflict_oar))
    assert exc2.value.code == "LEGACY_CONFLICTING_FACTS"

    # 3. Unphysical OAR dose > 140% Rx -> hard ABSTAIN
    def unphysical(_m: Any, _t: Any) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "prescription_gy": 50.0,
                        "n_fractions": 25,
                        "oar_constraints": [{"oar": "SpinalCord", "metric": "Dmax", "value_gy": 95.0, "quote": "95 Gy"}],
                    }
                )
            }
        }

    with pytest.raises(AbstentionError) as exc3:
        parse_legacy_summary_with_medgemma("50 Gy/25 fx; cord 95 Gy", client=OllamaMedGemmaClient(chat_fn=unphysical))
    assert exc3.value.code == "LEGACY_UNPHYSICAL_DVH_CONSTRAINT"


def test_medgemma_legacy_parser_accepts_scanned_image_input(tmp_path: Path) -> None:
    fake_png = tmp_path / "fax_summary.png"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\nfakebytes")

    def fake_vision(messages: list[dict[str, Any]], _t: Any) -> dict[str, Any]:
        assert "images" in messages[-1] and len(messages[-1]["images"]) == 1
        return {
            "message": {
                "content": json.dumps(
                    {
                        "prescription_gy": 66.0,
                        "n_fractions": 33,
                        "modality": "photon",
                        "months_before_reirt": 30.0,
                        "oar_constraints": [{"oar": "SpinalCord", "metric": "Dmax", "value_gy": 44.0, "quote": "Cord 44 Gy"}],
                    }
                )
            }
        }

    rec = parse_legacy_summary_with_medgemma(image_path=fake_png, client=OllamaMedGemmaClient(chat_fn=fake_vision))
    assert rec.prescription_gy == 66.0 and rec.n_fractions == 33
    assert "fax_summary.png" in rec.raw_source_label


def test_run_medgemma_mcp_session_executes_deterministic_physics_tools() -> None:
    step = {"n": 0}

    def fake_mcp(messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        assert tools and len(tools) >= 5
        step["n"] += 1
        if step["n"] == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "biobudget_compute_eqd2",
                                "arguments": {"physical_dose_gy": 45.0, "n_fractions": 25, "alpha_beta_gy": 2.0, "model": "lq"},
                            }
                        }
                    ],
                }
            }
        tool_out = json.loads(messages[-1]["content"])
        return {
            "message": {
                "role": "assistant",
                "content": f"Verified deterministic EQD2 = {tool_out['eqd2_gy']:.2f} Gy.",
            }
        }

    trace = run_medgemma_mcp_session(
        "Compute SpinalCord EQD2 for 45 Gy in 25 fractions (alpha/beta=2 Gy).",
        client=OllamaMedGemmaClient(chat_fn=fake_mcp),
    )
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0]["is_error"] is False
    assert "42.75" in trace.final_answer
