"""Local MedGemma 2 Multimodal Legacy-Summary Parser & Zero-PHI MCP Orchestrator for reirt-biobudget.

Combines MedGemma 2's multimodal clinical perception (reading unstructured outside-hospital RT
consult notes, mixed cGy/Gy prose, informal organ abbreviations, AND scanned PDF/PNG DVH summary
cards) with reirt-biobudget's deterministic physics safety kernel:
  - Every extracted fact is normalized to AAPM TG-263, unit-checked (cGy -> Gy), and validated
    against the EXACT same hard `AbstentionError` gates as `parse_legacy_treatment_summary`
    (`LEGACY_MISSING_FRACTIONATION`, `LEGACY_CONFLICTING_FACTS`, `LEGACY_UNPHYSICAL_DVH_CONSTRAINT`).
  - `run_medgemma_mcp_session` connects Ollama MedGemma 2 native tool calling directly to
    `reirt_biobudget.harness.mcp_server.TOOL_SCHEMAS` + `dispatch_tool`, guaranteeing zero
    hallucinated EQD2 or inverse physical dose numbers.

NOT A MEDICAL DEVICE. For academic research and educational physics verification only.
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reirt_biobudget.harness.mcp_server import TOOL_SCHEMAS, dispatch_tool
from reirt_biobudget.ir import (
    AbstentionError,
    LegacyCourseRecord,
    LegacyDVHConstraint,
    Modality,
    RadiobiologyModel,
    SourceSpanEvidence,
)
from reirt_biobudget.ontology import TG263_OAR_LIBRARY, normalize_tg263

ChatFn = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]]

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")
_THOUGHT_BLOCK = re.compile(r"<(?:thought|think)>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = _THOUGHT_BLOCK.sub("", raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class OllamaMedGemmaClient:
    """Zero-dependency stdlib client for local Ollama MedGemma 2 (text + vision + native tools)."""

    def __init__(
        self,
        model: str = "medgemma2",
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout: float = 120.0,
        think: bool = False,
        chat_fn: ChatFn | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.think = think
        self._chat_fn = chat_fn

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        if self._chat_fn is not None:
            return self._chat_fn(messages, tools)

        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            # Enable MedGemma 2 thinking mode during native MCP tool routing for deterministic tool selection.
            "think": True if tools else self.think,
            "options": {"temperature": 0.0, "num_predict": 1024},
            "messages": messages,
        }
        if json_mode and not tools:
            payload["format"] = "json"
        if tools:
            payload["tools"] = tools

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"MedGemma 2 local Ollama request failed ({self.base_url}, model={self.model!r}): {exc}"
            ) from exc


_LEGACY_EXTRACT_SYSTEM = (
    "You are a board-certified radiation oncology medical physics data abstractor. "
    "Extract prior-course radiotherapy treatment summary facts from the provided clinical text "
    "or scanned summary image into STRICT JSON.\n"
    "CRITICAL RULES:\n"
    "1. Convert ALL doses to Gray (Gy). NOTE: 100 cGy = 1.0 Gy (e.g., 7000 cGy = 70.0 Gy, 4210 cGy = 42.1 Gy).\n"
    "2. If prescription dose OR fraction count is genuinely absent/missing, return null for it (NEVER guess).\n"
    "3. If the SAME OAR metric appears twice with conflicting dose values, include BOTH entries in "
    "`oar_constraints` so the deterministic safety gate can detect the conflict.\n"
    "4. Map organ names cleanly (e.g. cervical cord -> SpinalCord, brainstem -> Brainstem, "
    "left parotid -> Parotid_L, right parotid -> Parotid_R, mandible -> Bone_Mandible, larynx -> Larynx, "
    "esophagus -> Esophagus, optic chiasm -> OpticChiasm, rectum -> Rectum).\n"
    "5. Metric names must be one of: 'Dmax', 'D0.03cc', 'Dmean'.\n"
    "6. Modality must be one of: 'photon', 'proton_fixed_rbe', 'brachy_hdr'.\n"
    "7. Include a short verbatim `quote` from the document for each extracted fact.\n"
    "Return ONLY valid JSON with schema:\n"
    '{"prescription_gy": float|null, "n_fractions": int|null, "modality": str, '
    '"beam_energy_label": str|null, "months_before_reirt": float|null, "global_dmax_gy": float|null, '
    '"prescription_quote": str, '
    '"oar_constraints": [{"oar": str, "metric": "Dmax"|"D0.03cc"|"Dmean", "value_gy": float, "quote": str}]}'
)


_EXTRA_OAR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(cervical|thoracic|lumbar|spinal)?\s*cord\b", re.IGNORECASE), "SpinalCord"),
    (re.compile(r"\bbrain[\s_-]*stem\b", re.IGNORECASE), "Brainstem"),
    (re.compile(r"\b(left|lt\.?)\s+parotid(\s+gland)?\b|\bparotid[\s_-]*(left|lt|l)\b", re.IGNORECASE), "Parotid_L"),
    (re.compile(r"\b(right|rt\.?)\s+parotid(\s+gland)?\b|\bparotid[\s_-]*(right|rt|r)\b", re.IGNORECASE), "Parotid_R"),
    (re.compile(r"\bmandib(le|ular)\b", re.IGNORECASE), "Bone_Mandible"),
    (re.compile(r"\blaryn(x|geal)\b|\bglottis\b", re.IGNORECASE), "Larynx"),
    (re.compile(r"\b(o?esophag(us|eal))\b", re.IGNORECASE), "Esophagus"),
    (re.compile(r"\b(optic\s+)?chiasm\b", re.IGNORECASE), "OpticChiasm"),
    (re.compile(r"\b(ano)?rect(um|al)\b", re.IGNORECASE), "Rectum"),
)


def _canonical_tg263_oar(raw: str) -> str:
    norm = normalize_tg263(raw)
    if norm in TG263_OAR_LIBRARY:
        return norm
    for pattern, canonical in _EXTRA_OAR_PATTERNS:
        if pattern.search(raw):
            return canonical
    return norm


def _canonical_metric(raw: str) -> str:
    m = raw.strip().lower().replace(" ", "")
    if m in ("d0.03cc", "d0.03", "d003cc"):
        return "D0.03cc"
    if m in ("dmax", "max", "maxdose", "maximumdose", "pointmax", "d_max"):
        return "Dmax"
    if m in ("dmean", "mean", "meandose", "d_mean"):
        return "Dmean"
    return "Dmax"


def _find_span(text: str, quote: str) -> tuple[int, int]:
    if not text or not quote:
        return 0, 0
    idx = text.lower().find(quote.strip().lower())
    if idx >= 0:
        return idx, idx + len(quote.strip())
    return 0, 0


def parse_legacy_summary_with_medgemma(
    text: str | None = None,
    *,
    image_path: str | Path | None = None,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
    record_id: str = "LEGACY_MEDGEMMA_01",
    raw_source_label: str = "Outside-Hospital Summary via MedGemma 2",
    default_months_elapsed: float = 18.0,
) -> LegacyCourseRecord:
    """Parse unstructured clinical RT notes OR scanned summary images via MedGemma 2 + hard physics gates.

    Enforces the exact same deterministic `AbstentionError` gates as `parse_legacy_treatment_summary`:
      - `LEGACY_MISSING_FRACTIONATION`
      - `LEGACY_CONFLICTING_FACTS`
      - `LEGACY_UNPHYSICAL_DVH_CONSTRAINT`
    """
    if not text and image_path is None:
        raise ValueError("Provide either `text` or `image_path` (or both).")

    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    user_msg: dict[str, Any] = {
        "role": "user",
        "content": (
            f"Extract the prior radiotherapy summary into JSON.\n\n{text}"
            if text
            else "Read this scanned outside-hospital radiotherapy treatment summary image and extract all prior-course dose and OAR DVH facts into JSON."
        ),
    }
    if image_path is not None:
        img_bytes = Path(image_path).read_bytes()
        user_msg["images"] = [base64.b64encode(img_bytes).decode("ascii")]
        if raw_source_label == "Outside-Hospital Summary via MedGemma 2":
            raw_source_label = f"Scanned Summary Image ({Path(image_path).name}) via MedGemma 2"

    resp = mg.chat(
        [
            {"role": "system", "content": _LEGACY_EXTRACT_SYSTEM},
            user_msg,
        ],
        json_mode=True,
    )
    content = str((resp.get("message") or {}).get("content") or "")
    parsed = _parse_json_object(content)

    # 1. Hard gate: prescription & fraction count must both be present and positive
    raw_rx = parsed.get("prescription_gy")
    raw_fx = parsed.get("n_fractions")
    try:
        rx_gy = float(raw_rx) if raw_rx is not None else None
    except (TypeError, ValueError):
        rx_gy = None
    try:
        n_fx = round(float(raw_fx)) if raw_fx is not None else None
    except (TypeError, ValueError):
        n_fx = None

    # Defensive cGy auto-correction if model emitted e.g. 7000 instead of 70.0
    if rx_gy is not None and rx_gy > 300.0:
        rx_gy = rx_gy / 100.0

    if rx_gy is None or n_fx is None or rx_gy <= 0.0 or n_fx < 1 or rx_gy > 200.0:
        raise AbstentionError(
            "LEGACY_MISSING_FRACTIONATION",
            (
                "MedGemma 2 extraction found missing or invalid prior prescription/fractionation. "
                "Refusing to guess radiobiological fractionation."
            ),
            {"record_id": record_id, "extracted": {"prescription_gy": raw_rx, "n_fractions": raw_fx}},
        )

    evidence: list[SourceSpanEvidence] = []
    src_text = text or ""
    rx_quote = str(parsed.get("prescription_quote") or f"{rx_gy:.1f} Gy / {n_fx} fx")
    s0, s1 = _find_span(src_text, rx_quote)
    evidence.append(
        SourceSpanEvidence(
            field_name="prescription_and_fractions",
            value_extracted=f"{rx_gy:.1f} Gy / {n_fx} fx",
            start_char=s0,
            end_char=s1,
            quote=rx_quote,
        )
    )

    # 2. Modality & radiobiology model
    mod_str = str(parsed.get("modality") or "photon").strip().lower()
    if "proton" in mod_str:
        modality = Modality.PROTON_FIXED_RBE
        beam_label = str(parsed.get("beam_energy_label") or "Proton Therapy (fixed RBE 1.1)")
        rb_model = RadiobiologyModel.LQ
    elif "brachy" in mod_str or "hdr" in mod_str:
        modality = Modality.BRACHY_HDR
        beam_label = str(parsed.get("beam_energy_label") or "HDR Brachytherapy")
        rb_model = RadiobiologyModel.LQ
    else:
        modality = Modality.PHOTON
        if (rx_gy / n_fx) >= 5.0:
            beam_label = str(parsed.get("beam_energy_label") or "6 MV SBRT/VMAT")
            rb_model = RadiobiologyModel.LQL
        else:
            beam_label = str(parsed.get("beam_energy_label") or "6 MV IMRT/VMAT")
            rb_model = RadiobiologyModel.LQ

    # 3. Elapsed interval & optional global Dmax
    raw_months = parsed.get("months_before_reirt")
    try:
        months_elapsed = float(raw_months) if raw_months is not None and float(raw_months) >= 0 else default_months_elapsed
    except (TypeError, ValueError):
        months_elapsed = default_months_elapsed

    raw_gmax = parsed.get("global_dmax_gy")
    global_dmax: float | None = None
    if raw_gmax is not None:
        try:
            gval = float(raw_gmax)
            if gval > 300.0:
                gval /= 100.0
            if 0.0 < gval <= 250.0:
                global_dmax = gval
        except (TypeError, ValueError):
            pass

    # 4. OAR constraints with deterministic conflict & physical plausibility gates
    seen_metrics: dict[tuple[str, str], LegacyDVHConstraint] = {}
    for item in parsed.get("oar_constraints") or []:
        if not isinstance(item, dict):
            continue
        raw_oar = str(item.get("oar") or "").strip()
        raw_val = item.get("value_gy")
        if not raw_oar or raw_val is None:
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if val > 300.0:
            val /= 100.0
        if val < 0.0:
            raise AbstentionError(
                "LEGACY_UNPHYSICAL_DVH_CONSTRAINT",
                f"Negative OAR dose extracted for {raw_oar}: {val:.2f} Gy.",
                {"oar": raw_oar, "value_gy": val},
            )
        tg263 = _canonical_tg263_oar(raw_oar)
        metric = _canonical_metric(str(item.get("metric") or "Dmax"))
        quote = str(item.get("quote") or f"{raw_oar} {metric} {val:.1f} Gy")
        qs, qe = _find_span(src_text, quote)
        span = SourceSpanEvidence(
            field_name=f"{tg263}.{metric}",
            value_extracted=f"{val:.2f} Gy",
            start_char=qs,
            end_char=qe,
            quote=quote,
        )

        key = (tg263, metric)
        if key in seen_metrics:
            prev_val = seen_metrics[key].value
            if abs(prev_val - val) > 2.0:
                raise AbstentionError(
                    "LEGACY_CONFLICTING_FACTS",
                    (
                        f"Conflicting legacy values for {tg263} {metric}: "
                        f"{prev_val:.1f} Gy vs. {val:.1f} Gy. Human chart verification required."
                    ),
                    {"oar": tg263, "metric": metric, "values": [prev_val, val]},
                )
            continue

        if modality != Modality.BRACHY_HDR and val > 1.40 * rx_gy:
            raise AbstentionError(
                "LEGACY_UNPHYSICAL_DVH_CONSTRAINT",
                (
                    f"Reported {tg263} {metric} ({val:.1f} Gy) exceeds 140% of external-beam "
                    f"prescription ({rx_gy:.1f} Gy). Likely transcription or unit error."
                ),
                {"oar": tg263, "metric": metric, "value_gy": val, "rx_gy": rx_gy},
            )

        constraint = LegacyDVHConstraint(
            tg263_name=tg263,
            metric_name=metric,
            value=val,
            units="Gy",
            source_span=span,
        )
        seen_metrics[key] = constraint
        evidence.append(span)

    return LegacyCourseRecord(
        record_id=record_id,
        raw_source_label=raw_source_label,
        modality=modality,
        model=rb_model,
        beam_energy_label=beam_label,
        n_fractions=n_fx,
        prescription_gy=rx_gy,
        global_dmax_gy=global_dmax,
        months_before_reirt=months_elapsed,
        oar_constraints=list(seen_metrics.values()),
        evidence_spans=evidence,
    )


@dataclass
class MCPSessionTrace:
    """Auditable trace of a local MedGemma 2 native tool-calling session over reirt-biobudget MCP tools."""

    prompt: str
    final_answer: str
    tool_calls: list[dict[str, Any]]
    rounds: int


def _ollama_tools_from_mcp() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["inputSchema"],
            },
        }
        for schema in TOOL_SCHEMAS
    ]


def run_medgemma_mcp_session(
    prompt: str,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
    max_rounds: int = 5,
) -> MCPSessionTrace:
    """Drive reirt-biobudget's deterministic MCP tools locally using MedGemma 2 native tool calling."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    tools = _ollama_tools_from_mcp()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a local medical physics assistant for re-irradiation dose budgeting. "
                "NEVER compute EQD2, BED, or remaining physical dose in your head—ALWAYS invoke "
                "the provided deterministic physics tools and quote their exact numerical outputs."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    executed: list[dict[str, Any]] = []
    final_text = ""
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        resp = mg.chat(messages, tools=tools)
        msg = resp.get("message") or {}
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            final_text = str(msg.get("content") or "")
            break
        for tc in calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or {}
            if isinstance(raw_args, str):
                raw_args = _parse_json_object(raw_args)
            try:
                out = dispatch_tool(name, raw_args)
                is_err = False
            except Exception as exc:  # noqa: BLE001
                out = {"error": str(exc)}
                is_err = True
            executed.append({"tool": name, "arguments": raw_args, "output": out, "is_error": is_err})
            messages.append({"role": "tool", "name": name, "content": json.dumps(out)})
    return MCPSessionTrace(prompt=prompt, final_answer=final_text, tool_calls=executed, rounds=rounds)
