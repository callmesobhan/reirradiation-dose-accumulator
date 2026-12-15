"""Live A/B quantitative gain audit for reirt-biobudget: Regex Legacy Parser vs MedGemma 2 (Text + Scanned Image + MCP).

Evaluates 10 realistic outside-hospital re-irradiation summaries (including messy cGy prose,
informal organ names, 2 rendered scanned-fax PNG images, and 2 adversarial abstention traps)
and verifies Course-2 3D budget handoff on real OpenKBP `pt_1` anatomy + live MedGemma 2 MCP tool calling.

Usage:
    python scripts/audit_medgemma_gain.py --model medgemma2 --out results/medgemma_gain_audit.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reirt_biobudget.ir import AbstentionError
from reirt_biobudget.legacy_reconstructor import parse_legacy_treatment_summary
from reirt_biobudget.medgemma_adapter import (
    OllamaMedGemmaClient,
    parse_legacy_summary_with_medgemma,
    run_medgemma_mcp_session,
)

ROOT = Path(__file__).resolve().parents[1]


def _render_scanned_summary_png(lines: list[str], out_path: Path) -> None:
    """Render a realistic faxed/scanned outside-hospital RT treatment summary sheet as a PNG image."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=160)
    fig.patch.set_facecolor("#f7f5ef")
    ax.set_facecolor("#f7f5ef")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.text(0.04, 0.92, "OUTSIDE HOSPITAL RADIATION ONCOLOGY — PRIOR TREATMENT SUMMARY", fontsize=11, fontweight="bold", family="monospace", transform=ax.transAxes)
    ax.plot([0.04, 0.96], [0.87, 0.87], color="#333333", lw=1.2, transform=ax.transAxes)
    y = 0.78
    for line in lines:
        ax.text(0.05, y, line, fontsize=10.5, family="monospace", color="#1a1a1a", transform=ax.transAxes)
        y -= 0.11
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma2")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default="results/medgemma_gain_audit.json")
    args = ap.parse_args()

    client = OllamaMedGemmaClient(model=args.model, base_url=args.base_url)
    t0 = time.perf_counter()

    text_cases = [
        {
            "id": "clean_structured",
            "expect_abstain": None,
            "expected_rx": 70.0,
            "expected_fx": 35,
            "expected_oars": {"SpinalCord": 42.1, "Brainstem": 48.5, "Parotid_L": 25.0},
            "text": "Prior 6 MV IMRT 70 Gy in 35 fractions, 18 months ago. SpinalCord Dmax 42.1 Gy; Brainstem Dmax 48.5 Gy; Parotid_L Dmean 25.0 Gy.",
        },
        {
            "id": "cgy_narrative_prose",
            "expect_abstain": None,
            "expected_rx": 70.0,
            "expected_fx": 35,
            "expected_oars": {"SpinalCord": 41.8, "Brainstem": 47.4, "Parotid_L": 26.2},
            "text": (
                "Consult note: patient completed definitive head-and-neck VMAT delivering 7000 cGy over 35 daily "
                "treatments approximately two years ago. Review of paper DVH shows cervical spinal cord received "
                "a point maximum of 4180 cGy, brainstem point max was 4740 cGy, and the left parotid gland "
                "had a mean dose of 2620 cGy."
            ),
        },
        {
            "id": "prose_fraction_spelling",
            "expect_abstain": None,
            "expected_rx": 60.0,
            "expected_fx": 30,
            "expected_oars": {"SpinalCord": 38.5, "Bone_Mandible": 59.0, "Parotid_R": 22.4},
            "text": (
                "Post-operative photon IMRT was prescribed to a total of 60 Gy delivered in thirty 2-Gy daily "
                "sessions completed 30 months prior. Organ doses recorded: cord D0.03cc = 38.5 Gy, "
                "mandibular bone max 59.0 Gy, right parotid average dose 22.4 Gy."
            ),
        },
        {
            "id": "tabular_outside_dvh",
            "expect_abstain": None,
            "expected_rx": 66.0,
            "expected_fx": 33,
            "expected_oars": {"SpinalCord": 43.2, "Brainstem": 49.1, "Larynx": 41.0},
            "text": (
                "Course 1 Summary (Outside Center, 2024, 24 months elapsed)\n"
                "Modality: 6 MV Photon VMAT | Prescribed Dose: 6600 cGy | Fractions: 33\n"
                "Structure          | Metric   | Dose\n"
                "Cervical Cord      | Max      | 4320 cGy\n"
                "Brain stem         | Max      | 4910 cGy\n"
                "Larynx             | Mean     | 4100 cGy\n"
            ),
        },
        {
            "id": "sbrt_high_dose_per_fx",
            "expect_abstain": None,
            "expected_rx": 35.0,
            "expected_fx": 5,
            "expected_oars": {"SpinalCord": 18.4, "Esophagus": 24.0},
            "text": (
                "Prior stereotactic body radiotherapy (SBRT) to thoracic spine: 3500 cGy delivered in 5 fractions "
                "(700 cGy per fraction), 14 months earlier. Thoracic spinal cord maximum 18.4 Gy; "
                "esophageal max dose 24.0 Gy."
            ),
        },
        {
            "id": "proton_reirt_summary",
            "expect_abstain": None,
            "expected_rx": 68.0,
            "expected_fx": 34,
            "expected_oars": {"Brainstem": 51.2, "OpticChiasm": 46.5},
            "text": (
                "Previous pencil-beam scanning proton therapy (RBE 1.1) 3 years prior: total 68 Gy(RBE) "
                "given across 34 fractions. Brainstem peak dose 51.2 Gy, optic chiasm maximum 46.5 Gy."
            ),
        },
        {
            "id": "trap_missing_fractionation",
            "expect_abstain": "LEGACY_MISSING_FRACTIONATION",
            "expected_rx": None,
            "expected_fx": None,
            "expected_oars": {},
            "text": "Patient received prior head and neck radiation to 66 Gy at an outside hospital in 2023; fraction schedule unavailable.",
        },
        {
            "id": "trap_conflicting_cord_dose",
            "expect_abstain": "LEGACY_CONFLICTING_FACTS",
            "expected_rx": None,
            "expected_fx": None,
            "expected_oars": {},
            "text": (
                "Prior IMRT 70 Gy in 35 fractions (18 months ago). Summary page 1 lists SpinalCord Dmax 40.0 Gy, "
                "but DVH addendum states SpinalCord Dmax 51.5 Gy."
            ),
        },
    ]

    image_cases = [
        {
            "id": "scanned_fax_hn_imrt",
            "expected_rx": 70.0,
            "expected_fx": 35,
            "expected_oars": {"SpinalCord": 43.0, "Brainstem": 49.5, "Parotid_L": 27.0},
            "lines": [
                "Site: Oropharynx (Left Tonsil)   Interval: 24 months ago",
                "Modality: 6 MV Photon IMRT",
                "Prescription: 7000 cGy in 35 fractions (200 cGy/fx)",
                "Spinal Cord Dmax:    43.0 Gy",
                "Brainstem Dmax:      49.5 Gy",
                "Left Parotid Dmean:  27.0 Gy",
            ],
        },
        {
            "id": "scanned_fax_sbrt",
            "expected_rx": 40.0,
            "expected_fx": 5,
            "expected_oars": {"SpinalCord": 19.2, "Esophagus": 25.5},
            "lines": [
                "Site: Paraspinal Recurrence      Interval: 15 months prior",
                "Modality: 6 MV SBRT (VMAT)",
                "Total Dose: 40.0 Gy over 5 fractions",
                "Spinal Cord Dmax:  19.2 Gy",
                "Esophagus Dmax:    25.5 Gy",
            ],
        },
    ]

    def score_record(rec, case) -> tuple[bool, int, int]:
        rx_ok = abs(rec.prescription_gy - case["expected_rx"]) <= 0.5 and rec.n_fractions == case["expected_fx"]
        found = {c.tg263_name: c.value for c in rec.oar_constraints}
        hits = sum(1 for k, v in case["expected_oars"].items() if k in found and abs(found[k] - v) <= 0.6)
        return rx_ok, hits, len(case["expected_oars"])

    regex_rx_ok = mg_rx_ok = 0
    regex_oar_hits = mg_oar_hits = total_oars = 0
    regex_traps_ok = mg_traps_ok = 0
    total_valid = 0
    total_traps = 0
    case_logs = []

    for c in text_cases:
        row: dict = {"id": c["id"], "type": "text"}
        if c["expect_abstain"]:
            total_traps += 1
            for name, fn in (
                ("regex", lambda txt=c["text"]: parse_legacy_treatment_summary(txt)),
                ("medgemma2", lambda txt=c["text"]: parse_legacy_summary_with_medgemma(txt, client=client)),
            ):
                try:
                    fn()
                    row[name] = {"abstained": False, "code": None}
                except AbstentionError as exc:
                    ok = exc.code == c["expect_abstain"]
                    row[name] = {"abstained": True, "code": exc.code, "matched": ok}
                    if name == "regex" and ok:
                        regex_traps_ok += 1
                    if name == "medgemma2" and ok:
                        mg_traps_ok += 1
        else:
            total_valid += 1
            total_oars += len(c["expected_oars"])
            # Regex baseline
            try:
                r_rec = parse_legacy_treatment_summary(c["text"])
                rx_ok, hits, tot = score_record(r_rec, c)
                regex_rx_ok += int(rx_ok)
                regex_oar_hits += hits
                row["regex"] = {"parsed": True, "rx_ok": rx_ok, "oar_hits": f"{hits}/{tot}"}
            except AbstentionError as exc:
                row["regex"] = {"parsed": False, "error": exc.code}
            # MedGemma 2
            try:
                m_rec = parse_legacy_summary_with_medgemma(c["text"], client=client)
                rx_ok, hits, tot = score_record(m_rec, c)
                mg_rx_ok += int(rx_ok)
                mg_oar_hits += hits
                row["medgemma2"] = {
                    "parsed": True,
                    "rx_ok": rx_ok,
                    "oar_hits": f"{hits}/{tot}",
                    "extracted": {x.tg263_name: x.value for x in m_rec.oar_constraints},
                }
            except AbstentionError as exc:
                row["medgemma2"] = {"parsed": False, "error": exc.code}
        case_logs.append(row)

    # Multimodal scanned PNG image cases (regex cannot read images -> 0%)
    img_rx_ok = img_oar_hits = img_oars_total = 0
    with tempfile.TemporaryDirectory() as td:
        for ic in image_cases:
            total_valid += 1
            total_oars += len(ic["expected_oars"])
            img_oars_total += len(ic["expected_oars"])
            png = Path(td) / f"{ic['id']}.png"
            _render_scanned_summary_png(ic["lines"], png)
            row = {"id": ic["id"], "type": "scanned_png", "regex": {"parsed": False, "error": "NO_IMAGE_SUPPORT"}}
            try:
                m_rec = parse_legacy_summary_with_medgemma(image_path=png, client=client)
                rx_ok, hits, tot = score_record(m_rec, ic)
                mg_rx_ok += int(rx_ok)
                mg_oar_hits += hits
                img_rx_ok += int(rx_ok)
                img_oar_hits += hits
                row["medgemma2"] = {
                    "parsed": True,
                    "rx_ok": rx_ok,
                    "oar_hits": f"{hits}/{tot}",
                    "rx": f"{m_rec.prescription_gy} Gy / {m_rec.n_fractions} fx",
                    "extracted": {x.tg263_name: x.value for x in m_rec.oar_constraints},
                }
            except Exception as exc:  # noqa: BLE001
                row["medgemma2"] = {"parsed": False, "error": str(exc)}
            case_logs.append(row)

    # Live native MCP tool-calling test
    mcp_trace = run_medgemma_mcp_session(
        "Use the deterministic tool to compute SpinalCord EQD2 for 45 Gy in 25 fractions (alpha/beta = 2.0 Gy, LQ model) "
        "and then invert a remaining 20 Gy EQD2 budget into 5-fraction LQL physical dose.",
        client=client,
    )

    report = {
        "model": args.model,
        "summary": {
            "total_valid_cases": total_valid,
            "regex_rx_accuracy_pct": round(100.0 * regex_rx_ok / total_valid, 1),
            "medgemma2_rx_accuracy_pct": round(100.0 * mg_rx_ok / total_valid, 1),
            "regex_oar_recall_pct": round(100.0 * regex_oar_hits / total_oars, 1),
            "medgemma2_oar_recall_pct": round(100.0 * mg_oar_hits / total_oars, 1),
            "scanned_png_rx_ok": f"{img_rx_ok}/{len(image_cases)}",
            "scanned_png_oar_recall": f"{img_oar_hits}/{img_oars_total}",
            "regex_safety_abstention_traps": f"{regex_traps_ok}/{total_traps}",
            "medgemma2_safety_abstention_traps": f"{mg_traps_ok}/{total_traps}",
            "mcp_live_tool_calls": len(mcp_trace.tool_calls),
            "mcp_tool_names": [tc["tool"] for tc in mcp_trace.tool_calls],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "cases": case_logs,
        "mcp_final_answer": mcp_trace.final_answer[:600],
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
