"""Stage 4: Evidence Issue Diagnosis (6 diagnostic categories) + NLI stance scoring.

Diagnoses per claim and per evidence:
1. Missing
2. Irrelevant
3. Insufficient
4. Contradictory
5. Out-of-Context
6. Cross-Modal Mismatch
"""

from __future__ import annotations

import math
import re
from statistics import pstdev

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.quality.scorers import cosine_to_unit_interval

NLI_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

OUT_OF_CONTEXT_CUES = (
    "years old", "old photo", "old image", "old video", "unrelated", "misleading",
    "out of context", "not recent", "movie scene", "film still", "satirical",
    "originally taken", "file photo", "archive photo", "fabricated", "morphed",
    "ai-generated", "ai generated", "from 201", "from 200", "taken in 20",
)

YEAR_PATTERN = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")


class NLIScorer:
    """DeBERTa-v3-small NLI scorer outputting (contradiction, entailment, neutral) probs."""

    def __init__(self, model_name: str = NLI_MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
        # Standard label order for cross-encoder/nli-deberta-v3-small: 0=contradiction, 1=entailment, 2=neutral
        id2label = {int(k): str(v).lower() for k, v in getattr(self.model.config, "id2label", {}).items()}
        self.idx_contra = next((k for k, v in id2label.items() if "contra" in v), 0)
        self.idx_entail = next((k for k, v in id2label.items() if "entail" in v), 1)
        self.idx_neutral = next((k for k, v in id2label.items() if "neut" in v), 2)

    @torch.no_grad()
    def predict_batch(self, premises: list[str], hypotheses: list[str], batch_size: int = 16) -> list[dict[str, float]]:
        if not premises:
            return []
        results: list[dict[str, float]] = []
        for i in range(0, len(premises), batch_size):
            p_batch = [p[:1500] for p in premises[i : i + batch_size]]
            h_batch = [h[:400] for h in hypotheses[i : i + batch_size]]
            enc = self.tokenizer(
                p_batch,
                h_batch,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for row in probs:
                results.append({
                    "contradiction": float(row[self.idx_contra]),
                    "entailment": float(row[self.idx_entail]),
                    "neutral": float(row[self.idx_neutral]),
                })
        return results


def _extract_years(text: str) -> list[int]:
    return [int(y) for y in YEAR_PATTERN.findall(text or "")]


def _detect_out_of_context_cue(claim_date: str, evidence_items: list[dict], top1_image_image_similarity: float) -> tuple[float, list[str]]:
    """Compute Out-of-Context severity in [0, 1] from temporal discrepancy & OOC cues."""
    claim_years = _extract_years(claim_date)
    claim_year = claim_years[0] if claim_years else None

    max_year_gap = 0
    cue_hits = 0
    reasons: list[str] = []

    for item in evidence_items[:5]:
        txt = (item.get("evidence_text") or "")[:2000].lower()
        url = (item.get("url") or "").lower()
        if any(cue in txt for cue in OUT_OF_CONTEXT_CUES):
            cue_hits += 1
        if claim_year:
            ev_years = _extract_years(url + " " + txt[:600])
            older_years = [y for y in ev_years if y <= claim_year - 2 and y >= 1990]
            if older_years:
                max_year_gap = max(max_year_gap, claim_year - min(older_years))

    gap_score = min(1.0, max_year_gap / 6.0) if max_year_gap >= 2 else 0.0
    cue_score = min(1.0, cue_hits / 2.0)
    vis_reuse_boost = (
        0.15
        if (
            cosine_to_unit_interval(top1_image_image_similarity) >= 0.78
            and (gap_score > 0 or cue_score > 0)
        )
        else 0.0
    )

    severity = min(1.0, 0.45 * gap_score + 0.45 * cue_score + vis_reuse_boost)
    if max_year_gap >= 2:
        reasons.append(f"temporal_gap_{max_year_gap}y")
    if cue_hits > 0:
        reasons.append(f"ooc_cues_{cue_hits}")
    return round(severity, 6), reasons


def diagnose_claim_issues(
    claim_item: dict,
    availability_row: dict,
    scored_evidence: list[dict],
    visual_summary: dict,
) -> dict:
    """Compute Stage 4 multi-label issue severities [0, 1] and binary flags."""
    dedup_txt = int(availability_row.get("dedup_text_records", 0))
    ev_imgs = int(availability_row.get("evidence_images_count", 0))
    has_claim_img = bool(int(availability_row.get("has_claim_image", 0)))

    # 1. Missing
    if dedup_txt == 0 and ev_imgs == 0:
        missing_sev = 1.0
    elif dedup_txt == 0:
        missing_sev = 0.75
    elif len(scored_evidence) == 0:
        missing_sev = 0.85
    else:
        missing_sev = 0.0

    if not scored_evidence:
        return {
            "issue_missing_sev": round(missing_sev, 6),
            "issue_irrelevant_sev": 1.0,
            "issue_insufficient_sev": 1.0,
            "issue_contradictory_sev": 0.0,
            "issue_out_of_context_sev": 0.0,
            "issue_cross_modal_mismatch_sev": 0.0,
            "flag_missing": 1,
            "flag_irrelevant": 1,
            "flag_insufficient": 1,
            "flag_contradictory": 0,
            "flag_out_of_context": 0,
            "flag_cross_modal_mismatch": 0,
            "active_issues": ["Missing", "Irrelevant", "Insufficient"],
        }

    top5 = scored_evidence[:5]
    max_rel = max(e["q_relevance"] for e in top5)
    mean_rel = sum(e["q_relevance"] for e in top5) / len(top5)
    max_suf = max(e["q_sufficiency"] for e in top5)
    max_kw = max(e.get("keyword_coverage", 0.0) for e in top5)

    # 2. Irrelevant
    irrelevant_sev = max(0.0, min(1.0, (0.50 - max_rel) / 0.35)) if max_rel < 0.50 else 0.0

    # 3. Insufficient
    if max_rel < 0.30:
        insufficient_sev = 0.85
    else:
        suf_deficit = max(0.0, (0.50 - max_suf) / 0.40)
        kw_deficit = max(0.0, (0.40 - max_kw) / 0.35)
        max_neutral = max(e.get("nli_neutral", 0.5) for e in top5)
        max_decisive = max(max(e.get("nli_entailment", 0.0), e.get("nli_contradiction", 0.0)) for e in top5)
        stance_indecision = max(0.0, max_neutral - max_decisive)
        insufficient_sev = min(1.0, 0.45 * suf_deficit + 0.30 * kw_deficit + 0.25 * stance_indecision)

    # 4. Contradictory (inter-evidence disagreement OR strong refutation conflict)
    entails = [e.get("nli_entailment", 0.0) for e in top5]
    contras = [e.get("nli_contradiction", 0.0) for e in top5]
    polarities = [en - co for en, co in zip(entails, contras)]
    max_ent = max(entails)
    max_con = max(contras)
    both_sides = min(max_ent, max_con)  # high when one source supports and another contradicts
    pol_std = pstdev(polarities) if len(polarities) > 1 else 0.0
    contradictory_sev = max(0.0, min(1.0, 0.65 * min(1.0, both_sides * 2.2) + 0.35 * min(1.0, pol_std * 1.5)))

    # 5. Out-of-Context
    top1_img_img = (
        float(visual_summary.get("top1_image_image_similarity", 0.0))
        if visual_summary.get("encoder") == "siglip"
        else 0.0
    )
    ooc_sev, _ = _detect_out_of_context_cue(str(claim_item.get("date") or ""), top5, top1_img_img)

    # 6. Cross-Modal Mismatch
    if not has_claim_img:
        cmm_sev = 0.0
    else:
        c_it = (
            float(visual_summary.get("claim_img_text_sim_max", 0.0))
            if visual_summary.get("encoder") == "siglip"
            else 0.0
        )
        mean_cmc = sum(e["q_cross_modal"] for e in top5) / len(top5)
        it_deficit = max(0.0, (0.24 - c_it) / 0.14) if c_it > 0 else 0.5
        cmc_deficit = max(0.0, (0.50 - mean_cmc) / 0.35)
        cmm_sev = min(1.0, 0.55 * it_deficit + 0.45 * cmc_deficit)

    flags = {
        "Missing": int(missing_sev >= 0.50),
        "Irrelevant": int(irrelevant_sev >= 0.45),
        "Insufficient": int(insufficient_sev >= 0.45),
        "Contradictory": int(contradictory_sev >= 0.40),
        "Out-of-Context": int(ooc_sev >= 0.40),
        "Cross-Modal Mismatch": int(cmm_sev >= 0.45),
    }

    return {
        "issue_missing_sev": round(missing_sev, 6),
        "issue_irrelevant_sev": round(irrelevant_sev, 6),
        "issue_insufficient_sev": round(insufficient_sev, 6),
        "issue_contradictory_sev": round(contradictory_sev, 6),
        "issue_out_of_context_sev": round(ooc_sev, 6),
        "issue_cross_modal_mismatch_sev": round(cmm_sev, 6),
        "flag_missing": flags["Missing"],
        "flag_irrelevant": flags["Irrelevant"],
        "flag_insufficient": flags["Insufficient"],
        "flag_contradictory": flags["Contradictory"],
        "flag_out_of_context": flags["Out-of-Context"],
        "flag_cross_modal_mismatch": flags["Cross-Modal Mismatch"],
        "active_issues": [k for k, v in flags.items() if v == 1],
    }
