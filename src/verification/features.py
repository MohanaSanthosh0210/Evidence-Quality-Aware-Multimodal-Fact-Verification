"""Feature builder for Stage 6 Multimodal Claim Verification and ablation suites."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import pstdev

import numpy as np

from src.config import LABEL_TO_ID, SPLIT_CONFIG, ensure_pipeline_dir

FEATURE_GROUPS = {
    "retrieval_nli": [
        "max_nli_entail", "max_nli_contra", "max_nli_neutral",
        "top1_nli_entail", "top1_nli_contra", "top1_nli_neutral",
        "mean_raw_nli_entail", "mean_raw_nli_contra", "mean_raw_nli_neutral",
        "raw_entail_minus_contra", "stance_polarity_std",
        "num_selected",
    ],
    "availability": [
        "has_claim_image", "dedup_text_records_log", "evidence_images_count_log",
        "image_related_text_ratio",
    ],
    "visual_cross_modal": [
        "claim_img_text_sim_max", "claim_img_text_sim_mean",
        "top1_visual_combined", "top1_image_image_similarity", "top1_text_image_similarity", "top1_dhash_sim",
        "mean_q_cmc", "max_q_cmc",
    ],
    "quality_assessment": [
        "mean_q_rel", "max_q_rel", "min_q_rel",
        "mean_q_suf", "max_q_suf",
        "mean_q_cred", "max_q_cred", "high_trust_fraction", "social_ugc_fraction",
        "mean_quality_weight", "max_quality_weight",
        "weighted_nli_entail", "weighted_nli_contra", "weighted_nli_neutral",
        "weighted_entail_minus_contra",
    ],
    "issue_diagnosis": [
        "issue_missing_sev", "issue_irrelevant_sev", "issue_insufficient_sev",
        "issue_contradictory_sev", "issue_out_of_context_sev", "issue_cross_modal_mismatch_sev",
        "flag_missing", "flag_irrelevant", "flag_insufficient",
        "flag_contradictory", "flag_out_of_context", "flag_cross_modal_mismatch",
        "total_active_issues",
    ],
}

ALL_FEATURE_NAMES: list[str] = [
    name
    for group in ("retrieval_nli", "availability", "visual_cross_modal", "quality_assessment", "issue_diagnosis")
    for name in FEATURE_GROUPS[group]
]


def get_feature_indices(groups: list[str]) -> list[int]:
    """Return column indices in ALL_FEATURE_NAMES for a given list of feature groups."""
    allowed = {name for g in groups for name in FEATURE_GROUPS[g]}
    return [i for i, name in enumerate(ALL_FEATURE_NAMES) if name in allowed]


def build_split_features(split: str) -> dict:
    """Assemble feature matrix X, labels y, and metadata from Stages 1-5 outputs."""
    pipe_dir = ensure_pipeline_dir()
    bundle_path = pipe_dir / "quality" / f"stage3_5_quality_bundle_{split}.jsonl"
    avail_csv = pipe_dir / f"stage1_availability_{split}.csv"
    vis_csv = pipe_dir / "visual_retrieval" / f"visual_{split}_siglip_base_patch16_384_claim_summary.csv"

    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing Phase 3 quality bundle: {bundle_path}")

    avail_map: dict[int, dict] = {}
    with avail_csv.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            avail_map[int(row["claim_id"])] = row

    vis_map: dict[int, dict] = {}
    if vis_csv.exists():
        with vis_csv.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                vis_map[int(row["claim_id"])] = row

    rows_X: list[list[float]] = []
    labels_y: list[int] = []
    claim_ids: list[int] = []
    raw_meta: list[dict] = []

    with bundle_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = int(rec["claim_id"])
            label_str = rec.get("label", "")
            if label_str not in LABEL_TO_ID:
                raise ValueError(f"Unknown label '{label_str}' at claim_id={cid}")

            avail = avail_map.get(cid, {})
            vis = vis_map.get(cid, {})
            diag = rec.get("diagnosis", {})
            sel = rec.get("selected_evidence", [])

            # Retrieval & NLI features
            if sel:
                ents = [float(e.get("nli_entailment", 0.0)) for e in sel]
                cons = [float(e.get("nli_contradiction", 0.0)) for e in sel]
                neus = [float(e.get("nli_neutral", 0.0)) for e in sel]
                ws = [float(e.get("normalized_weight", 1.0 / len(sel))) for e in sel]
                q_rels = [float(e.get("q_relevance", 0.0)) for e in sel]
                q_sufs = [float(e.get("q_sufficiency", 0.0)) for e in sel]
                q_creds = [float(e.get("q_credibility", 0.0)) for e in sel]
                q_cmcs = [float(e.get("q_cross_modal", 0.5)) for e in sel]
                q_ws = [float(e.get("quality_weight", 0.0)) for e in sel]
                tiers = [e.get("source_tier", "") for e in sel]
                pols = [e - c for e, c in zip(ents, cons)]

                w_ent = sum(w * e for w, e in zip(ws, ents))
                w_con = sum(w * c for w, c in zip(ws, cons))
                w_neu = sum(w * n for w, n in zip(ws, neus))
                m_ent = sum(ents) / len(ents)
                m_con = sum(cons) / len(cons)
                m_neu = sum(neus) / len(neus)

                max_ent, max_con, max_neu = max(ents), max(cons), max(neus)
                top1_ent, top1_con, top1_neu = ents[0], cons[0], neus[0]
                pol_std = pstdev(pols) if len(pols) > 1 else 0.0
                high_trust_frac = sum(1 for t in tiers if t == "high_trust") / len(sel)
                social_frac = sum(1 for t in tiers if t == "social_ugc") / len(sel)
            else:
                w_ent = w_con = w_neu = 0.0
                m_ent = m_con = 0.0
                m_neu = 1.0
                max_ent = max_con = 0.0
                max_neu = 1.0
                top1_ent = top1_con = 0.0
                top1_neu = 1.0
                pol_std = 0.0
                high_trust_frac = social_frac = 0.0
                q_rels = q_sufs = q_creds = q_ws = [0.0]
                q_cmcs = [0.5]

            dedup_txt = int(avail.get("dedup_text_records", 0))
            ev_imgs = int(avail.get("evidence_images_count", 0))
            nonempty_txt = int(avail.get("nonempty_text_records", 0))
            img_rel_txt = int(avail.get("image_related_text_nonempty", 0))

            feat_dict = {
                # retrieval_nli
                "max_nli_entail": max_ent,
                "max_nli_contra": max_con,
                "max_nli_neutral": max_neu,
                "top1_nli_entail": top1_ent,
                "top1_nli_contra": top1_con,
                "top1_nli_neutral": top1_neu,
                "mean_raw_nli_entail": m_ent,
                "mean_raw_nli_contra": m_con,
                "mean_raw_nli_neutral": m_neu,
                "raw_entail_minus_contra": m_ent - m_con,
                "stance_polarity_std": pol_std,
                "num_selected": float(len(sel)),
                # availability
                "has_claim_image": float(int(avail.get("has_claim_image", 0))),
                "dedup_text_records_log": math.log1p(dedup_txt),
                "evidence_images_count_log": math.log1p(ev_imgs),
                "image_related_text_ratio": img_rel_txt / max(nonempty_txt, 1),
                # visual_cross_modal
                "claim_img_text_sim_max": float(vis.get("claim_img_text_sim_max", 0.0)),
                "claim_img_text_sim_mean": float(vis.get("claim_img_text_sim_mean", 0.0)),
                "top1_visual_combined": float(vis.get("top1_visual_combined", 0.0)),
                "top1_image_image_similarity": float(vis.get("top1_image_image_similarity", 0.0)),
                "top1_text_image_similarity": float(vis.get("top1_text_image_similarity", 0.0)),
                "top1_dhash_sim": float(vis.get("top1_dhash_sim", 0.0)),
                "mean_q_cmc": sum(q_cmcs) / len(q_cmcs),
                "max_q_cmc": max(q_cmcs),
                # quality_assessment
                "mean_q_rel": sum(q_rels) / len(q_rels),
                "max_q_rel": max(q_rels),
                "min_q_rel": min(q_rels),
                "mean_q_suf": sum(q_sufs) / len(q_sufs),
                "max_q_suf": max(q_sufs),
                "mean_q_cred": sum(q_creds) / len(q_creds),
                "max_q_cred": max(q_creds),
                "high_trust_fraction": high_trust_frac,
                "social_ugc_fraction": social_frac,
                "mean_quality_weight": sum(q_ws) / len(q_ws),
                "max_quality_weight": max(q_ws),
                "weighted_nli_entail": w_ent,
                "weighted_nli_contra": w_con,
                "weighted_nli_neutral": w_neu,
                "weighted_entail_minus_contra": w_ent - w_con,
                # issue_diagnosis
                "issue_missing_sev": float(diag.get("issue_missing_sev", 0.0)),
                "issue_irrelevant_sev": float(diag.get("issue_irrelevant_sev", 0.0)),
                "issue_insufficient_sev": float(diag.get("issue_insufficient_sev", 0.0)),
                "issue_contradictory_sev": float(diag.get("issue_contradictory_sev", 0.0)),
                "issue_out_of_context_sev": float(diag.get("issue_out_of_context_sev", 0.0)),
                "issue_cross_modal_mismatch_sev": float(diag.get("issue_cross_modal_mismatch_sev", 0.0)),
                "flag_missing": float(diag.get("flag_missing", 0)),
                "flag_irrelevant": float(diag.get("flag_irrelevant", 0)),
                "flag_insufficient": float(diag.get("flag_insufficient", 0)),
                "flag_contradictory": float(diag.get("flag_contradictory", 0)),
                "flag_out_of_context": float(diag.get("flag_out_of_context", 0)),
                "flag_cross_modal_mismatch": float(diag.get("flag_cross_modal_mismatch", 0)),
                "total_active_issues": float(len(diag.get("active_issues", []))),
            }

            rows_X.append([feat_dict[k] for k in ALL_FEATURE_NAMES])
            labels_y.append(LABEL_TO_ID[label_str])
            claim_ids.append(cid)
            raw_meta.append({
                "claim_id": cid,
                "label": label_str,
                "claim_text": rec.get("claim_text", ""),
                "active_issues": "|".join(diag.get("active_issues", [])),
                "mean_quality_weight": feat_dict["mean_quality_weight"],
                "issue_missing_sev": feat_dict["issue_missing_sev"],
                "issue_insufficient_sev": feat_dict["issue_insufficient_sev"],
            })

    return {
        "split": split,
        "X": np.asarray(rows_X, dtype=np.float32),
        "y": np.asarray(labels_y, dtype=np.int64),
        "claim_ids": np.asarray(claim_ids, dtype=np.int64),
        "feature_names": list(ALL_FEATURE_NAMES),
        "meta": raw_meta,
    }
