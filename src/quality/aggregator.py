"""Stage 5: Quality-Aware Evidence Aggregation (Scoring, Weighting, Filtering, Selection)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.config import CLAIM_IMAGES_DIR, SPLIT_CONFIG, ensure_pipeline_dir, extract_domain, normalize_url
from src.quality.issue_diagnosis import NLIScorer, diagnose_claim_issues
from src.quality.scorers import (
    score_cross_modal_consistency,
    score_factual_sufficiency,
    score_relevance,
    score_source_credibility,
)
from src.retrieval.visual_retrieval import SigLIPEncoder, _safe_open_image


def compute_composite_quality(q_rel: float, q_suf: float, q_cred: float, q_cmc: float, has_claim_image: bool) -> float:
    """Compute Stage 5 composite evidence quality weight w_i in [0, 1]."""
    if has_claim_image:
        w = 0.38 * q_rel + 0.24 * q_suf + 0.20 * q_cred + 0.18 * q_cmc
    else:
        # Renormalize text-only weights cleanly
        w = (0.38 * q_rel + 0.24 * q_suf + 0.20 * q_cred) / 0.82
    return round(max(0.0, min(1.0, w)), 6)


def run_quality_and_diagnosis_pipeline(
    split: str,
    hybrid_jsonl: Path,
    top_m_select: int = 5,
    min_rel_filter: float = 0.18,
    force: bool = False,
    siglip_image_related_csv: Path | None = None,
) -> dict:
    """Execute Stages 3, 4, and 5 for a split and save aggregated bundles + claim diagnostics."""
    cfg = SPLIT_CONFIG[split]
    pipe_dir = ensure_pipeline_dir()
    out_dir = pipe_dir / "quality"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_jsonl = out_dir / f"stage3_5_quality_bundle_{split}.jsonl"
    diag_csv = out_dir / f"stage3_5_claim_diagnostics_{split}.csv"
    summary_path = out_dir / f"stage3_5_{split}_summary.json"
    siglip_source = None
    if siglip_image_related_csv is not None:
        if not siglip_image_related_csv.is_file():
            raise FileNotFoundError(siglip_image_related_csv)
        siglip_stat = siglip_image_related_csv.stat()
        siglip_source = {
            "path": str(siglip_image_related_csv.resolve()),
            "size": siglip_stat.st_size,
            "mtime_ns": siglip_stat.st_mtime_ns,
        }

    if bundle_jsonl.exists() and diag_csv.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed") and existing.get("siglip_source") == siglip_source:
            print(f"[Quality:{split}] Using cached output: {bundle_jsonl}")
            return existing

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    # Load Stage 1 availability
    avail_map: dict[int, dict] = {}
    avail_csv = pipe_dir / f"stage1_availability_{split}.csv"
    with avail_csv.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            avail_map[int(row["claim_id"])] = row

    # Load Stage 2 visual summary if present
    vis_map: dict[int, dict] = {}
    vis_csv = pipe_dir / "visual_retrieval" / f"visual_{split}_siglip_base_patch16_384_claim_summary.csv"
    if vis_csv.exists():
        with vis_csv.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                vis_map[int(row["claim_id"])] = row

    # Load Stage 2 hybrid retrieved evidence
    cand_by_claim: dict[int, list[dict]] = defaultdict(list)
    with hybrid_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cand_by_claim[int(rec["claim_id"])].append(rec)

    siglip_by_claim: dict[int, list[dict]] = defaultdict(list)
    if siglip_image_related_csv is not None:
        with siglip_image_related_csv.open("r", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                chunk_text = (row.get("retrieved_chunk") or "").strip()
                if not chunk_text:
                    continue
                claim_id = int(row["claim_id"])
                if claim_id < 0 or claim_id >= len(claims):
                    raise ValueError(
                        f"SigLIP retrieval contains unknown claim ID {claim_id}."
                    )
                siglip_by_claim[claim_id].append({
                    "record_id": int(row["record_id"]),
                    "url": row["url"],
                    "normalized_url": row["normalized_url"],
                    "collection": "image_related_text",
                    "url_rank": int(row["url_rank"]),
                    "url_score": float(row["url_score"]),
                    "chunk_similarity": float(row["chunk_similarity"]),
                    "evidence_text": chunk_text,
                })

    nli = NLIScorer()
    try:
        siglip = SigLIPEncoder()
        siglip_available = siglip.available
    except Exception as exc:
        print(f"[Quality:{split}] SigLIP unavailable ({exc}); skipping SigLIP text-image similarity.")
        siglip = None
        siglip_available = False

    # Pre-encode claim images once for claim_image <-> evidence_text SigLIP consistency
    claim_img_vecs: dict[int, object] = {}
    if siglip_available and siglip is not None:
        for cid, item in enumerate(claims):
            imgs = []
            for name in item.get("claim_images", []) or []:
                im = _safe_open_image(CLAIM_IMAGES_DIR / name)
                if im is not None:
                    imgs.append(im)
            if imgs:
                claim_img_vecs[cid] = siglip.encode_images(imgs[:1])[0]

    # Load decomposed factual components if available
    comp_map: dict[int, list[dict]] = {}
    q_path = pipe_dir / f"questions_{split}.jsonl"
    if q_path.is_file():
        with q_path.open("r", encoding="utf-8") as fq:
            for line in fq:
                q_rec = json.loads(line)
                comp_map[int(q_rec["claim_id"])] = q_rec.get("components", {}).get("components", [])

    diag_rows: list[dict] = []
    issue_counts: dict[str, int] = defaultdict(int)

    with bundle_jsonl.open("w", encoding="utf-8") as f_bundle:
        for cid, item in enumerate(claims):
            claim_text = item.get("claim_text", "")
            avail = avail_map.get(cid, {})
            vis = vis_map.get(cid, {})
            has_claim_img = bool(int(avail.get("has_claim_image", 0)))
            cands = sorted(cand_by_claim.get(cid, []), key=lambda x: int(x["rank"]))
            next_rank = max((int(candidate["rank"]) for candidate in cands), default=0)
            for candidate in siglip_by_claim.get(cid, []):
                next_rank += 1
                cands.append({
                    "record_id": candidate["record_id"],
                    "rank": next_rank,
                    "url": candidate["url"],
                    "normalized_url": candidate["normalized_url"],
                    "collection": candidate["collection"],
                    "bm25_score": 0.0,
                    "dense_score": candidate["url_score"],
                    "rerank_score": 0.0,
                    "retrieval_source": "siglip_image_related",
                    "siglip_url_rank": candidate["url_rank"],
                    "siglip_url_score": candidate["url_score"],
                    "siglip_chunk_similarity": candidate["chunk_similarity"],
                    "evidence_text": candidate["evidence_text"],
                })

            # Batch NLI + SigLIP text encodings for this claim's candidates
            premises = [(c.get("evidence_text") or "")[:1400] for c in cands]
            nli_outs = nli.predict_batch(premises, [claim_text] * len(cands), batch_size=16) if cands else []

            siglip_sims: list[float | None] = [None] * len(cands)
            if siglip_available and siglip is not None and cid in claim_img_vecs and cands:
                ev_t_vecs = siglip.encode_texts([p[:280] for p in premises], batch_size=16)
                raw_sims = (ev_t_vecs @ claim_img_vecs[cid]).tolist()
                siglip_sims = [float(s) for s in raw_sims]

            scored_items: list[dict] = []
            has_siglip_visuals = vis.get("encoder") == "siglip" and siglip_available
            c_it_sim = (
                float(vis["claim_img_text_sim_max"])
                if has_siglip_visuals and int(vis.get("claim_images_encoded", 0)) > 0
                else None
            )
            top1_ii = (
                float(vis["top1_image_image_similarity"])
                if has_siglip_visuals and int(vis.get("ev_images_unique_encoded", 0)) > 0
                else None
            )

            claim_comps = comp_map.get(cid)
            for c, nli_res, c_ev_sim in zip(cands, nli_outs, siglip_sims):
                q_rel = score_relevance(c)
                q_suf, suf_stats = score_factual_sufficiency(claim_text, c.get("evidence_text", ""), components=claim_comps)
                q_cred, tier = score_source_credibility(c.get("url"), c.get("evidence_text", ""))
                q_cmc = score_cross_modal_consistency(
                    has_claim_image=has_claim_img,
                    claim_img_text_sim=c_it_sim,
                    top1_image_image_similarity=top1_ii,
                    siglip_claim_img_ev_text_sim=c_ev_sim,
                    collection=c.get("collection", ""),
                )
                comp_w = compute_composite_quality(q_rel, q_suf, q_cred, q_cmc, has_claim_img)

                enriched = {
                    "record_id": c["record_id"],
                    "orig_rank": c["rank"],
                    "url": c.get("url", ""),
                    "normalized_url": normalize_url(c.get("url")) or "",
                    "domain": extract_domain(c.get("url")),
                    "source_tier": tier,
                    "collection": c.get("collection", ""),
                    "retrieval_source": c.get("retrieval_source", "hybrid"),
                    "siglip_url_rank": c.get("siglip_url_rank"),
                    "siglip_url_score": c.get("siglip_url_score"),
                    "siglip_chunk_similarity": c.get("siglip_chunk_similarity"),
                    "q_relevance": q_rel,
                    "q_sufficiency": q_suf,
                    "q_credibility": q_cred,
                    "q_cross_modal": q_cmc,
                    "quality_weight": comp_w,
                    "nli_entailment": round(nli_res["entailment"], 6),
                    "nli_contradiction": round(nli_res["contradiction"], 6),
                    "nli_neutral": round(nli_res["neutral"], 6),
                    "keyword_coverage": suf_stats["keyword_coverage"],
                    "word_count": suf_stats["word_count"],
                    "evidence_text": (c.get("evidence_text") or "")[:2000],
                }
                scored_items.append(enriched)

            # Stage 5 Filtering, Diversity-Aware & Contradiction-Preserving Top-M Selection
            filtered = [e for e in scored_items if e["q_relevance"] >= min_rel_filter]
            if not filtered and scored_items:
                filtered = scored_items[:top_m_select]

            filtered.sort(key=lambda x: x["quality_weight"], reverse=True)
            selected: list[dict] = []
            seen_urls: set[str] = set()
            for e in filtered:
                u_key = e["normalized_url"] or f"rec_{e['record_id']}"
                if u_key in seen_urls:
                    continue
                seen_urls.add(u_key)
                selected.append(e)
                if len(selected) >= top_m_select:
                    break

            # Design Consideration #5: preserve relevant contradictory evidence so
            # Conflicting Evidence signals are not silently dropped by top-M truncation.
            if selected and len(filtered) > len(selected):
                has_ent = any(e["nli_entailment"] >= 0.45 for e in selected)
                has_con = any(e["nli_contradiction"] >= 0.45 for e in selected)
                opposing_cand = None
                if has_ent and not has_con:
                    cands_opp = [
                        e for e in filtered
                        if e not in selected and (e["normalized_url"] or f"rec_{e['record_id']}") not in seen_urls and e["nli_contradiction"] >= 0.45
                    ]
                    if cands_opp:
                        opposing_cand = cands_opp[0]
                elif has_con and not has_ent:
                    cands_opp = [
                        e for e in filtered
                        if e not in selected and (e["normalized_url"] or f"rec_{e['record_id']}") not in seen_urls and e["nli_entailment"] >= 0.45
                    ]
                    if cands_opp:
                        opposing_cand = cands_opp[0]
                if opposing_cand is not None:
                    if len(selected) >= top_m_select:
                        selected[-1] = opposing_cand
                    else:
                        selected.append(opposing_cand)

            weight_sum = sum(e["quality_weight"] for e in selected) or 1.0
            for idx, e in enumerate(selected, start=1):
                e["selected_rank"] = idx
                e["normalized_weight"] = round(e["quality_weight"] / weight_sum, 6)

            # Stage 4 Issue Diagnosis over scored candidates
            diag = diagnose_claim_issues(item, avail, scored_items, vis)
            for iss in diag["active_issues"]:
                issue_counts[iss] += 1

            bundle_record = {
                "claim_id": cid,
                "label": item.get("label", ""),
                "claim_text": claim_text,
                "availability_status": avail.get("availability_status", ""),
                "diagnosis": diag,
                "selected_evidence": selected,
            }
            f_bundle.write(json.dumps(bundle_record, ensure_ascii=False) + "\n")

            diag_rows.append({
                "claim_id": cid,
                "label": item.get("label", ""),
                "availability_status": avail.get("availability_status", ""),
                "num_candidates": len(scored_items),
                "num_selected": len(selected),
                "mean_q_rel": round(sum(e["q_relevance"] for e in selected) / max(len(selected), 1), 6),
                "mean_q_suf": round(sum(e["q_sufficiency"] for e in selected) / max(len(selected), 1), 6),
                "mean_q_cred": round(sum(e["q_credibility"] for e in selected) / max(len(selected), 1), 6),
                "mean_q_cmc": round(sum(e["q_cross_modal"] for e in selected) / max(len(selected), 1), 6),
                "mean_quality_weight": round(sum(e["quality_weight"] for e in selected) / max(len(selected), 1), 6),
                "weighted_nli_entail": round(sum(e["normalized_weight"] * e["nli_entailment"] for e in selected), 6),
                "weighted_nli_contra": round(sum(e["normalized_weight"] * e["nli_contradiction"] for e in selected), 6),
                "weighted_nli_neutral": round(sum(e["normalized_weight"] * e["nli_neutral"] for e in selected), 6),
                **{k: v for k, v in diag.items() if k != "active_issues"},
                "active_issues": "|".join(diag["active_issues"]),
            })

            if (cid + 1) % 50 == 0 or (cid + 1) == len(claims):
                print(f"[Quality:{split}] Scored & diagnosed {cid + 1}/{len(claims)} claims")

    with diag_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        writer.writeheader()
        writer.writerows(diag_rows)

    summary = {
        "completed": True,
        "split": split,
        "siglip_source": siglip_source,
        "siglip_chunks_added": sum(len(rows) for rows in siglip_by_claim.values()),
        "claims_processed": len(claims),
        "issue_flag_counts": dict(issue_counts),
        "mean_selected_quality": round(sum(r["mean_quality_weight"] for r in diag_rows) / max(len(diag_rows), 1), 6),
        "bundle_jsonl": str(bundle_jsonl),
        "diagnostics_csv": str(diag_csv),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
