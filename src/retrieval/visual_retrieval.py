"""Stage 2: Visual Evidence Retrieval using perceptual dHash + SigLIP.

Retrieves top-K visual evidence images per claim by combining:
1. Perceptual dHash similarity (exact/near-duplicate reverse-image match)
2. SigLIP image-to-image cosine similarity: sim(claim_image, ev_image)
3. SigLIP text-to-image cosine similarity: sim(claim_text, ev_image)
Also caches claim-level cross-modal baseline sim(claim_image, claim_text) for Stage 3/4.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from transformers import SiglipModel, SiglipProcessor

from src.config import CLAIM_IMAGES_DIR, IMAGE_EXTENSIONS, SPLIT_CONFIG, ensure_pipeline_dir

ImageFile.LOAD_TRUNCATED_IMAGES = True

SIGLIP_MODEL_NAME = "google/siglip-base-patch16-384"
MODEL_TAG = "siglip_base_patch16_384"
MIN_IMAGE_DIM = 48
FALLBACK_EMBEDDING_DIM = 512


def compute_dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Compute 64-bit difference hash as boolean array for fast near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


def dhash_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """Normalized Hamming similarity in [0, 1] between two 64-bit dHashes."""
    return float(1.0 - np.mean(h1 != h2))


def _pooled_features(output: object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooled = getattr(output, "pooler_output", None)
    if isinstance(pooled, torch.Tensor):
        return pooled
    if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
        return output[1]
    raise TypeError(f"Unsupported SigLIP feature output: {type(output).__name__}")


class SigLIPEncoder:
    """SigLIP encoder with a clearly-labelled PIL/NumPy fallback when weights are unavailable."""

    def __init__(self, model_name: str = SIGLIP_MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.available = False
        self.embedding_dim = FALLBACK_EMBEDDING_DIM
        try:
            try:
                self.processor = SiglipProcessor.from_pretrained(model_name, local_files_only=True)
                self.model = SiglipModel.from_pretrained(model_name, local_files_only=True).to(self.device)
            except Exception:
                self.processor = SiglipProcessor.from_pretrained(model_name)
                self.model = SiglipModel.from_pretrained(model_name).to(self.device)
            self.model.eval()
            self.embedding_dim = int(
                getattr(self.model.config, "projection_size", FALLBACK_EMBEDDING_DIM)
            )
            self.available = True
        except Exception as exc:
            print(f"[Visual] SigLIP '{model_name}' unavailable ({exc}); using dHash + color-histogram fallback.")
            self.processor = None
            self.model = None

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        if not self.available:
            return np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:300] for t in texts[i : i + batch_size]]
            inputs = self.processor(
                text=batch,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
            ).to(self.device)
            feats = _pooled_features(self.model.get_text_features(**inputs))
            feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            self.embedding_dim = int(feats.shape[-1])
            vecs.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(vecs)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 24) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        if not self.available:
            # 512-d L2-normalized RGB histogram fallback
            vecs: list[np.ndarray] = []
            for img in images:
                small = img.resize((16, 16), Image.Resampling.BILINEAR)
                arr = np.asarray(small, dtype=np.float32) / 255.0
                hist_parts = [np.histogram(arr[:, :, c], bins=16, range=(0.0, 1.0))[0] for c in range(3)]
                vec = np.zeros(FALLBACK_EMBEDDING_DIM, dtype=np.float32)
                raw = np.concatenate(hist_parts).astype(np.float32)
                vec[: len(raw)] = raw
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec /= norm
                vecs.append(vec)
            return np.vstack(vecs)
        vecs = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            feats = _pooled_features(self.model.get_image_features(**inputs))
            feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            self.embedding_dim = int(feats.shape[-1])
            vecs.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(vecs)


def _safe_open_image(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as img:
            if min(img.size) < MIN_IMAGE_DIM:
                return None
            return img.convert("RGB")
    except Exception:
        return None


def run_visual_retrieval(
    split: str,
    top_k: int = 10,
    max_evidence_images_per_claim: int | None = None,
    force: bool = False,
    encoder: SigLIPEncoder | None = None,
) -> dict:
    """Run resumable claim-ID-restricted visual retrieval + claim cross-modal baseline."""
    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir() / "visual_retrieval"
    cache_dir = out_dir / f"cache_{split}_{MODEL_TAG}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"visual_{split}_{MODEL_TAG}_top{top_k}.csv"
    claim_stats_csv = out_dir / f"visual_{split}_{MODEL_TAG}_claim_summary.csv"
    summary_path = out_dir / f"visual_{split}_{MODEL_TAG}_summary.json"

    if out_csv.exists() and claim_stats_csv.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"[Visual:{split}] Using cached output: {out_csv}")
            return existing

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    encoder = encoder or SigLIPEncoder()
    claim_text_vecs = encoder.encode_texts([c.get("claim_text", "") for c in claims], batch_size=32)

    img_root: Path = cfg["image_evidence_dir"]
    visual_rows: list[dict] = []
    claim_summary_rows: list[dict] = []

    for claim_id, item in enumerate(claims):
        claim_cache = cache_dir / f"claim_{claim_id}.json"
        if claim_cache.exists() and not force:
            with claim_cache.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            visual_rows.extend(cached["top_rows"])
            claim_summary_rows.append(cached["claim_summary"])
            continue

        q_text_vec = claim_text_vecs[claim_id]

        # Load claim images
        claim_imgs: list[Image.Image] = []
        claim_hashes: list[np.ndarray] = []
        for name in item.get("claim_images", []) or []:
            img = _safe_open_image(CLAIM_IMAGES_DIR / name)
            if img is not None:
                claim_imgs.append(img)
                claim_hashes.append(compute_dhash(img))

        claim_img_vecs = encoder.encode_images(claim_imgs) if claim_imgs else np.zeros((0, encoder.embedding_dim), dtype=np.float32)

        if len(claim_img_vecs) > 0:
            c_img_txt_sims = (claim_img_vecs @ q_text_vec).tolist()
            claim_img_text_sim_max = float(max(c_img_txt_sims))
            claim_img_text_sim_mean = float(np.mean(c_img_txt_sims))
        else:
            claim_img_text_sim_max = 0.0
            claim_img_text_sim_mean = 0.0

        # Load evidence images for this claim, deduplicating exact dHashes
        ev_folder = img_root / str(claim_id)
        ev_files = []
        if ev_folder.is_dir():
            ev_files = sorted(
                (p for p in ev_folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
            )

        ev_imgs: list[Image.Image] = []
        ev_meta: list[tuple[str, np.ndarray]] = []
        seen_hashes: set[bytes] = set()
        skipped_small_or_bad = 0
        skipped_dup_hash = 0

        for p in ev_files:
            img = _safe_open_image(p)
            if img is None:
                skipped_small_or_bad += 1
                continue
            dh = compute_dhash(img)
            key = dh.tobytes()
            if key in seen_hashes:
                skipped_dup_hash += 1
                continue
            seen_hashes.add(key)
            ev_imgs.append(img)
            ev_meta.append((p.name, dh))

        # When capping for CPU speed, pre-rank by dHash similarity to claim image(s)
        # so exact/near-duplicate reverse-image evidence is never dropped.
        if max_evidence_images_per_claim and len(ev_imgs) > max_evidence_images_per_claim:
            if claim_hashes:
                ranked_idx = sorted(
                    range(len(ev_imgs)),
                    key=lambda idx: max(dhash_similarity(ev_meta[idx][1], ch) for ch in claim_hashes),
                    reverse=True,
                )
            else:
                ranked_idx = list(range(len(ev_imgs)))
            keep_idx = ranked_idx[:max_evidence_images_per_claim]
            ev_imgs = [ev_imgs[idx] for idx in keep_idx]
            ev_meta = [ev_meta[idx] for idx in keep_idx]

        top_rows: list[dict] = []
        if ev_imgs:
            ev_vecs = encoder.encode_images(ev_imgs, batch_size=24)
            txt_sims = (ev_vecs @ q_text_vec).astype(float)

            if len(claim_img_vecs) > 0:
                img_sim_matrix = ev_vecs @ claim_img_vecs.T
                img_sims = np.max(img_sim_matrix, axis=1).astype(float)
                dhash_sims = [
                    max(dhash_similarity(dh, ch) for ch in claim_hashes)
                    for _, dh in ev_meta
                ]
            else:
                img_sims = np.zeros(len(ev_imgs), dtype=float)
                dhash_sims = [0.0] * len(ev_imgs)

            scored = []
            for idx, (fname, _) in enumerate(ev_meta):
                sim_ii = float(img_sims[idx])
                sim_ti = float(txt_sims[idx])
                sim_dh = float(dhash_sims[idx])
                combined = 0.55 * sim_ii + 0.30 * sim_ti + 0.15 * sim_dh
                scored.append((combined, sim_ii, sim_ti, sim_dh, fname))

            scored.sort(key=lambda x: x[0], reverse=True)
            for rank, (comb, sim_ii, sim_ti, sim_dh, fname) in enumerate(scored[:top_k], start=1):
                top_rows.append({
                    "split": split,
                    "claim_id": claim_id,
                    "rank": rank,
                    "image_file": fname,
                    "combined_visual_score": round(comb, 6),
                    "image_image_similarity": round(sim_ii, 6),
                    "text_image_similarity": round(sim_ti, 6),
                    "dhash_sim": round(sim_dh, 6),
                })

        claim_summary = {
            "split": split,
            "claim_id": claim_id,
            "claim_images_encoded": len(claim_imgs),
            "ev_images_raw": len(ev_files),
            "ev_images_unique_encoded": len(ev_imgs),
            "skipped_small_or_bad": skipped_small_or_bad,
            "skipped_dup_hash": skipped_dup_hash,
            "claim_img_text_sim_max": round(claim_img_text_sim_max, 6),
            "claim_img_text_sim_mean": round(claim_img_text_sim_mean, 6),
            "top1_visual_combined": top_rows[0]["combined_visual_score"] if top_rows else 0.0,
            "top1_image_image_similarity": top_rows[0]["image_image_similarity"] if top_rows else 0.0,
            "top1_text_image_similarity": top_rows[0]["text_image_similarity"] if top_rows else 0.0,
            "encoder": "siglip" if encoder.available else "color_histogram_fallback",
            "top1_dhash_sim": top_rows[0]["dhash_sim"] if top_rows else 0.0,
        }

        with claim_cache.open("w", encoding="utf-8") as f:
            json.dump({"claim_summary": claim_summary, "top_rows": top_rows}, f)

        visual_rows.extend(top_rows)
        claim_summary_rows.append(claim_summary)
        if (claim_id + 1) % 25 == 0 or (claim_id + 1) == len(claims):
            print(f"[Visual:{split}] Processed {claim_id + 1}/{len(claims)} claims")

    if visual_rows:
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(visual_rows[0].keys()))
            writer.writeheader()
            writer.writerows(visual_rows)

    with claim_stats_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(claim_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(claim_summary_rows)

    summary = {
        "completed": True,
        "split": split,
        "model": SIGLIP_MODEL_NAME,
        "encoder": "siglip" if encoder.available else "color_histogram_fallback",
        "top_k": top_k,
        "claims_processed": len(claim_summary_rows),
        "visual_rows_written": len(visual_rows),
        "mean_top1_image_image_similarity": float(np.mean([r["top1_image_image_similarity"] for r in claim_summary_rows])),
        "mean_claim_img_text_sim": float(np.mean([r["claim_img_text_sim_max"] for r in claim_summary_rows])),
        "output_csv": str(out_csv),
        "claim_summary_csv": str(claim_stats_csv),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
