"""SynPhrase Training & Ablation Engine (Google Colab / Local PyTorch).

Supports:
  - Stage 1 (Self-supervised pretraining): Masked Gene-Word Modeling (MGWM) +
    Cis-Regulatory Cohesion InfoNCE (adjacent/syntenic pairs vs distance-matched negatives).
  - Stage 2 (BGC & Phrase fine-tuning): Per-gene BIO boundary tagging + binary BGC score
    + multi-class product head, with explicit hard-negative weighting.
  - Strict ablation presets matching docs/SYNPHRASE_TOPJOURNAL_PLAN.md:
      B2_pfam_only, B3_no_cnn, B4_no_cis, B5_full
  - 5-Gate hygiene: SHA-256 manifest logging, zero-NaN guard, AMP fallback,
    atomic DONE.json + best.pt persistence, skip-on-complete resume for Colab.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from synphrase_model import (
    SynPhraseConfig,
    SynPhraseModel,
    count_parameters,
    info_nce_cohesion_loss,
)

V2_DILATIONS = (1, 2, 4, 8, 16, 32, 64)  # Receptive field = 11 + 4*127 = 519 bp inside 1024 bp promoter

ABLATION_PRESETS: Dict[str, dict] = {
    # v1 presets (preserved verbatim for backward compatibility with running v1 checkpoints)
    "B2_pfam_only": dict(use_cis_cnn=False, use_phrase_cnn=False, use_geometry=False, use_cluster_id=False),
    "B3_no_cnn":    dict(use_cis_cnn=False, use_phrase_cnn=False, use_geometry=True,  use_cluster_id=True),
    "B4_no_cis":    dict(use_cis_cnn=False, use_phrase_cnn=True,  use_geometry=True,  use_cluster_id=True),
    "B5_cis_only":  dict(use_cis_cnn=True,  use_phrase_cnn=False, use_geometry=True,  use_cluster_id=True),
    "B5_full":      dict(use_cis_cnn=True,  use_phrase_cnn=True,  use_geometry=True,  use_cluster_id=True),
    # v2 clean cluster-free 2x2 presets (eliminates 112k discrete cluster_id OOV collapse; 519bp Cis-CNN RF)
    "V2_pfam_base": dict(use_cis_cnn=False, use_phrase_cnn=False, use_geometry=True,  use_cluster_id=False),
    "V2_phrase":    dict(use_cis_cnn=False, use_phrase_cnn=True,  use_geometry=True,  use_cluster_id=False),
    "V2_cis":       dict(use_cis_cnn=True,  use_phrase_cnn=False, use_geometry=True,  use_cluster_id=False, cis_dilations=V2_DILATIONS),
    "V2_full":      dict(use_cis_cnn=True,  use_phrase_cnn=True,  use_geometry=True,  use_cluster_id=False, cis_dilations=V2_DILATIONS),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GeneSentenceNPZDataset(Dataset):
    """Loads pre-tokenized chromosome sentence windows from a single .npz shard.

    Expected keys:
      domain_ids:   [N, L, M] int32   (0=PAD, 1=NO_DOMAIN, 2=MASK, 3..=domains)
      cluster_ids:  [N, L]    int32   (0=PAD, 1=UNK, 2=MASK, 3..=homology clusters)
      gene_mask:    [N, L]    bool
      geom:         [N, L, 7] float32
      cis_dna_idx:  [N, L, W] uint8   (0=A, 1=C, 2=G, 3=T, 4=N/mask) -> expanded to 4-ch on device
      Optional (Stage 2):
        bio_tags:   [N, L]    int64   (0=O, 1=B, 2=I)
        bgc_bin:    [N, L]    float32 (0/1)
        bgc_cls:    [N, L]    int64   (0=non-BGC, 1..C)
        sample_wt:  [N, L]    float32 (hard-negative up-weighting)
      Optional (Pretraining pairs):
        pos_pairs:  [N, P, 2] int32   (local indices inside [0..L-1], -1=pad)
    """

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = npz_path
        data = np.load(npz_path)
        self.domain_ids = data["domain_ids"]
        self.cluster_ids = data["cluster_ids"]
        self.gene_mask = data["gene_mask"].astype(bool)
        self.geom = data["geom"].astype(np.float32)
        self.cis_dna_idx = data["cis_dna_idx"] if "cis_dna_idx" in data else None
        self.bio_tags = data["bio_tags"] if "bio_tags" in data else None
        self.bgc_bin = data["bgc_bin"].astype(np.float32) if "bgc_bin" in data else None
        self.bgc_cls = data["bgc_cls"] if "bgc_cls" in data else None
        self.sample_wt = data["sample_wt"].astype(np.float32) if "sample_wt" in data else None
        self.pos_pairs = data["pos_pairs"] if "pos_pairs" in data else None
        self.prot_emb = data["prot_emb"].astype(np.float32) if "prot_emb" in data else None

    def __len__(self) -> int:
        return int(self.domain_ids.shape[0])

    def __getitem__(self, idx: int) -> dict:
        item = {
            "domain_ids": torch.from_numpy(self.domain_ids[idx].astype(np.int64)),
            "cluster_ids": torch.from_numpy(self.cluster_ids[idx].astype(np.int64)),
            "gene_mask": torch.from_numpy(self.gene_mask[idx]),
            "geom": torch.from_numpy(self.geom[idx]),
        }
        if self.prot_emb is not None:
            item["prot_emb"] = torch.from_numpy(self.prot_emb[idx])
        if self.cis_dna_idx is not None:
            # Keep compact uint8 (1B/base vs 8B int64 => 8x less RAM & PCIe bandwidth)
            item["cis_dna_idx"] = torch.from_numpy(self.cis_dna_idx[idx])
        if self.bio_tags is not None:
            item["bio_tags"] = torch.from_numpy(self.bio_tags[idx].astype(np.int64))
        if self.bgc_bin is not None:
            item["bgc_bin"] = torch.from_numpy(self.bgc_bin[idx])
        if self.bgc_cls is not None:
            item["bgc_cls"] = torch.from_numpy(self.bgc_cls[idx].astype(np.int64))
        if self.sample_wt is not None:
            item["sample_wt"] = torch.from_numpy(self.sample_wt[idx])
        if self.pos_pairs is not None:
            item["pos_pairs"] = torch.from_numpy(self.pos_pairs[idx].astype(np.int64))
        return item


def idx_to_onehot4(dna_idx: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert [B, L, W] uint8/int (0=A,1=C,2=G,3=T,4=N) -> [B, L, 4, W] with all-zero for N."""
    idx_l = dna_idx.to(torch.long) if dna_idx.dtype != torch.long else dna_idx
    valid = idx_l < 4
    safe = idx_l.clamp(max=3)
    oh = F.one_hot(safe, num_classes=4).to(dtype)  # [B, L, W, 4]
    oh = oh * valid.unsqueeze(-1).to(dtype)
    return oh.permute(0, 1, 3, 2).contiguous()  # [B, L, 4, W]


def apply_mlm_mask(
    domain_ids: torch.Tensor,
    cluster_ids: torch.Tensor,
    gene_mask: torch.Tensor,
    use_cluster_id: bool,
    mask_prob: float = 0.15,
    mask_token_id: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly mask 15% of valid genes (80% [MASK], 10% unchanged, 10% keep for target)."""
    B, L = gene_mask.shape
    device = gene_mask.device
    rand = torch.rand((B, L), device=device)
    chosen = (rand < mask_prob) & gene_mask
    if not bool(chosen.any()):
        # Ensure at least 1 masked token per batch for stable loss
        valid_pos = gene_mask.nonzero(as_tuple=False)
        if valid_pos.shape[0] > 0:
            chosen[valid_pos[0, 0], valid_pos[0, 1]] = True

    labels = cluster_ids.clone() if use_cluster_id else domain_ids[:, :, 0].clone()
    labels = labels.masked_fill(~chosen, -100)

    replace_mask = chosen & (torch.rand((B, L), device=device) < 0.8)
    m_dom = domain_ids.clone()
    m_clu = cluster_ids.clone()
    if replace_mask.any():
        m_dom[replace_mask] = 0
        m_dom[replace_mask, 0] = mask_token_id
        m_clu[replace_mask] = mask_token_id
    return m_dom, m_clu, labels, chosen


def compute_binary_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact threshold-sweep AUPRC without fragile edge-case NaNs."""
    y_true = y_true.astype(np.int64)
    pos = int(y_true.sum())
    if pos == 0 or pos == len(y_true):
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt)
    fp = np.cumsum(1 - yt)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / float(pos)
    # Step-wise average precision (matches sklearn average_precision_score)
    ap = float(np.sum((recall - np.concatenate(([0.0], recall[:-1]))) * precision))
    return ap


def make_synthetic_smoke_npz(path: Path, n: int = 32, L: int = 24, M: int = 4, W: int = 256) -> None:
    """Creates a synthetic SOFTWARE_SMOKE dataset (never used for real science claims)."""
    rng = np.random.default_rng(20261227)
    domain_ids = rng.integers(3, 180, size=(n, L, M), dtype=np.int32)
    cluster_ids = rng.integers(3, 550, size=(n, L), dtype=np.int32)
    gene_mask = np.ones((n, L), dtype=bool)
    gene_mask[:, -2:] = False
    domain_ids[~gene_mask] = 0
    cluster_ids[~gene_mask] = 0
    geom = rng.normal(size=(n, L, 7)).astype(np.float32)
    cis_dna_idx = rng.integers(0, 5, size=(n, L, W), dtype=np.uint8)
    bio_tags = np.zeros((n, L), dtype=np.int64)
    bgc_bin = np.zeros((n, L), dtype=np.float32)
    bgc_cls = np.zeros((n, L), dtype=np.int64)
    for i in range(n):
        s = int(rng.integers(2, L - 9))
        e = s + int(rng.integers(3, 6))
        bio_tags[i, s] = 1
        bio_tags[i, s + 1 : e] = 2
        bgc_bin[i, s:e] = 1.0
        bgc_cls[i, s:e] = int(rng.integers(1, 5))
    pos_pairs = np.full((n, 4, 2), -1, dtype=np.int32)
    for i in range(n):
        for p in range(4):
            a = int(rng.integers(0, L - 4))
            pos_pairs[i, p] = [a, a + 1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        domain_ids=domain_ids,
        cluster_ids=cluster_ids,
        gene_mask=gene_mask,
        geom=geom,
        cis_dna_idx=cis_dna_idx,
        bio_tags=bio_tags,
        bgc_bin=bgc_bin,
        bgc_cls=bgc_cls,
        pos_pairs=pos_pairs,
    )


def filter_nonoverlap_divergent_pairs(
    pos_pairs: torch.Tensor, geom: torch.Tensor, cis_len: int
) -> tuple[list[torch.Tensor], int]:
    """Fully vectorized filter dropping adjacent divergent (-/+) overlapping 5' cis pairs.

    Zero Python loops / zero .item() CUDA sync stalls during batching.
    geom channels: [is_plus, is_minus, log1p(left_gap), log1p(right_gap), log1p(cds), tandem, valid_frac]
    """
    B, L, _ = geom.shape
    a = pos_pairs[:, :, 0]
    c = pos_pairs[:, :, 1]
    valid = (a >= 0) & (c >= 0) & (a < L) & (c < L) & (a != c)
    lo = torch.minimum(a, c).clamp(min=0, max=max(0, L - 1))
    hi = torch.maximum(a, c).clamp(min=0, max=max(0, L - 1))
    b_idx = torch.arange(B, device=geom.device).unsqueeze(1).expand_as(lo)
    lo_minus = geom[b_idx, lo, 1] > 0.5
    hi_plus = geom[b_idx, hi, 0] > 0.5
    right_gap = torch.expm1(geom[b_idx, lo, 3].float())
    is_div_overlap = valid & ((hi - lo) == 1) & lo_minus & hi_plus & (right_gap < (2.0 * float(cis_len)))
    keep = valid & (~is_div_overlap)
    n_dropped = int(is_div_overlap.sum().item())
    if not bool(keep.any()):
        return [], n_dropped
    offsets = (torch.arange(B, device=geom.device, dtype=torch.long) * L).unsqueeze(1)
    pairs_flat = torch.stack([a[keep].long() + offsets.expand_as(a)[keep], c[keep].long() + offsets.expand_as(c)[keep]], dim=-1)
    return [pairs_flat], n_dropped


def split_stratified_inner_val(ds: GeneSentenceNPZDataset, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Split train_npz into disjoint inner_train / inner_val stratified by positive-containing windows.

    Keeps the held-out botanical-order val_npz 100% blind during checkpoint epoch selection.
    """
    n = len(ds)
    if n < 6 or val_frac <= 0.0:
        return list(range(n)), []
    rng = random.Random(seed + 1777)
    if ds.bgc_bin is not None:
        pos_idx = [i for i in range(n) if float(ds.bgc_bin[i].sum()) > 0.0]
        neg_idx = [i for i in range(n) if float(ds.bgc_bin[i].sum()) == 0.0]
    else:
        pos_idx, neg_idx = [], list(range(n))
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    if len(pos_idx) < 2:
        # Cannot reserve a positive inner-val window without starving training
        return list(range(n)), []
    n_vp = max(1, min(len(pos_idx) - 1, int(round(len(pos_idx) * val_frac))))
    n_vn = max(1, min(len(neg_idx) - 1, int(round(len(neg_idx) * val_frac)))) if len(neg_idx) >= 2 else 0
    val_ids = sorted(pos_idx[:n_vp] + neg_idx[:n_vn])
    val_set = set(val_ids)
    tr_ids = [i for i in range(n) if i not in val_set]
    return tr_ids, val_ids


def save_atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_training(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    done_file = out_dir / "DONE.json"
    if done_file.exists() and not args.overwrite:
        print(f"[SKIP] Completed run found: {done_file}")
        return json.loads(done_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = (device.type == "cuda" and not args.no_amp)
    print(f"[RUN] stage={args.stage} preset={args.preset} seed={args.seed} device={device} amp={use_amp}")

    train_path = Path(args.train_npz)
    val_path = Path(args.val_npz)
    if args.smoke:
        make_synthetic_smoke_npz(train_path, n=24, L=24, M=4, W=args.cis_len)
        make_synthetic_smoke_npz(val_path, n=12, L=24, M=4, W=args.cis_len)

    train_ds = GeneSentenceNPZDataset(train_path)
    val_ds = GeneSentenceNPZDataset(val_path)
    selection_mode = args.selection_mode
    inner_val_loader = None
    n_inner_train, n_inner_val = len(train_ds), 0
    dl_kw = dict(num_workers=2 if (device.type == "cuda" and os.name != "nt") else 0, pin_memory=(device.type == "cuda"))
    if args.stage == "finetune" and selection_mode == "inner_val":
        tr_ids, iv_ids = split_stratified_inner_val(train_ds, args.inner_val_frac, args.seed)
        if iv_ids:
            train_sub = torch.utils.data.Subset(train_ds, tr_ids)
            iv_sub = torch.utils.data.Subset(train_ds, iv_ids)
            train_loader = DataLoader(train_sub, batch_size=args.batch_size, shuffle=True, drop_last=False, **dl_kw)
            inner_val_loader = DataLoader(iv_sub, batch_size=args.batch_size, shuffle=False, drop_last=False, **dl_kw)
            n_inner_train, n_inner_val = len(tr_ids), len(iv_ids)
            print(f"[BLIND_SPLIT] selection=inner_val | inner_train={n_inner_train} inner_val={n_inner_val} (held-out val_npz 100% blind)")
        else:
            print("[BLIND_SPLIT] Too few positive windows for inner_val; falling back to fixed_last (val_npz stays 100% blind)")
            selection_mode = "fixed_last"
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, **dl_kw)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, **dl_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, **dl_kw)

    preset_kw = dict(ABLATION_PRESETS[args.preset])
    if args.cis_dilations:
        preset_kw["cis_dilations"] = tuple(int(x) for x in args.cis_dilations.split(",") if x.strip())
    prot_dim = args.prot_emb_dim
    use_prot_mlm = bool(args.use_prot_emb_mlm)
    if prot_dim == 0 and train_ds.prot_emb is not None and args.use_prot_emb:
        prot_dim = int(train_ds.prot_emb.shape[-1])
    cfg = SynPhraseConfig(
        vocab_domain=args.vocab_domain,
        vocab_cluster=args.vocab_cluster,
        prot_emb_dim=prot_dim,
        use_prot_emb_mlm=use_prot_mlm and (prot_dim > 0),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        cis_len=args.cis_len,
        cis_channels=args.cis_channels,
        cis_emb_dim=args.cis_emb_dim,
        n_bgc_classes=args.n_bgc_classes,
        max_seq_len=int(train_ds.domain_ids.shape[1]),
        **preset_kw,
    )
    model = SynPhraseModel(cfg).to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[INIT] Loaded {args.init_ckpt} | missing={len(missing)} unexpected={len(unexpected)}")
    if args.freeze_cis and hasattr(model, "cis_cnn"):
        for mod_name in ("cis_cnn", "cis_to_word", "cis_cohesion_head"):
            if hasattr(model, mod_name):
                for prm in getattr(model, mod_name).parameters():
                    prm.requires_grad = False
        print("[FREEZE] Froze Cis-CNN weights (prevents AdamW weight decay during microbial transfer)")

    opt = torch.optim.AdamW([prm for prm in model.parameters() if prm.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_metric = float("inf") if args.stage == "pretrain" else -1.0
    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"
    n_divergent_dropped = 0
    t0 = time.time()

    def eval_loader_metrics(loader_obj: DataLoader) -> tuple[float, Optional[float], Optional[float], Optional[float]]:
        vl_sum, steps_e = 0.0, 0
        yt_l, ys_l = [], []
        cis_dt = torch.float16 if use_amp else torch.float32
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for batch in loader_obj:
                dom = batch["domain_ids"].to(device, non_blocking=True)
                clu = batch["cluster_ids"].to(device, non_blocking=True)
                gm = batch["gene_mask"].to(device, non_blocking=True)
                geom = batch["geom"].to(device, non_blocking=True)
                pe = batch["prot_emb"].to(device, non_blocking=True) if ("prot_emb" in batch and cfg.prot_emb_dim > 0) else None
                cis = idx_to_onehot4(batch["cis_dna_idx"].to(device, non_blocking=True), dtype=cis_dt) if ("cis_dna_idx" in batch and cfg.use_cis_cnn) else None
                if args.stage == "pretrain":
                    m_dom, m_clu, mlm_y, chosen = apply_mlm_mask(dom, clu, gm, cfg.use_cluster_id, mask_prob=args.mlm_mask_prob)
                    m_pe = pe.masked_fill(chosen.unsqueeze(-1), 0.0) if pe is not None else None
                    out = model(m_dom, gm, m_clu, m_pe, cis, geom)
                    vl = F.cross_entropy(out["mlm_logits"].transpose(1, 2), mlm_y, ignore_index=-100)
                    if "prot_mlm_pred" in out and pe is not None and bool(chosen.any()):
                        cos_l = (1.0 - F.cosine_similarity(out["prot_mlm_pred"][chosen], pe[chosen], dim=-1)).mean()
                        vl = vl + args.prot_mlm_weight * cos_l
                else:
                    out = model(dom, gm, clu, pe, cis, geom)
                    bio_y = batch["bio_tags"].to(device).masked_fill(~gm, -100)
                    bin_y = batch["bgc_bin"].to(device)
                    vl = F.cross_entropy(out["bgc_bio_logits"].transpose(1, 2), bio_y, ignore_index=-100)
                    probs = torch.sigmoid(out["bgc_bin_logits"].float())
                    yt_l.append(bin_y[gm].cpu().numpy())
                    ys_l.append(probs[gm].cpu().numpy())
                vl_sum += float(vl.item())
                steps_e += 1
        auprc_e, p_pos_med, p_neg_p99 = None, None, None
        if yt_l:
            yt_np = np.concatenate(yt_l)
            ys_np = np.concatenate(ys_l)
            auprc_e = compute_binary_auprc(yt_np, ys_np)
            if (yt_np == 1).any():
                p_pos_med = float(np.median(ys_np[yt_np == 1]))
            if (yt_np == 0).any():
                p_neg_p99 = float(np.quantile(ys_np[yt_np == 0], 0.99))
        return vl_sum / max(1, steps_e), auprc_e, p_pos_med, p_neg_p99

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_steps = 0
        cis_dt = torch.float16 if use_amp else torch.float32
        for batch in train_loader:
            dom = batch["domain_ids"].to(device, non_blocking=True)
            clu = batch["cluster_ids"].to(device, non_blocking=True)
            gm = batch["gene_mask"].to(device, non_blocking=True)
            geom = batch["geom"].to(device, non_blocking=True)
            pe = batch["prot_emb"].to(device, non_blocking=True) if ("prot_emb" in batch and cfg.prot_emb_dim > 0) else None
            cis = idx_to_onehot4(batch["cis_dna_idx"].to(device, non_blocking=True), dtype=cis_dt) if ("cis_dna_idx" in batch and cfg.use_cis_cnn) else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if args.stage == "pretrain":
                    m_dom, m_clu, mlm_y, chosen = apply_mlm_mask(dom, clu, gm, cfg.use_cluster_id, mask_prob=args.mlm_mask_prob)
                    m_pe = pe.masked_fill(chosen.unsqueeze(-1), 0.0) if pe is not None else None
                    out = model(m_dom, gm, m_clu, m_pe, cis, geom)
                    loss = F.cross_entropy(out["mlm_logits"].transpose(1, 2), mlm_y, ignore_index=-100)
                    if "prot_mlm_pred" in out and pe is not None and bool(chosen.any()):
                        cos_loss = (1.0 - F.cosine_similarity(out["prot_mlm_pred"][chosen], pe[chosen], dim=-1)).mean()
                        loss = loss + args.prot_mlm_weight * cos_loss
                    if "cis_z" in out and "pos_pairs" in batch:
                        pp = batch["pos_pairs"].to(device)
                        if args.no_divergent_filter:
                            pair_list = []
                            offset = 0
                            for b in range(pp.shape[0]):
                                valid_p = pp[b][(pp[b, :, 0] >= 0) & (pp[b, :, 1] >= 0)]
                                if valid_p.shape[0] > 0:
                                    pair_list.append(valid_p + offset)
                                offset += out["cis_z"].shape[1]
                        else:
                            pair_list, ndrop = filter_nonoverlap_divergent_pairs(pp, geom, cfg.cis_len)
                            n_divergent_dropped += ndrop
                        if pair_list:
                            z_flat = out["cis_z"].reshape(-1, out["cis_z"].shape[-1])
                            loss = loss + args.cis_nce_weight * info_nce_cohesion_loss(
                                z_flat, torch.cat(pair_list, dim=0)
                            )
                else:
                    out = model(dom, gm, clu, pe, cis, geom)
                    bio_y = batch["bio_tags"].to(device).masked_fill(~gm, -100)
                    bin_y = batch["bgc_bin"].to(device)
                    cls_y = batch["bgc_cls"].to(device).masked_fill(~gm, -100)
                    wt = batch["sample_wt"].to(device) if "sample_wt" in batch else torch.ones_like(bin_y)
                    loss_bio = F.cross_entropy(out["bgc_bio_logits"].transpose(1, 2), bio_y, ignore_index=-100)
                    pw_t = torch.tensor(float(args.pos_weight), device=device, dtype=out["bgc_bin_logits"].dtype)
                    raw_bin = F.binary_cross_entropy_with_logits(
                        out["bgc_bin_logits"], bin_y, pos_weight=pw_t, reduction="none"
                    )
                    gm_f = gm.to(raw_bin.dtype)
                    loss_bin = (raw_bin * wt * gm_f).sum() / (wt * gm_f).sum().clamp(min=1.0)
                    loss_cls = F.cross_entropy(out["bgc_cls_logits"].transpose(1, 2), cls_y, ignore_index=-100)
                    loss = loss_bio + loss_bin + 0.5 * loss_cls

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={n_steps}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
            n_steps += 1
        sched.step()

        # Validation (strictly decouple checkpoint selection from held-out val_npz in blind modes!)
        model.eval()
        tr_mean = tr_loss / max(1, n_steps)
        sel_auprc = None
        if args.stage == "finetune" and selection_mode == "inner_val" and inner_val_loader is not None:
            iv_loss, sel_auprc, _, _ = eval_loader_metrics(inner_val_loader)
            vl_mean, diag_auprc, p_pos_med, p_neg_p99 = (iv_loss, None, None, None)
            if args.log_diag_val:
                vl_mean, diag_auprc, p_pos_med, p_neg_p99 = eval_loader_metrics(val_loader)
            auprc_log = sel_auprc
            row = {
                "epoch": epoch, "train_loss": round(tr_mean, 6),
                "inner_val_loss": round(iv_loss, 6),
                "inner_val_auprc": round(sel_auprc, 6) if sel_auprc is not None else None,
                "diag_heldout_auprc": round(diag_auprc, 6) if diag_auprc is not None else None,
            }
            history.append(row)
            print(f"  ep {epoch:03d} | train={tr_mean:.4f} | inner_auprc={(sel_auprc or 0.0):.4f}" + (f" | diag_val={diag_auprc:.4f}" if diag_auprc is not None else ""))
            improved = (sel_auprc if sel_auprc is not None and math.isfinite(sel_auprc) else -1.0) > best_metric
            if improved:
                best_metric = float(sel_auprc)
                torch.save({"config": asdict(cfg), "model_state": model.state_dict(), "epoch": epoch, "metric": best_metric, "selection_mode": selection_mode}, best_ckpt)
        elif args.stage == "finetune" and selection_mode == "fixed_last":
            row = {"epoch": epoch, "train_loss": round(tr_mean, 6)}
            if args.log_diag_val:
                vl_mean, diag_auprc, p_pos_med, p_neg_p99 = eval_loader_metrics(val_loader)
                row["val_loss"] = round(vl_mean, 6)
                row["diag_heldout_auprc"] = round(diag_auprc, 6) if diag_auprc is not None else None
                print(f"  ep {epoch:03d} | train={tr_mean:.4f} | val={vl_mean:.4f} | diag_val={(diag_auprc or 0.0):.4f}")
            else:
                print(f"  ep {epoch:03d} | train={tr_mean:.4f}")
            history.append(row)
        else:
            vl_mean, auprc, p_pos_med, p_neg_p99 = eval_loader_metrics(val_loader)
            row = {
                "epoch": epoch, "train_loss": round(tr_mean, 6), "val_loss": round(vl_mean, 6),
                "val_auprc": round(auprc, 6) if auprc is not None else None,
                "p_pos_median": round(p_pos_med, 5) if p_pos_med is not None else None,
                "p_neg_p99": round(p_neg_p99, 5) if p_neg_p99 is not None else None,
            }
            history.append(row)
            print(f"  ep {epoch:03d} | train={tr_mean:.4f} | val={vl_mean:.4f}" + (f" | auprc={auprc:.4f}" if auprc is not None else ""))
            improved = (vl_mean < best_metric) if args.stage == "pretrain" else ((auprc if auprc is not None and math.isfinite(auprc) else -1.0) > best_metric)
            if improved:
                best_metric = vl_mean if args.stage == "pretrain" else float(auprc)
                torch.save({"config": asdict(cfg), "model_state": model.state_dict(), "epoch": epoch, "metric": best_metric, "selection_mode": selection_mode}, best_ckpt)

    # Always persist last.pt; for blind fixed_last mode, mirror last.pt -> best.pt for downstream evaluators
    torch.save({"config": asdict(cfg), "model_state": model.state_dict(), "epoch": args.epochs, "metric": best_metric, "selection_mode": selection_mode}, last_ckpt)
    if args.stage == "finetune" and selection_mode == "fixed_last":
        torch.save({"config": asdict(cfg), "model_state": model.state_dict(), "epoch": args.epochs, "metric": None, "selection_mode": "fixed_last"}, best_ckpt)
    elif not best_ckpt.exists():
        torch.save({"config": asdict(cfg), "model_state": model.state_dict(), "epoch": args.epochs, "metric": None, "selection_mode": "fallback_last"}, best_ckpt)

    is_smoke = bool(args.smoke or args.data_kind == "SYNTHETIC_SOFTWARE_SMOKE")
    result = {
        "status": "SYNTHETIC_SMOKE_PASS" if is_smoke else "TRAIN_COMPLETE",
        "data_kind": "SYNTHETIC_SOFTWARE_SMOKE" if is_smoke else "REAL_DATA",
        "stage": args.stage,
        "preset": args.preset,
        "seed": args.seed,
        "device": str(device),
        "n_params": count_parameters(model),
        "best_metric_name": "val_mlm_loss" if args.stage == "pretrain" else ("inner_val_auprc" if selection_mode == "inner_val" else ("none_fixed_last" if selection_mode == "fixed_last" else "val_gene_auprc")),
        "best_metric": None if (args.stage == "finetune" and selection_mode == "fixed_last") else best_metric,
        "selection_mode": selection_mode if args.stage == "finetune" else "pretrain_val_loss",
        "inner_train_n": n_inner_train,
        "inner_val_n": n_inner_val,
        "pos_weight": args.pos_weight,
        "divergent_pairs_filtered": n_divergent_dropped,
        "elapsed_sec": round(time.time() - t0, 2),
        "train_npz_sha256": sha256_file(train_path),
        "val_npz_sha256": sha256_file(val_path),
        "best_ckpt": str(best_ckpt),
        "last_ckpt": str(last_ckpt),
        "config": asdict(cfg),
        "history": history,
    }
    save_atomic_json(done_file, result)
    bm_s = f"{best_metric:.4f}" if (best_metric is not None and math.isfinite(best_metric)) else "NA"
    print(f"[DONE] {done_file} | {result['status']} | params={result['n_params']:,} | best={bm_s} | div_dropped={n_divergent_dropped}")
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SynPhrase training & ablation runner")
    p.add_argument("--stage", choices=["pretrain", "finetune"], default="finetune")
    p.add_argument("--preset", choices=list(ABLATION_PRESETS.keys()), default="B5_full")
    p.add_argument("--train-npz", required=True)
    p.add_argument("--val-npz", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vocab-domain", type=int, default=20000)
    p.add_argument("--vocab-cluster", type=int, default=50000)
    p.add_argument("--prot-emb-dim", type=int, default=0)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--cis-len", type=int, default=1024)
    p.add_argument("--cis-channels", type=int, default=64)
    p.add_argument("--cis-emb-dim", type=int, default=128)
    p.add_argument("--cis-dilations", default="", help="Override comma-separated Cis-CNN dilations, e.g. 1,2,4,8,16,32,64")
    p.add_argument("--n-bgc-classes", type=int, default=13)
    p.add_argument("--cis-nce-weight", type=float, default=0.2)
    p.add_argument("--mlm-mask-prob", type=float, default=0.15)
    p.add_argument("--pos-weight", type=float, default=1.0)
    p.add_argument("--use-prot-emb", action="store_true")
    p.add_argument("--use-prot-emb-mlm", action="store_true")
    p.add_argument("--prot-mlm-weight", type=float, default=1.0)
    p.add_argument("--selection-mode", choices=["val_auprc", "inner_val", "fixed_last"], default="val_auprc")
    p.add_argument("--inner-val-frac", type=float, default=0.20)
    p.add_argument("--log-diag-val", action="store_true", help="Log held-out val_auprc in blind modes for diagnostics only (never selects ckpt)")
    p.add_argument("--no-divergent-filter", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--freeze-cis", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--data-kind", choices=["REAL_DATA", "SYNTHETIC_SOFTWARE_SMOKE"], default="REAL_DATA")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
