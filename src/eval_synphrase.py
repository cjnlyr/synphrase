"""Comprehensive SynPhrase evaluator: H3 tandem hard negatives, boundary recovery,
median IoU, length ratio, and terpene vs non-terpene stratification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

from synphrase_model import SynPhraseConfig, SynPhraseModel
from train_synphrase import GeneSentenceNPZDataset, idx_to_onehot4


def _extract_spans(binary_arr: np.ndarray, min_len: int = 2) -> List[Tuple[int, int]]:
    spans = []
    in_s = False
    st = 0
    for i, v in enumerate(binary_arr):
        if v and not in_s:
            in_s = True
            st = i
        elif not v and in_s:
            if i - st >= min_len:
                spans.append((st, i - 1))
            in_s = False
    if in_s and len(binary_arr) - st >= min_len:
        spans.append((st, len(binary_arr) - 1))
    return spans


def _span_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    if inter == 0:
        return 0.0
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / float(union)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--val-npz", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg_dict = dict(ckpt["config"])
    if "cis_dilations" in cfg_dict:
        cfg_dict["cis_dilations"] = tuple(int(x) for x in cfg_dict["cis_dilations"])
    cfg = SynPhraseConfig(**cfg_dict)
    model = SynPhraseModel(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state"])

    ds = GeneSentenceNPZDataset(Path(args.val_npz))
    raw = np.load(args.val_npz)
    h3_win = raw["is_h3_tandem"].astype(bool) if "is_h3_tandem" in raw else np.zeros(len(ds), dtype=bool)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    probs_all, y_all, cls_all, gm_all, h3_gene_all = [], [], [], [], []
    w_offset = 0
    with torch.no_grad():
        for batch in loader:
            dom = batch["domain_ids"].to(device)
            clu = batch["cluster_ids"].to(device)
            gm = batch["gene_mask"].to(device)
            geom = batch["geom"].to(device)
            pe = batch["prot_emb"].to(device) if ("prot_emb" in batch and cfg.prot_emb_dim > 0) else None
            cis_dt = torch.float16 if device.type == "cuda" else torch.float32
            cis = idx_to_onehot4(batch["cis_dna_idx"].to(device), dtype=cis_dt) if ("cis_dna_idx" in batch and cfg.use_cis_cnn) else None
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(dom, gm, clu, pe, cis, geom)
            pr = torch.sigmoid(out["bgc_bin_logits"].float()).cpu().numpy()
            probs_all.append(pr)
            y_all.append(batch["bgc_bin"].numpy().astype(np.int64))
            cls_all.append(batch["bgc_cls"].numpy().astype(np.int64))
            gm_np = gm.cpu().numpy().astype(bool)
            gm_all.append(gm_np)
            bsz = pr.shape[0]
            h3_batch = np.repeat(h3_win[w_offset : w_offset + bsz, None], pr.shape[1], axis=1)
            h3_gene_all.append(h3_batch)
            w_offset += bsz

    probs = np.concatenate(probs_all, axis=0)
    yt_2d = np.concatenate(y_all, axis=0)
    cls_2d = np.concatenate(cls_all, axis=0)
    gm_2d = np.concatenate(gm_all, axis=0)
    h3_2d = np.concatenate(h3_gene_all, axis=0)

    p_flat = probs[gm_2d]
    y_flat = yt_2d[gm_2d]
    c_flat = cls_2d[gm_2d]
    h3_flat = h3_2d[gm_2d]

    def metric_pack(mask: np.ndarray) -> dict:
        ym, pm = y_flat[mask], p_flat[mask]
        if len(ym) == 0 or ym.sum() == 0 or ym.sum() == len(ym):
            return {"n": int(len(ym)), "pos": int(ym.sum()), "auprc": None, "auroc": None}
        return {
            "n": int(len(ym)), "pos": int(ym.sum()),
            "auprc": round(float(average_precision_score(ym, pm)), 6),
            "auroc": round(float(roc_auc_score(ym, pm)), 6),
        }

    def _compute_span_metrics(thr: float) -> dict:
        ious, len_ratios, exact_100 = [], [], []
        for i in range(probs.shape[0]):
            L_v = int(gm_2d[i].sum())
            true_spans = _extract_spans(yt_2d[i, :L_v], min_len=2)
            if not true_spans:
                continue
            pred_spans = _extract_spans(probs[i, :L_v] >= thr, min_len=2)
            for ts in true_spans:
                t_len = ts[1] - ts[0] + 1
                best_iou, best_cov, best_ratio = 0.0, 0.0, 0.0
                for ps in pred_spans:
                    iou = _span_iou(ts, ps)
                    inter = max(0, min(ts[1], ps[1]) - max(ts[0], ps[0]) + 1)
                    cov = inter / float(t_len)
                    if iou > best_iou:
                        best_iou, best_cov = iou, cov
                        best_ratio = (ps[1] - ps[0] + 1) / float(t_len)
                ious.append(best_iou)
                exact_100.append(1.0 if best_cov >= 1.0 else 0.0)
                if best_ratio > 0:
                    len_ratios.append(best_ratio)
        return {
            "n_true_spans": len(ious),
            "strict_100_recovery": round(float(np.mean(exact_100)), 4) if exact_100 else None,
            "median_iou": round(float(np.median(ious)), 4) if ious else None,
            "median_len_ratio_matched": round(float(np.median(len_ratios)), 4) if len_ratios else None,
        }

    # Calibration diagnostics & leak-free budgeted Top-0.5% genes metrics
    calib = {
        "brier_score": round(float(brier_score_loss(y_flat, p_flat)), 6) if len(y_flat) else None,
        "pos_prob_median": round(float(np.median(p_flat[y_flat == 1])), 5) if (y_flat == 1).any() else None,
        "neg_prob_p99": round(float(np.quantile(p_flat[y_flat == 0], 0.99)), 5) if (y_flat == 0).any() else None,
        "neg_prob_p999": round(float(np.quantile(p_flat[y_flat == 0], 0.999)), 5) if (y_flat == 0).any() else None,
    }
    top_thr = float(np.quantile(p_flat, 0.995)) if len(p_flat) else 1.0
    pred_top = (p_flat >= top_thr)
    tp_top = int(((y_flat == 1) & pred_top).sum())
    n_pred_top = max(1, int(pred_top.sum()))
    n_pos_all = int((y_flat == 1).sum())
    budgeted = {
        "top_0.5pct_thr": round(top_thr, 5),
        "recall_at_top_0.5pct": round(tp_top / n_pos_all, 4) if n_pos_all else None,
        "precision_at_top_0.5pct": round(tp_top / n_pred_top, 4),
        "span_metrics": _compute_span_metrics(top_thr),
    }

    # Oracle best-F1 (EXPLICIT UPPER BOUND ONLY — never used for model selection!)
    oracle = None
    if n_pos_all > 0:
        prec, rec, thrs = precision_recall_curve(y_flat, p_flat)
        f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        bi = int(np.argmax(f1s))
        bt = float(thrs[bi])
        oracle = {
            "note": "ORACLE_UPPER_BOUND_NOT_FOR_SELECTION",
            "best_thr": round(bt, 5),
            "best_f1": round(float(f1s[bi]), 4),
            "precision": round(float(prec[bi]), 4),
            "recall": round(float(rec[bi]), 4),
            "span_metrics": _compute_span_metrics(bt),
        }

    # Terpene (cls==1) vs Non-terpene (cls>1) gene-level recall against ALL negatives
    neg_mask = (y_flat == 0)
    terp_mask = (c_flat == 1) | neg_mask
    non_terp_mask = (c_flat >= 2) | neg_mask

    res = {
        "ckpt": args.ckpt,
        "selection_mode": ckpt.get("selection_mode", "unknown"),
        "ckpt_epoch": int(ckpt.get("epoch", -1)),
        "val_npz": args.val_npz,
        "threshold": args.threshold,
        "metrics": {
            "all": metric_pack(np.ones(len(y_flat), dtype=bool)),
            "pos_vs_h3_tandem": metric_pack((y_flat == 1) | h3_flat),
            "pos_vs_h1_bg": metric_pack((y_flat == 1) | (~h3_flat)),
            "terpene_vs_neg": metric_pack(terp_mask),
            "non_terpene_vs_neg": metric_pack(non_terp_mask),
        },
        "span_metrics": _compute_span_metrics(args.threshold),
        "calibration": calib,
        "budgeted_top_0.5pct": budgeted,
        "oracle_best_f1": oracle,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
