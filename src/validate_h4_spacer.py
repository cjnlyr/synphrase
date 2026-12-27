"""H4 Spacer-Dilution Stress Test for SynPhrase.

Inserts k = {0, 1, 2, 3} random non-biosynthetic background gene tokens inside true
held-out plant BGC spans (labeled 0 / O) and measures how well each model retains
cluster recall, gene AUPRC, and span IoU when plant BGCs are interrupted by spacers.
Directly tests the core hypothesis behind MultiScalePhraseCNN (dilations d=1,2,4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from eval_synphrase import _extract_spans, _span_iou
from synphrase_model import SynPhraseConfig, SynPhraseModel
from train_synphrase import idx_to_onehot4


def inject_spacers(raw_npz: dict, k_spacers: int, seed: int = 20261227) -> dict:
    rng = np.random.default_rng(seed + k_spacers)
    dom = raw_npz["domain_ids"]
    clu = raw_npz["cluster_ids"]
    gm = raw_npz["gene_mask"].astype(bool)
    geom = raw_npz["geom"].astype(np.float32)
    bbin = raw_npz["bgc_bin"].astype(np.int64)
    dna = raw_npz["cis_dna_idx"] if "cis_dna_idx" in raw_npz else None
    N, L, M = dom.shape

    # Pool of real background genes (bgc_bin == 0 & valid) to insert realistically
    bg_coords = np.argwhere((bbin == 0) & gm)
    if len(bg_coords) == 0:
        raise RuntimeError("No background genes found for H4 spacer sampling")

    out_dom = np.zeros_like(dom)
    out_clu = np.zeros_like(clu)
    out_gm = np.zeros_like(gm)
    out_geom = np.zeros_like(geom)
    out_bin = np.zeros_like(bbin)
    out_dna = np.full_like(dna, 4) if dna is not None else None

    for i in range(N):
        valid_len = int(gm[i].sum())
        pos_idx = np.where(bbin[i, :valid_len] == 1)[0]
        if k_spacers == 0 or len(pos_idx) < 2:
            out_dom[i] = dom[i]; out_clu[i] = clu[i]; out_gm[i] = gm[i]
            out_geom[i] = geom[i]; out_bin[i] = bbin[i]
            if dna is not None: out_dna[i] = dna[i]
            continue

        insert_after = sorted(rng.choice(pos_idx[:-1], size=min(k_spacers, len(pos_idx) - 1), replace=False))
        ins_set = set(int(x) for x in insert_after)
        w = 0
        for j in range(valid_len):
            if w >= L:
                break
            out_dom[i, w] = dom[i, j]; out_clu[i, w] = clu[i, j]; out_gm[i, w] = True
            out_geom[i, w] = geom[i, j]; out_bin[i, w] = bbin[i, j]
            if dna is not None: out_dna[i, w] = dna[i, j]
            w += 1
            if j in ins_set and w < L:
                ri, rj = bg_coords[int(rng.integers(0, len(bg_coords)))]
                out_dom[i, w] = dom[ri, rj]; out_clu[i, w] = clu[ri, rj]; out_gm[i, w] = True
                out_geom[i, w] = geom[ri, rj]; out_bin[i, w] = 0  # spacer is non-BGC
                if dna is not None: out_dna[i, w] = dna[ri, rj]
                w += 1

    res = {"domain_ids": out_dom, "cluster_ids": out_clu, "gene_mask": out_gm, "geom": out_geom, "bgc_bin": out_bin}
    if out_dna is not None:
        res["cis_dna_idx"] = out_dna
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--val-npz", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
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

    raw = dict(np.load(args.val_npz))
    has_pe = ("prot_emb" in raw) and (cfg.prot_emb_dim > 0)
    results = {}
    for k in (0, 1, 2, 3):
        mod = inject_spacers(raw, k_spacers=k)
        N = mod["domain_ids"].shape[0]
        probs_list = []
        with torch.no_grad():
            for s in range(0, N, 16):
                e = min(N, s + 16)
                dom = torch.from_numpy(mod["domain_ids"][s:e].astype(np.int64)).to(device)
                clu = torch.from_numpy(mod["cluster_ids"][s:e].astype(np.int64)).to(device)
                gm = torch.from_numpy(mod["gene_mask"][s:e]).to(device)
                geom = torch.from_numpy(mod["geom"][s:e]).to(device)
                pe = torch.from_numpy(raw["prot_emb"][s:e].astype(np.float32)).to(device) if (has_pe and k == 0) else None
                cis_dt = torch.float16 if device.type == "cuda" else torch.float32
                cis = idx_to_onehot4(torch.from_numpy(mod["cis_dna_idx"][s:e]).to(device), dtype=cis_dt) if ("cis_dna_idx" in mod and cfg.use_cis_cnn) else None
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(dom, gm, clu, pe, cis, geom)
                probs_list.append(torch.sigmoid(out["bgc_bin_logits"].float()).cpu().numpy())
        probs = np.concatenate(probs_list, axis=0)
        gm_b = mod["gene_mask"]
        y_b = mod["bgc_bin"]
        p_valid = probs[gm_b]
        auprc = float(average_precision_score(y_b[gm_b], p_valid)) if y_b[gm_b].sum() > 0 else None
        # Recall of TRUE BGC genes (ignoring inserted spacer 0s) at fixed 0.5 AND Top-0.5% budget
        pos_mask = (y_b == 1) & gm_b
        pos_recall = float((probs[pos_mask] >= args.threshold).mean()) if pos_mask.any() else None
        top_thr = float(np.quantile(p_valid, 0.995)) if len(p_valid) else 1.0
        pos_recall_top = float((probs[pos_mask] >= top_thr).mean()) if pos_mask.any() else None
        # Mean IoU across windows containing >=2 positive genes (hull of true cluster vs best pred span)
        ious, ious_top = [], []
        for i in range(N):
            lv = int(gm_b[i].sum())
            ps_true = np.where(y_b[i, :lv] == 1)[0]
            if len(ps_true) < 2:
                continue
            ts = (int(ps_true[0]), int(ps_true[-1]))
            preds = _extract_spans(probs[i, :lv] >= args.threshold, min_len=2)
            ious.append(max((_span_iou(ts, pr) for pr in preds), default=0.0))
            preds_top = _extract_spans(probs[i, :lv] >= top_thr, min_len=2)
            ious_top.append(max((_span_iou(ts, pr) for pr in preds_top), default=0.0))
        results[f"k_spacers_{k}"] = {
            "gene_auprc": round(auprc, 6) if auprc is not None else None,
            "true_gene_recall": round(pos_recall, 4) if pos_recall is not None else None,
            "median_hull_iou": round(float(np.median(ious)), 4) if ious else None,
            "top_0.5pct_thr": round(top_thr, 5),
            "true_gene_recall_top_0.5pct": round(pos_recall_top, 4) if pos_recall_top is not None else None,
            "median_hull_iou_top_0.5pct": round(float(np.median(ious_top)), 4) if ious_top else None,
        }
    out = {"ckpt": args.ckpt, "val_npz": args.val_npz, "h4_spacer_stress": results}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
