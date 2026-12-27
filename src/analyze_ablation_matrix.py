"""Aggregate raw SynPhrase eval_*.json and B1 JSONs across folds x seeds.

Computes:
  - Per-preset mean +/- SD across seeds & macro-mean across held-out botanical orders.
  - Exact 2x2 factorial shifts (no manual transcription; straight from raw JSON):
      base = B3_no_cnn (word + geometry + Transformer)
      +P   = B4_no_cis (+ MultiScalePhraseCNN)
      +C   = B5_cis_only (optional if evaluated)
      +P+C = B5_full (+ MultiScalePhraseCNN + CisRegulatoryCNN)
    And incremental deltas: (B5_full - B4_no_cis) isolates Cis-CNN morpheme value;
    (B4_no_cis - B3_no_cnn) isolates Phrase-CNN idiom value;
    (B3_no_cnn - B2_pfam_only) isolates Homology-cluster + Geometry value beyond Pfam-only.
  - Outputs summary JSON + clean Markdown table.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def _get_metric(d: dict, path: List[str]) -> Optional[float]:
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return float(cur) if cur is not None else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True, help="Root containing eval_fold{f}_{preset}_s{s}.json")
    p.add_argument("--b1-dir", default="", help="Optional dir containing b1_fold{f}.json")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", required=True)
    args = p.parse_args()

    eval_dir = Path(args.eval_dir)
    records = defaultdict(list)  # (preset, fold) -> list of dicts
    presets_seen = set()
    folds_seen = set()

    for jf in sorted(eval_dir.glob("eval_fold*_*_s*.json")):
        # eval_fold{f}_{preset}_s{s}.json
        stem = jf.stem
        parts = stem.split("_s")
        if len(parts) != 2:
            continue
        left, seed_s = parts
        toks = left.split("_", 2)
        if len(toks) < 3 or not toks[1].startswith("fold"):
            continue
        fold = int(toks[1].replace("fold", ""))
        preset = toks[2]
        data = json.loads(jf.read_text(encoding="utf-8"))
        records[(preset, fold)].append({"seed": int(seed_s), "data": data})
        presets_seen.add(preset)
        folds_seen.add(fold)

    metrics_spec = [
        ("all_auprc", ["metrics", "all", "auprc"]),
        ("all_auroc", ["metrics", "all", "auroc"]),
        ("h3_auprc", ["metrics", "pos_vs_h3_tandem", "auprc"]),
        ("h3_auroc", ["metrics", "pos_vs_h3_tandem", "auroc"]),
        ("h1_auprc", ["metrics", "pos_vs_h1_bg", "auprc"]),
        ("terp_auprc", ["metrics", "terpene_vs_neg", "auprc"]),
        ("nonterp_auprc", ["metrics", "non_terpene_vs_neg", "auprc"]),
        ("strict_100", ["span_metrics", "strict_100_recovery"]),
        ("median_iou", ["span_metrics", "median_iou"]),
        ("len_ratio", ["span_metrics", "median_len_ratio_matched"]),
        ("top05_recall", ["budgeted_top_0.5pct", "recall_at_top_0.5pct"]),
        ("top05_iou", ["budgeted_top_0.5pct", "span_metrics", "median_iou"]),
        ("oracle_f1", ["oracle_best_f1", "best_f1"]),
        ("oracle_iou", ["oracle_best_f1", "span_metrics", "median_iou"]),
    ]

    summary: dict = {"presets": {}, "b1": {}, "deltas_macro": {}}

    # Optional B1 simple baselines
    if args.b1_dir and Path(args.b1_dir).exists():
        for bname in ("B1a_logreg", "B1b_gbdt"):
            vals_all, vals_h3, vals_h3_roc = [], [], []
            for f in sorted(folds_seen or [0, 1, 2, 3]):
                bf = Path(args.b1_dir) / f"b1_fold{f}.json"
                if not bf.exists():
                    continue
                bd = json.loads(bf.read_text(encoding="utf-8"))
                va = _get_metric(bd, [bname, "all", "auprc"])
                vh = _get_metric(bd, [bname, "pos_vs_h3_tandem", "auprc"])
                vr = _get_metric(bd, [bname, "pos_vs_h3_tandem", "auroc"])
                if va is not None: vals_all.append(va)
                if vh is not None: vals_h3.append(vh)
                if vr is not None: vals_h3_roc.append(vr)
            summary["b1"][bname] = {
                "all_auprc": round(float(np.mean(vals_all)), 6) if vals_all else None,
                "h3_auprc": round(float(np.mean(vals_h3)), 6) if vals_h3 else None,
                "h3_auroc": round(float(np.mean(vals_h3_roc)), 6) if vals_h3_roc else None,
            }

    for preset in sorted(presets_seen):
        per_metric = {}
        for mname, mpath in metrics_spec:
            fold_means = []
            fold_detail = {}
            for f in sorted(folds_seen):
                runs = records.get((preset, f), [])
                vals = [v for r in runs if (v := _get_metric(r["data"], mpath)) is not None]
                if vals:
                    fm = float(np.mean(vals))
                    fs = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    fold_means.append(fm)
                    fold_detail[f"fold{f}"] = {"mean": round(fm, 6), "sd": round(fs, 6), "n_seeds": len(vals)}
            per_metric[mname] = {
                "macro_mean": round(float(np.mean(fold_means)), 6) if fold_means else None,
                "macro_fold_sd": round(float(np.std(fold_means, ddof=1)), 6) if len(fold_means) > 1 else None,
                "folds": fold_detail,
            }
        summary["presets"][preset] = per_metric

    # Key scientific contrasts (macro-mean differences + per-fold sign count)
    contrasts = [
        ("cluster_geom_vs_pfam_only", "B3_no_cnn", "B2_pfam_only"),
        ("phrase_cnn_effect", "B4_no_cis", "B3_no_cnn"),
        ("cis_cnn_effect", "B5_full", "B4_no_cis"),
        ("full_vs_pfam_only", "B5_full", "B2_pfam_only"),
        ("v2_phrase_cnn_effect", "V2_phrase", "V2_pfam_base"),
        ("v2_cis_cnn_effect", "V2_cis", "V2_pfam_base"),
        ("v2_cis_over_phrase", "V2_full", "V2_phrase"),
        ("v2_full_vs_base", "V2_full", "V2_pfam_base"),
    ]
    for cname, pa, pb in contrasts:
        if pa not in summary["presets"] or pb not in summary["presets"]:
            continue
        row = {}
        for mname in ("all_auprc", "h3_auprc", "h3_auroc", "strict_100", "median_iou", "nonterp_auprc"):
            ma = summary["presets"][pa][mname]["macro_mean"]
            mb = summary["presets"][pb][mname]["macro_mean"]
            if ma is None or mb is None:
                continue
            pos_folds = 0
            n_f = 0
            for f in sorted(folds_seen):
                fa = summary["presets"][pa][mname]["folds"].get(f"fold{f}", {}).get("mean")
                fb = summary["presets"][pb][mname]["folds"].get(f"fold{f}", {}).get("mean")
                if fa is not None and fb is not None:
                    n_f += 1
                    if fa > fb:
                        pos_folds += 1
            row[mname] = {"delta": round(ma - mb, 6), "folds_improved": f"{pos_folds}/{n_f}"}
        summary["deltas_macro"][cname] = row

    # Exact 2x2 interaction delta for v1 and/or v2 matrices
    for tag, (p00, p10, p01, p11) in [
        ("v1", ("B3_no_cnn", "B4_no_cis", "B5_cis_only", "B5_full")),
        ("v2", ("V2_pfam_base", "V2_phrase", "V2_cis", "V2_full")),
    ]:
        if all(p_ in summary["presets"] for p_ in (p00, p10, p01, p11)):
            inter = {}
            for mname in ("all_auprc", "h3_auprc", "median_iou", "top05_recall", "oracle_f1"):
                v00 = summary["presets"][p00][mname]["macro_mean"]
                v10 = summary["presets"][p10][mname]["macro_mean"]
                v01 = summary["presets"][p01][mname]["macro_mean"]
                v11 = summary["presets"][p11][mname]["macro_mean"]
                if None not in (v00, v10, v01, v11):
                    inter[mname] = {
                        "base": v00, "phrase": v10, "cis": v01, "both": v11,
                        "delta_interaction": round(v11 - v10 - v01 + v00, 6),
                    }
            summary[f"factorial_2x2_interaction_{tag}"] = inter

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# SynPhrase Strict Order-LOOO Ablation Summary",
        "",
        "| Model | All AUPRC | H3 AUPRC | H3 AUROC | Top-0.5% Rec | Top-0.5% IoU | Oracle F1 | Non-terp AUPRC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bname, bv in summary["b1"].items():
        lines.append(f"| {bname} | {bv['all_auprc']} | {bv['h3_auprc']} | {bv['h3_auroc']} | - | - | - | - |")
    for preset in sorted(summary["presets"]):
        pm = summary["presets"][preset]
        def fmt(k: str) -> str:
            v = pm[k]["macro_mean"]
            return f"{v:.4f}" if v is not None else "-"
        lines.append(f"| {preset} | {fmt('all_auprc')} | {fmt('h3_auprc')} | {fmt('h3_auroc')} | {fmt('top05_recall')} | {fmt('top05_iou')} | {fmt('oracle_f1')} | {fmt('nonterp_auprc')} |")
    if summary["deltas_macro"]:
        lines += ["", "## Key Incremental Contrasts (Macro-Mean Delta, Folds Improved)", ""]
        for cname, cd in summary["deltas_macro"].items():
            parts = [f"{k}: {v['delta']:+.4f} ({v['folds_improved']})" for k, v in cd.items()]
            lines.append(f"- **{cname}**: " + " | ".join(parts))

    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
