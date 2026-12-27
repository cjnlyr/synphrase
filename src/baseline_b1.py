"""B1 Simple Linear & GBDT Baselines for SynPhrase (anti-hype check per Nature Methods 2025).

Uses ONLY local window domain/cluster diversity, strand switches, intergenic gaps,
CDS length, cis GC/valid_frac, and tandem flags on the exact same strict LOOO NPZ splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def featurize_npz(npz_path: Path, half_win: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(npz_path)
    dom = d["domain_ids"]       # [N, L, M]
    clu = d["cluster_ids"]      # [N, L]
    gm = d["gene_mask"].astype(bool)
    geom = d["geom"].astype(np.float32)  # [N, L, 7]
    y = d["bgc_bin"].astype(np.int64)
    h3 = d["is_h3_tandem"].astype(bool) if "is_h3_tandem" in d else np.zeros(dom.shape[0], dtype=bool)
    N, L, M = dom.shape

    feats = []
    ys = []
    is_h3_gene = []
    win_ids = []
    for i in range(N):
        valid_len = int(gm[i].sum())
        for k in range(valid_len):
            s = max(0, k - half_win)
            e = min(valid_len, k + half_win + 1)
            w_dom = dom[i, s:e]
            w_clu = clu[i, s:e]
            w_geom = geom[i, s:e]
            n_w = e - s
            # Non-PAD, non-NO_DOMAIN tokens
            real_doms = w_dom[w_dom >= 3]
            n_uniq_dom = len(np.unique(real_doms))
            n_has_dom_genes = int((w_dom[:, 0] >= 3).sum())
            n_uniq_clu = len(np.unique(w_clu[w_clu >= 3]))
            same_clu_frac = 1.0 - (n_uniq_clu / max(1.0, float(n_w)))
            strand_plus_frac = float(w_geom[:, 0].mean())
            strand_switches = float(np.abs(np.diff(w_geom[:, 0])).sum()) / max(1.0, float(n_w - 1)) if n_w > 1 else 0.0
            tandem_frac = float(w_geom[:, 5].mean())
            mean_lgap = float(w_geom[:, 2].mean())
            mean_rgap = float(w_geom[:, 3].mean())
            mean_len = float(w_geom[:, 4].mean())
            mean_cis_v = float(w_geom[:, 6].mean())
            # Center gene features
            g_n_dom = float((dom[i, k] >= 3).sum())
            g_is_unk_dom = 1.0 if dom[i, k, 0] == 1 else 0.0
            # Diversity minus tandem copy count (key heuristic distinguishing BGC vs tandem array!)
            div_ratio = n_uniq_clu / max(1.0, float(n_w))
            dom_per_clu = n_uniq_dom / max(1.0, float(n_uniq_clu))
            feats.append([
                g_n_dom, g_is_unk_dom, float(geom[i, k, 0]), float(geom[i, k, 2]),
                float(geom[i, k, 3]), float(geom[i, k, 4]), float(geom[i, k, 5]), float(geom[i, k, 6]),
                float(n_uniq_dom), float(n_has_dom_genes) / n_w, float(n_uniq_clu),
                same_clu_frac, div_ratio, dom_per_clu, strand_plus_frac, strand_switches,
                tandem_frac, mean_lgap, mean_rgap, mean_len, mean_cis_v,
            ])
            ys.append(int(y[i, k]))
            is_h3_gene.append(bool(h3[i]))
            win_ids.append(i)
    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(is_h3_gene, dtype=bool),
        np.asarray(win_ids, dtype=np.int64),
    )


def eval_scores(y_true: np.ndarray, y_score: np.ndarray, h3_mask: np.ndarray) -> dict:
    out = {}
    def pack(mask: np.ndarray) -> dict:
        yt, ys = y_true[mask], y_score[mask]
        if len(yt) == 0 or yt.sum() == 0 or yt.sum() == len(yt):
            return {"n": int(len(yt)), "pos": int(yt.sum()), "auprc": None, "auroc": None}
        return {
            "n": int(len(yt)), "pos": int(yt.sum()),
            "auprc": round(float(average_precision_score(yt, ys)), 6),
            "auroc": round(float(roc_auc_score(yt, ys)), 6),
        }
    out["all"] = pack(np.ones(len(y_true), dtype=bool))
    out["pos_vs_h3_tandem"] = pack((y_true == 1) | h3_mask)
    out["pos_vs_h1_bg"] = pack((y_true == 1) | (~h3_mask))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-npz", required=True)
    p.add_argument("--val-npz", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--half-win", type=int, default=4)
    args = p.parse_args()

    Xtr, ytr, _, _ = featurize_npz(Path(args.train_npz), half_win=args.half_win)
    Xva, yva, h3va, _ = featurize_npz(Path(args.val_npz), half_win=args.half_win)

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva)

    lr = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=0)
    lr.fit(Xtr_s, ytr)
    lr_p = lr.predict_proba(Xva_s)[:, 1]

    gb = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, class_weight="balanced", random_state=0)
    gb.fit(Xtr, ytr)
    gb_p = gb.predict_proba(Xva)[:, 1]

    res = {
        "train_npz": args.train_npz,
        "val_npz": args.val_npz,
        "n_train_genes": int(len(ytr)), "n_train_pos": int(ytr.sum()),
        "n_val_genes": int(len(yva)), "n_val_pos": int(yva.sum()),
        "B1a_logreg": eval_scores(yva, lr_p, h3va),
        "B1b_gbdt": eval_scores(yva, gb_p, h3va),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
