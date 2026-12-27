"""Stage 2 v2 Proof Campaign Orchestrator for SynPhrase (Cluster-Free 2x2 + Blind Selection).

Key scientific & speed upgrades over v1 (grounded in Bacformer/gLM2/BiGCARP/BPNet/DART-Eval audit):
  - Drops 112k-400k discrete cluster_id embedding & untied softmax (~57.6M noisy OOV params).
    Uses universal Pfam domain tokens + genomic geometry (+ optional frozen ESM-2 continuous vectors).
  - Expands Cis-CNN dilations to (1, 2, 4, 8, 16, 32, 64) => 519 bp receptive field inside 1024 bp.
  - Filters overlapping divergent (-/+) promoter pairs on the fly inside InfoNCE.
  - Decouples checkpoint epoch selection from held-out botanical-order test sets via
    `--selection-mode inner_val` (or `fixed_last`), making Order-LOOO strictly blind.
  - Runs 5-10x faster than v1 on T4/A100, enabling multi-seed (0,1,2) + optional `--skip-microbial`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


V2_PRESETS = ["V2_pfam_base", "V2_phrase", "V2_cis", "V2_full"]


def run_cmd(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--b1-dir", default="")
    p.add_argument("--folds", default="0,1,2,3")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--micro-epochs", type=int, default=20)
    p.add_argument("--pre-epochs", type=int, default=25)
    p.add_argument("--ft-epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--pos-weight", type=float, default=4.0)
    p.add_argument("--mlm-mask-prob", type=float, default=0.15)
    p.add_argument("--selection-mode", choices=["inner_val", "fixed_last"], default="inner_val")
    p.add_argument("--inner-val-frac", type=float, default=0.20)
    p.add_argument("--skip-microbial", action="store_true")
    p.add_argument("--use-prot-emb", action="store_true")
    p.add_argument("--use-prot-emb-mlm", action="store_true")
    p.add_argument("--presets", default=",".join(V2_PRESETS))
    args = p.parse_args()

    src_dir = Path(__file__).resolve().parent
    shards = Path(args.shards_dir)
    out_root = Path(args.out_root)
    eval_dir = out_root / "evals"
    h4_dir = out_root / "h4_spacer"
    eval_dir.mkdir(parents=True, exist_ok=True)
    h4_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((shards / "shards_meta.json").read_text(encoding="utf-8"))
    vd = max(16, int(meta["vocab_domain"]) + 4)
    vc = max(16, int(meta["vocab_cluster"]) + 4)
    cis_len = int(meta["window_bp"])

    common_arch = [
        "--vocab-domain", str(vd),
        "--vocab-cluster", str(vc),
        "--cis-len", str(cis_len),
        "--n-bgc-classes", "5",
        "--d-model", str(args.d_model),
        "--n-heads", str(args.n_heads),
        "--n-layers", str(args.n_layers),
        "--batch-size", str(args.batch_size),
    ]
    if args.use_prot_emb:
        common_arch.append("--use-prot-emb")

    presets = [x.strip() for x in args.presets.split(",") if x.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    for preset in presets:
        # 2A: Self-supervised plant Pfam (+ optional ESM-2 cosine MLM) + filtered Cis-CNN InfoNCE
        p_dir = out_root / f"2a_pretrain_{preset}"
        if not (p_dir / "DONE.json").exists():
            pre_extra = ["--mlm-mask-prob", str(args.mlm_mask_prob)]
            if args.use_prot_emb_mlm:
                pre_extra.append("--use-prot-emb-mlm")
            run_cmd([
                sys.executable, "-u", str(src_dir / "train_synphrase.py"),
                "--stage", "pretrain", "--preset", preset, "--seed", "0",
                "--epochs", str(args.pre_epochs), "--lr", "3e-4",
                *common_arch, *pre_extra,
                "--train-npz", str(shards / "pretrain_train.npz"),
                "--val-npz", str(shards / "pretrain_val.npz"),
                "--out-dir", str(p_dir),
            ])

        # 2B: Optional cross-kingdom microbial MIBiG 5.0 transfer (--freeze-cis protects plant Cis-CNN)
        m_dir = out_root / f"2b_microbial_{preset}"
        if (not args.skip_microbial) and (shards / "microbial_train.npz").exists() and not (m_dir / "DONE.json").exists():
            init_args = ["--init-ckpt", str(p_dir / "best.pt")] if (p_dir / "best.pt").exists() else []
            run_cmd([
                sys.executable, "-u", str(src_dir / "train_synphrase.py"),
                "--stage", "finetune", "--preset", preset, "--seed", "0",
                "--epochs", str(args.micro_epochs), "--lr", "2e-4", "--freeze-cis",
                "--pos-weight", str(args.pos_weight), "--selection-mode", "val_auprc",
                *common_arch, *init_args,
                "--train-npz", str(shards / "microbial_train.npz"),
                "--val-npz", str(shards / "microbial_val.npz"),
                "--out-dir", str(m_dir),
            ])

        # 2C: Strictly blind Order-LOOO fine-tuning + calibrated eval + H4 spacer stress test
        ft_init = m_dir / "best.pt" if ((not args.skip_microbial) and (m_dir / "best.pt").exists()) else p_dir / "best.pt"
        for fold in folds:
            tr_npz = shards / f"bgc_fold{fold}_train.npz"
            va_npz = shards / f"bgc_fold{fold}_val.npz"
            if not (tr_npz.exists() and va_npz.exists()):
                continue
            for seed in seeds:
                r_dir = out_root / f"2c_ft_fold{fold}_{preset}_s{seed}"
                if not (r_dir / "DONE.json").exists():
                    init_args = ["--init-ckpt", str(ft_init)] if ft_init.exists() else []
                    run_cmd([
                        sys.executable, "-u", str(src_dir / "train_synphrase.py"),
                        "--stage", "finetune", "--preset", preset, "--seed", str(seed),
                        "--epochs", str(args.ft_epochs), "--lr", "2e-4",
                        "--pos-weight", str(args.pos_weight),
                        "--selection-mode", args.selection_mode,
                        "--inner-val-frac", str(args.inner_val_frac),
                        "--log-diag-val",
                        *common_arch, *init_args,
                        "--train-npz", str(tr_npz),
                        "--val-npz", str(va_npz),
                        "--out-dir", str(r_dir),
                    ])
                ej = eval_dir / f"eval_fold{fold}_{preset}_s{seed}.json"
                if not ej.exists():
                    run_cmd([
                        sys.executable, "-u", str(src_dir / "eval_synphrase.py"),
                        "--ckpt", str(r_dir / "best.pt"),
                        "--val-npz", str(va_npz),
                        "--out-json", str(ej),
                    ])
                if seed == 0:
                    hj = h4_dir / f"h4_fold{fold}_{preset}_s0.json"
                    if not hj.exists():
                        run_cmd([
                            sys.executable, "-u", str(src_dir / "validate_h4_spacer.py"),
                            "--ckpt", str(r_dir / "best.pt"),
                            "--val-npz", str(va_npz),
                            "--out-json", str(hj),
                        ])

    # 2D: Raw-JSON aggregate & exact v2 2x2 interaction delta
    cmd_agg = [
        sys.executable, "-u", str(src_dir / "analyze_ablation_matrix.py"),
        "--eval-dir", str(eval_dir),
        "--out-json", str(out_root / "ablation_summary.json"),
        "--out-md", str(out_root / "ablation_summary.md"),
    ]
    if args.b1_dir:
        cmd_agg += ["--b1-dir", args.b1_dir]
    run_cmd(cmd_agg)
    print("[STAGE2_V2_CAMPAIGN_DONE]", flush=True)


if __name__ == "__main__":
    main()
