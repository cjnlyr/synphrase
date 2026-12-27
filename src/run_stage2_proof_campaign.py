"""Stage 2 End-to-End Proof Campaign Orchestrator for SynPhrase (Colab L4 / A100).

Runs the full 3-step proof sequence on identical strict Order-LOOO Pfam+Cluster shards:
  2A. Cross-kingdom pre-supervision on 2,615 non-plant MIBiG 5.0 BGCs (0 plant leaks).
  2B. Self-supervised plant "gene-as-word" pretraining (MGWM + Cis-Regulatory InfoNCE).
  2C. Full 2x2 + baseline ablation matrix across held-out orders x seeds:
        Presets: B2_pfam_only, B3_no_cnn, B4_no_cis, B5_cis_only, B5_full
        Outputs: DONE.json, best.pt, eval_fold{f}_{preset}_s{s}.json, h4_fold{f}_{preset}_s{s}.json
  2D. Automatically runs analyze_ablation_matrix.py to emit raw-JSON-computed table + 2x2 delta!

Resumable: skips any step whose DONE.json / output JSON already exists.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PRESETS = ["B2_pfam_only", "B3_no_cnn", "B4_no_cis", "B5_cis_only", "B5_full"]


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
    p.add_argument("--presets", default=",".join(PRESETS))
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

    presets = [x.strip() for x in args.presets.split(",") if x.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    for preset in presets:
        # 2A: Self-supervised plant MGWM + Cis-CNN InfoNCE pretraining (learns plant grammar first)
        p_dir = out_root / f"2a_pretrain_{preset}"
        if not (p_dir / "DONE.json").exists():
            run_cmd([
                sys.executable, "-u", str(src_dir / "train_synphrase.py"),
                "--stage", "pretrain", "--preset", preset, "--seed", "0",
                "--epochs", str(args.pre_epochs), "--lr", "3e-4",
                *common_arch,
                "--train-npz", str(shards / "pretrain_train.npz"),
                "--val-npz", str(shards / "pretrain_val.npz"),
                "--out-dir", str(p_dir),
            ])

        # 2B: Cross-kingdom microbial MIBiG 5.0 transfer (--freeze-cis protects plant Cis-CNN from AdamW decay)
        m_dir = out_root / f"2b_microbial_{preset}"
        if (shards / "microbial_train.npz").exists() and not (m_dir / "DONE.json").exists():
            init_args = ["--init-ckpt", str(p_dir / "best.pt")] if (p_dir / "best.pt").exists() else []
            run_cmd([
                sys.executable, "-u", str(src_dir / "train_synphrase.py"),
                "--stage", "finetune", "--preset", preset, "--seed", "0",
                "--epochs", str(args.micro_epochs), "--lr", "2e-4", "--freeze-cis",
                *common_arch, *init_args,
                "--train-npz", str(shards / "microbial_train.npz"),
                "--val-npz", str(shards / "microbial_val.npz"),
                "--out-dir", str(m_dir),
            ])

        # 2C: Strict Order-LOOO fine-tuning + H3/boundary eval + H4 spacer stress test
        ft_init = m_dir / "best.pt" if (m_dir / "best.pt").exists() else p_dir / "best.pt"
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

    # 2D: Raw-JSON aggregate & 2x2 factorial delta report
    cmd_agg = [
        sys.executable, "-u", str(src_dir / "analyze_ablation_matrix.py"),
        "--eval-dir", str(eval_dir),
        "--out-json", str(out_root / "ablation_summary.json"),
        "--out-md", str(out_root / "ablation_summary.md"),
    ]
    if args.b1_dir:
        cmd_agg += ["--b1-dir", args.b1_dir]
    run_cmd(cmd_agg)
    print("[STAGE2_PROOF_CAMPAIGN_DONE]", flush=True)


if __name__ == "__main__":
    main()
