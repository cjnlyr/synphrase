"""Unit tests for SynPhrase v2 upgrades (cluster-free 2x2, 519bp Cis-CNN RF,
divergent-promoter InfoNCE filter, blind inner_val selection, ESM-2 cosine MLM,
and calibrated threshold-free span evaluation).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from synphrase_model import CisRegulatoryCNN, SynPhraseConfig, SynPhraseModel, count_parameters
from train_synphrase import (
    ABLATION_PRESETS,
    filter_nonoverlap_divergent_pairs,
    make_synthetic_smoke_npz,
    parse_args,
    run_training,
)


def test_v2_presets_eliminate_cluster_params_and_expand_rf() -> None:
    for name in ("V2_pfam_base", "V2_phrase", "V2_cis", "V2_full"):
        cfg = SynPhraseConfig(vocab_domain=10623, vocab_cluster=112628, d_model=256, n_heads=8, n_layers=4, **ABLATION_PRESETS[name])
        m = SynPhraseModel(cfg)
        n_params = count_parameters(m)
        assert not hasattr(m, "cluster_emb"), f"{name} must not build cluster_emb"
        assert m.mlm_head.out_features == 10623
        assert n_params < 10_000_000, f"{name} bloated params: {n_params}"

    # Verify analytical & empirical convolutional RF (bypass GroupNorm global stats to isolate conv span):
    # v1 (RF=71bp) CANNOT see 200bp away; v2 (RF=519bp) CAN!
    torch.manual_seed(0)
    cis_v1 = CisRegulatoryCNN(channels=32, emb_dim=64, dropout=0.0, dilations=(1, 2, 4, 8)).eval()
    cis_v2 = CisRegulatoryCNN(channels=32, emb_dim=64, dropout=0.0, dilations=(1, 2, 4, 8, 16, 32, 64)).eval()
    for mod in (cis_v1, cis_v2):
        for blk in mod.blocks:
            blk.norm = torch.nn.Identity()
            torch.nn.init.normal_(blk.pw_out.weight, std=0.1)
    assert 11 + sum((5 - 1) * d for d in cis_v1.dilations) == 71
    assert 11 + sum((5 - 1) * d for d in cis_v2.dilations) == 519

    def hidden_at_500(mod: CisRegulatoryCNN, seq: torch.Tensor) -> torch.Tensor:
        valid = (seq.abs().sum(dim=1, keepdim=True) > 0).to(seq.dtype)
        h = torch.nn.functional.gelu(mod.motif(seq)) * valid
        for blk in mod.blocks:
            h = blk(h, valid)
        return h[:, :, 500].detach()

    x1 = torch.zeros(1, 4, 1024); x1[0, torch.randint(0, 4, (1024,)), torch.arange(1024)] = 1.0
    x2 = x1.clone(); x2[0, :, 300] = torch.roll(x2[0, :, 300], 1)  # flip base 200 bp upstream of pos 500
    d_v1 = float((hidden_at_500(cis_v1, x1) - hidden_at_500(cis_v1, x2)).abs().max())
    d_v2 = float((hidden_at_500(cis_v2, x1) - hidden_at_500(cis_v2, x2)).abs().max())
    assert d_v1 == 0.0, f"v1 (RF=71bp) unexpectedly saw 200bp away: {d_v1}"
    assert d_v2 > 0.0, f"v2 (RF=519bp) failed to see 200bp away: {d_v2}"


def test_v1_config_backward_compatibility() -> None:
    old_cfg_dict = dict(
        vocab_domain=100, vocab_cluster=200, prot_emb_dim=0, d_model=64, n_heads=4, n_layers=2,
        ffn_mult=8 / 3, dropout=0.1, modality_dropout=0.1, cis_len=128, cis_channels=16,
        cis_emb_dim=32, geom_dim=7, n_bgc_classes=5, n_bio_tags=3, max_seq_len=32,
        use_cis_cnn=True, use_phrase_cnn=True, use_geometry=True, use_transformer=True, use_cluster_id=True,
    )
    cfg = SynPhraseConfig(**old_cfg_dict)
    assert tuple(cfg.cis_dilations) == (1, 2, 4, 8)
    m = SynPhraseModel(cfg)
    assert len(m.cis_cnn.blocks) == 4


def test_divergent_promoter_overlap_filter() -> None:
    # Pair (0,1): (-, +) with right_gap = 500 bp < 2*1024 -> MUST DROP
    # Pair (2,3): (-, +) with right_gap = 2500 bp >= 2*1024 -> KEEP
    # Pair (4,5): (+, +) codirectional with right_gap = 300 bp -> KEEP
    geom = torch.zeros(1, 8, 7)
    geom[0, 0, 1] = 1.0; geom[0, 0, 3] = math.log1p(500); geom[0, 1, 0] = 1.0
    geom[0, 2, 1] = 1.0; geom[0, 2, 3] = math.log1p(2500); geom[0, 3, 0] = 1.0
    geom[0, 4, 0] = 1.0; geom[0, 4, 3] = math.log1p(300); geom[0, 5, 0] = 1.0
    pp = torch.tensor([[[0, 1], [2, 3], [4, 5], [-1, -1]]], dtype=torch.long)
    kept, dropped = filter_nonoverlap_divergent_pairs(pp, geom, cis_len=1024)
    assert dropped == 1
    assert kept[0].tolist() == [[2, 3], [4, 5]]


def test_esm2_continuous_masked_mlm_backward() -> None:
    cfg = SynPhraseConfig(
        vocab_domain=64, vocab_cluster=16, prot_emb_dim=32, d_model=64, n_heads=4, n_layers=2,
        cis_len=128, cis_channels=16, cis_emb_dim=32, max_seq_len=16,
        use_cis_cnn=True, use_phrase_cnn=True, use_geometry=True, use_cluster_id=False,
        use_prot_emb_mlm=True, cis_dilations=(1, 2, 4, 8, 16, 32),
    )
    m = SynPhraseModel(cfg)
    dom = torch.randint(3, 64, (2, 16, 4))
    gm = torch.ones(2, 16, dtype=torch.bool)
    pe = torch.randn(2, 16, 32)
    cis = torch.zeros(2, 16, 4, 128); cis[:, :, 0, :] = 1.0
    geom = torch.randn(2, 16, 7)
    out = m(dom, gm, None, pe, cis, geom)
    loss = (1.0 - torch.nn.functional.cosine_similarity(out["prot_mlm_pred"], pe, dim=-1)).mean()
    loss.backward()
    assert m.prot_mlm_head[0].weight.grad is not None and float(m.prot_mlm_head[0].weight.grad.abs().sum()) > 0.0
    assert m.cis_cnn.motif.weight.grad is not None and float(m.cis_cnn.motif.weight.grad.abs().sum()) > 0.0


def test_blind_inner_val_and_calibrated_eval(tmp_path: Path) -> None:
    tr = tmp_path / "tr.npz"
    va = tmp_path / "va.npz"
    out_dir = tmp_path / "run_v2"
    make_synthetic_smoke_npz(tr, n=20, L=16, M=4, W=128)
    make_synthetic_smoke_npz(va, n=8, L=16, M=4, W=128)
    sys.argv = [
        "train_synphrase.py", "--stage", "finetune", "--preset", "V2_full", "--cpu",
        "--train-npz", str(tr), "--val-npz", str(va), "--out-dir", str(out_dir),
        "--epochs", "2", "--batch-size", "8", "--vocab-domain", "200", "--vocab-cluster", "600",
        "--d-model", "64", "--n-heads", "4", "--n-layers", "2", "--cis-len", "128",
        "--cis-channels", "16", "--cis-emb-dim", "32", "--n-bgc-classes", "5",
        "--selection-mode", "inner_val", "--pos-weight", "4.0", "--data-kind", "SYNTHETIC_SOFTWARE_SMOKE",
    ]
    res = run_training(parse_args())
    assert res["selection_mode"] == "inner_val"
    assert res["best_metric_name"] == "inner_val_auprc"
    assert res["inner_val_n"] >= 2 and (out_dir / "last.pt").exists()

    ej = tmp_path / "eval_v2.json"
    subprocess.run(
        [sys.executable, str(SRC_DIR / "eval_synphrase.py"), "--ckpt", str(out_dir / "best.pt"), "--val-npz", str(va), "--out-json", str(ej), "--cpu"],
        check=True,
    )
    ed = json.loads(ej.read_text(encoding="utf-8"))
    assert ed["selection_mode"] == "inner_val"
    assert "brier_score" in ed["calibration"]
    assert "recall_at_top_0.5pct" in ed["budgeted_top_0.5pct"]
    assert ed["oracle_best_f1"]["note"] == "ORACLE_UPPER_BOUND_NOT_FOR_SELECTION"
