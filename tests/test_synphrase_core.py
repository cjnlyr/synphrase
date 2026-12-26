"""Unit & real-data smoke tests for SynPhrase Phase 0."""

from __future__ import annotations

from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from synphrase_model import (  # noqa: E402
    RCEquivariantMotifConv1d,
    SynPhraseConfig,
    SynPhraseModel,
    count_parameters,
    info_nce_cohesion_loss,
)
from gene_sentence_builder import build_species_sentences, revcomp  # noqa: E402


def test_rc_equivariant_motif_layer() -> None:
    torch.manual_seed(0)
    layer = RCEquivariantMotifConv1d(n_motifs=16, kernel_size=11)
    x = torch.zeros(4, 4, 64)
    idx = torch.randint(0, 4, (4, 64))
    x.scatter_(1, idx.unsqueeze(1), 1.0)
    x_rc = x.flip(dims=(1, 2))
    y = layer.strand_invariant_scan(x)
    y_rc = layer.strand_invariant_scan(x_rc)
    max_diff = (y_rc - y.flip(dims=(-1,))).abs().max().item()
    assert max_diff < 1e-5, f"RC equivariance violated: max_diff={max_diff}"


def test_synphrase_ablation_modes_and_backward() -> None:
    torch.manual_seed(42)
    B, L, M, W = 2, 16, 4, 256
    domain_ids = torch.randint(0, 100, (B, L, M))
    domain_ids[:, -3:, :] = 0
    cluster_ids = torch.randint(0, 500, (B, L))
    cluster_ids[:, -3:] = 0
    gene_mask = torch.ones((B, L), dtype=torch.bool)
    gene_mask[:, -3:] = False

    cis_dna = torch.zeros(B, L, 4, W)
    idx = torch.randint(0, 4, (B, L, W))
    cis_dna.scatter_(2, idx.unsqueeze(2), 1.0)
    cis_dna[:, 0, :, :] = 0.0  # fully masked gene edge case
    geom = torch.randn(B, L, 7)

    modes = [
        ("B2_pfam_only", dict(use_cis_cnn=False, use_phrase_cnn=False, use_geometry=False, use_cluster_id=False)),
        ("B3_no_cnn", dict(use_cis_cnn=False, use_phrase_cnn=False, use_geometry=True, use_cluster_id=True)),
        ("B4_no_cis", dict(use_cis_cnn=False, use_phrase_cnn=True, use_geometry=True, use_cluster_id=True)),
        ("B5_full", dict(use_cis_cnn=True, use_phrase_cnn=True, use_geometry=True, use_cluster_id=True)),
    ]
    for name, kw in modes:
        cfg = SynPhraseConfig(
            vocab_domain=200, vocab_cluster=600, d_model=128, n_heads=4, n_layers=4,
            cis_len=W, cis_channels=32, cis_emb_dim=64, max_seq_len=L, **kw
        )
        model = SynPhraseModel(cfg)
        out = model(domain_ids, gene_mask, cluster_ids, None, cis_dna, geom)
        assert not torch.isnan(out["bgc_bio_logits"]).any(), f"NaN in {name}"
        loss = (
            out["bgc_bio_logits"][gene_mask].pow(2).mean()
            + out["bgc_cls_logits"][gene_mask].pow(2).mean()
            + out["bgc_bin_logits"][gene_mask].pow(2).mean()
            + out["mlm_logits"][gene_mask].pow(2).mean()
        )
        if "cis_z" in out:
            z_flat = out["cis_z"][gene_mask]
            pairs = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.long)
            loss = loss + 0.1 * info_nce_cohesion_loss(z_flat, pairs)
        loss.backward()
        assert all(
            (p.grad is not None and torch.isfinite(p.grad).all())
            for p in model.parameters()
            if p.requires_grad
        ), f"Bad grad in {name}"
        assert count_parameters(model) > 0


def test_phrase_cnn_epoch0_equivalence() -> None:
    """Zero-init MultiScalePhraseCNN must preserve base model outputs exactly at ep0."""
    torch.manual_seed(7)
    B, L, M = 2, 12, 4
    domain_ids = torch.randint(1, 50, (B, L, M))
    cluster_ids = torch.randint(1, 100, (B, L))
    gene_mask = torch.ones((B, L), dtype=torch.bool)
    geom = torch.randn(B, L, 7)

    base_cfg = SynPhraseConfig(
        vocab_domain=100, vocab_cluster=200, d_model=64, n_heads=4, n_layers=4,
        max_seq_len=L, use_cis_cnn=False, use_phrase_cnn=False, dropout=0.0, modality_dropout=0.0
    )
    plug_cfg = SynPhraseConfig(
        vocab_domain=100, vocab_cluster=200, d_model=64, n_heads=4, n_layers=4,
        max_seq_len=L, use_cis_cnn=False, use_phrase_cnn=True, dropout=0.0, modality_dropout=0.0
    )
    base = SynPhraseModel(base_cfg).eval()
    plug = SynPhraseModel(plug_cfg).eval()
    plug.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        yb = base(domain_ids, gene_mask, cluster_ids, None, None, geom)["bgc_bin_logits"]
        yp = plug(domain_ids, gene_mask, cluster_ids, None, None, geom)["bgc_bin_logits"]
    diff = (yb - yp).abs().max().item()
    assert diff < 1e-6, f"Epoch-0 equivalence failed: diff={diff}"


def test_cis_cnn_all_zero_masked_emits_zero() -> None:
    torch.manual_seed(1)
    cfg = SynPhraseConfig(
        vocab_domain=100, vocab_cluster=200, d_model=64, n_heads=4, n_layers=2,
        cis_len=128, cis_channels=32, cis_emb_dim=32, max_seq_len=4, use_cis_cnn=True
    )
    model = SynPhraseModel(cfg).eval()
    x_zero = torch.zeros(1, 2, 4, 128)
    m = torch.ones((1, 2), dtype=torch.bool)
    with torch.no_grad():
        cis_word, _ = model.encode_cis(x_zero, m)
    assert cis_word.abs().max().item() == 0.0


def test_real_genome_chr_extraction_optional() -> None:
    import os
    fna_s = os.environ.get("SYNPHRASE_TEST_FNA", "")
    gff_s = os.environ.get("SYNPHRASE_TEST_GFF", "")
    seqid = os.environ.get("SYNPHRASE_TEST_SEQID", "Chr09")
    assert revcomp("ATGCNN") == "NNGCAT"
    if not (fna_s and gff_s):
        return
    fna, gff = Path(fna_s), Path(gff_s)
    if not (fna.exists() and gff.exists()):
        return
    out_dir = Path(os.environ.get("SYNPHRASE_TEST_OUT", "/tmp/synphrase_smoke_chr"))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_species_sentences(
        species="smoke_chr",
        fasta_path=fna,
        gff_path=gff,
        out_dir=out_dir,
        window_bp=1024,
        anchor_mode="cds",
        seqids={seqid},
    )
    assert manifest["n_seqids"] == 1
    assert manifest["n_genes"] > 500
    assert 0.5 < manifest["mean_valid_cis_frac"] <= 1.0
