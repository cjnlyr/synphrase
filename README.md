# SynPhrase

Dual-modality **gene-as-word + cis-regulatory CNN** genomic language model for plant biosynthetic and defense gene-cluster discovery.

## Architecture

- **Gene-as-word representation**: Multi-domain Pfam/InterPro attention pooling (explicitly distinguishing `NO_DOMAIN=1` from `PAD=0`) + homology cluster token (`MMseqs2`) + optional frozen protein LM vector + strand/gap/tandem syntactic geometry.
- **Cis-regulatory morpheme encoder (CNN #1)**: Exact reverse-complement equivariant `k=11` motif filter followed by 4 dual-branch gated dilated residual blocks (`d=1,2,4,8`) over neighbor-CDS-only masked 5' upstream DNA (`bias=False` guarantees exact zero output on fully masked promoters).
- **Sentence-level phrase encoder (CNN #2 + RoPE Transformer)**: Zero-initialized residual multi-scale dilated 1D phrase CNN (`(k=3,d=1), (k=3,d=2), (k=5,d=2), (k=3,d=4)`) interleaved with Pre-LN RoPE + SwiGLU Transformer blocks.
- **Ablation presets**: `B2_pfam_only`, `B3_no_cnn`, `B4_no_cis`, `B5_full`.

## Public Data Provenance

- **MIBiG 5.0**: Zenodo `10.5281/zenodo.25530225` (summary table in `data/mibig5/` covers 3,234 entries classified via NCBI Taxonomy: 55 Viridiplantae entries with coordinates).
- **Ensembl Plants release-63**: `configs/genome_panel_v2.csv` (20 verified multi-order core angiosperm genomes, downloaded directly on Colab/Linux by `scripts/stage1_build_dataset.py`).

## Quick Start (Google Colab)

```bash
git clone https://github.com/cjnlyr/synphrase.git /content/synphrase_code
pytest -v /content/synphrase_code/tests/test_synphrase_core.py
```

See `scripts/stage1_build_dataset.py` (`download`, `extract`, `cluster`, `build-shards`) and `src/train_synphrase.py` (`pretrain`, `finetune`).
