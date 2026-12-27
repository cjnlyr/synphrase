"""SynPhrase: Dual-Modality Gene-Word + Cis-Regulatory CNN Genomic Language Model.

Core design principles (anti-scoop vs PlantBGC arXiv:2607.27258 & plantiSMASH 2.0):
  1. Three-channel gene-as-word token:
       - Meaning: Pfam/InterPro domain bag + homology cluster ID + optional frozen protein LM vec
       - Morpheme (CNN #1): RC-equivariant motif filter + gated dilated 1D CNN over
         neighbor-CDS-masked 5' cis-regulatory DNA
       - Geometry: strand, log intergenic gaps, gene length, local tandem-paralog flag, valid cis frac
  2. Sentence-level encoder:
       - Phrase Detector (CNN #2): zero-init residual multi-scale gated dilated 1D CNN
         (kernels 3/5, dilations 1/2/4) tolerant to interspersed non-biosynthetic spacer genes
       - Context Encoder: compact Pre-LN Transformer with Rotary Positional Embeddings (RoPE) & SwiGLU
  3. Ablation-ready switches (use_cis_cnn, use_phrase_cnn, use_geometry, use_transformer)
     so B2 (Pfam-only Transformer), B3 (No-CNN), B4 (No-Cis), and B5 (Full SynPhrase)
     run on identical splits and training loops.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SynPhraseConfig:
    vocab_domain: int = 20000          # 0=PAD, 1=NO_DOMAIN, 2=MASK, 3..=domains
    vocab_cluster: int = 50000         # 0=PAD, 1=UNK, 2=MASK, 3..=homology clusters
    prot_emb_dim: int = 0              # optional frozen ESM-2 / profile embedding dim
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    ffn_mult: float = 8 / 3
    dropout: float = 0.15
    modality_dropout: float = 0.10
    cis_len: int = 1024
    cis_channels: int = 64
    cis_emb_dim: int = 128
    cis_dilations: tuple[int, ...] = (1, 2, 4, 8)
    geom_dim: int = 7                  # [+, -, log1p(lgap), log1p(rgap), log1p(glen), tandem, valid_frac]
    n_bgc_classes: int = 13            # 0=non-BGC + 12 plant BGC classes (configurable)
    n_bio_tags: int = 3                # 0=O (outside), 1=B (start), 2=I (inside)
    max_seq_len: int = 128
    use_cis_cnn: bool = True
    use_phrase_cnn: bool = True
    use_geometry: bool = True
    use_transformer: bool = True
    use_cluster_id: bool = True
    use_prot_emb_mlm: bool = False     # Bacformer-style continuous masked protein-emb prediction


# ---------------------------------------------------------------------------
# CNN #1: RC-Equivariant Local Motif Layer + Dual-Branch Gated Dilated Cis-CNN
# ---------------------------------------------------------------------------

class RCEquivariantMotifConv1d(nn.Module):
    """First-layer DNA motif scanner with exact reverse-complement weight sharing.

    Input alphabet order is strictly [A, C, G, T] so complement swaps [3, 2, 1, 0]
    and flips along sequence length (-1). Output concatenates forward and RC responses
    per motif (shape [N, 2 * out_motifs, L]) OR max-pools/adds for strand-invariant motifs.
    Here we return [N, 2 * out_motifs, L] so:
      - strand-invariant downstream pooling gets symmetric motif presence, and
      - directional downstream dilated layers retain motif position relative to TSS/CDS.
    """

    def __init__(self, n_motifs: int = 32, kernel_size: int = 11) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for symmetric same-padding")
        self.n_motifs = n_motifs
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.weight = nn.Parameter(torch.empty(n_motifs, 4, kernel_size))
        self.bias = nn.Parameter(torch.zeros(n_motifs))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def rc_weight(self) -> torch.Tensor:
        # Complement channels (A<->T, C<->G via reverse [3,2,1,0]) & flip sequence dim
        return self.weight.flip(dims=(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 4, L]
        y_fwd = F.conv1d(x, self.weight, self.bias, padding=self.pad)
        y_rc = F.conv1d(x, self.rc_weight(), self.bias, padding=self.pad)
        return torch.cat([y_fwd, y_rc], dim=1)  # [N, 2*n_motifs, L]

    def strand_invariant_scan(self, x: torch.Tensor) -> torch.Tensor:
        """Exact equivariance helper: scan(RC(x)) == flip(scan(x), -1)."""
        y_fwd = F.conv1d(x, self.weight, self.bias, padding=self.pad)
        y_rc = F.conv1d(x, self.rc_weight(), self.bias, padding=self.pad)
        return torch.maximum(y_fwd, y_rc)


class GatedDilatedConvBlock(nn.Module):
    """ConvNova-inspired dual-branch gated dilated 1D residual block."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.norm = nn.GroupNorm(num_groups=8 if channels % 8 == 0 else 1, num_channels=channels)
        self.dw_conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, dilation=dilation, padding=pad, groups=channels
        )
        self.pw_val = nn.Conv1d(channels, channels, kernel_size=1)
        self.pw_gate = nn.Conv1d(channels, channels, kernel_size=1)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        # Zero-init residual projection for stable optimization and ep0 equivalence
        nn.init.zeros_(self.pw_out.weight)
        nn.init.zeros_(self.pw_out.bias)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [N, C, L], mask: [N, 1, L] float (1=valid, 0=N/pad)
        h = self.norm(x)
        if mask is not None:
            h = h * mask
        v = F.gelu(self.pw_val(self.dw_conv(h)))
        g = F.silu(self.pw_gate(h))
        out = self.pw_out(self.drop(v * g))
        if mask is not None:
            out = out * mask
        return x + out


class CisRegulatoryCNN(nn.Module):
    """Encodes per-gene 5' cis-regulatory DNA ([N, 4, W]) -> [N, cis_emb_dim].

    Respects V6-B findings:
      - Neighbor-CDS-masked bases (all-zero vectors) are explicitly masked during pooling.
      - Combines global masked max/mean + 3 directional distance bins (distal, mid, proximal)
        so promoter position relative to 5' start is retained without fragile raw-coordinate overfitting.
    """

    def __init__(
        self,
        channels: int = 64,
        emb_dim: int = 128,
        dropout: float = 0.1,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        assert channels % 2 == 0, "channels must be even for RC motif pairs"
        self.dilations = tuple(int(d) for d in dilations)
        self.motif = RCEquivariantMotifConv1d(n_motifs=channels // 2, kernel_size=11)
        self.blocks = nn.ModuleList([
            GatedDilatedConvBlock(channels, kernel_size=5, dilation=d, dropout=dropout)
            for d in self.dilations
        ])
        # Pooled features: global mean + global max + 3 bin means = 5 * channels
        self.proj = nn.Sequential(
            nn.Linear(channels * 5, emb_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 4, L] one-hot (all zeros = masked N / padding)
        valid = (x.abs().sum(dim=1, keepdim=True) > 0).to(x.dtype)  # [N, 1, L]
        h = F.gelu(self.motif(x)) * valid
        for blk in self.blocks:
            h = blk(h, valid)

        # Global masked mean
        denom = valid.sum(dim=-1).clamp(min=1.0)
        g_mean = (h * valid).sum(dim=-1) / denom
        # Global masked max (safe for all-zero rows)
        has_any = (valid.sum(dim=-1) > 0)
        h_masked_neg = h.masked_fill(valid == 0, -1e4)
        g_max = h_masked_neg.max(dim=-1).values
        g_max = torch.where(has_any, g_max, torch.zeros_like(g_max))

        # Three directional bins along [0..L] (distal 50%, mid 35%, proximal 15%)
        L = h.shape[-1]
        b1 = max(1, int(L * 0.50))
        b2 = max(b1 + 1, int(L * 0.85))
        bins = []
        for s, e in [(0, b1), (b1, b2), (b2, L)]:
            hv = h[:, :, s:e] * valid[:, :, s:e]
            dv = valid[:, :, s:e].sum(dim=-1).clamp(min=1.0)
            bins.append(hv.sum(dim=-1) / dv)

        feat = torch.cat([g_mean, g_max, *bins], dim=-1)
        out = self.proj(feat)
        # Ensure completely masked sequences emit exact zeros (no phantom shortcut)
        return out * has_any.to(out.dtype)


# ---------------------------------------------------------------------------
# CNN #2: Multi-Scale Spacer-Tolerant 1D Phrase CNN (gene-sentence level)
# ---------------------------------------------------------------------------

class MultiScalePhraseCNN(nn.Module):
    """Detects local biosynthetic/defense gene idioms across interspersed spacer genes.

    Uses parallel dilated depthwise-separable branches:
      - (k=3, d=1): adjacent gene pairs/triplets (tight tandem/divergent cores)
      - (k=3, d=2): skips 1 spacer gene
      - (k=5, d=2): 3-9 gene BGC idioms tolerating up to 4 spacer genes
      - (k=3, d=4): wider microsyntenic context
    Zero-initialized output gate guarantees exact epoch-0 equivalence if added to a base model.
    """

    def __init__(self, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        branch_dim = d_model // 4
        if branch_dim * 4 != d_model:
            raise ValueError("d_model must be divisible by 4 for MultiScalePhraseCNN")
        specs = [(3, 1), (3, 2), (5, 2), (3, 4)]
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    d_model, d_model, kernel_size=k, dilation=d,
                    padding=(k - 1) * d // 2, groups=d_model
                ),
                nn.Conv1d(d_model, branch_dim, kernel_size=1),
                nn.GELU(),
            )
            for k, d in specs
        ])
        self.gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, gene_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], gene_mask: [B, L] bool (True = valid)
        m = gene_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm(x) * m
        ht = h.transpose(1, 2)  # [B, D, L]
        ms = torch.cat([br(ht) for br in self.branches], dim=1).transpose(1, 2)  # [B, L, D]
        g = torch.sigmoid(self.gate(h))
        delta = self.out_proj(self.drop(ms * g)) * m
        return x + delta


# ---------------------------------------------------------------------------
# Compact RoPE + SwiGLU Transformer Encoder
# ---------------------------------------------------------------------------

def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, half]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, L, hd]
    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat([-t2, t1], dim=-1)

    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


class RoPETransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: float, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(round((d_model * ffn_mult) / 64.0) * 64)
        self.w_gate_val = nn.Linear(d_model, hidden * 2, bias=False)
        self.w_out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, gene_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos[:L], sin[:L])

        # Build float additive mask only where keys are padding
        attn_mask = None
        if not bool(gene_mask.all()):
            attn_mask = torch.zeros((B, 1, 1, L), device=x.device, dtype=q.dtype)
            attn_mask.masked_fill_(~gene_mask[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(out))

        h2 = self.norm2(x)
        gv1, gv2 = self.w_gate_val(h2).chunk(2, dim=-1)
        x = x + self.drop(self.w_out(F.silu(gv1) * gv2))
        return x * gene_mask.unsqueeze(-1).to(x.dtype)


# ---------------------------------------------------------------------------
# Full SynPhrase Model
# ---------------------------------------------------------------------------

class SynPhraseModel(nn.Module):
    """Unified multi-task gene-sentence + cis-CNN model with clean ablation toggles."""

    def __init__(self, cfg: SynPhraseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Meaning channel
        self.domain_emb = nn.Embedding(cfg.vocab_domain, d, padding_idx=0)
        self.domain_score = nn.Linear(d, 1)  # attention-pool multi-domain bags per gene
        if cfg.use_cluster_id:
            self.cluster_emb = nn.Embedding(cfg.vocab_cluster, d, padding_idx=0)
        if cfg.prot_emb_dim > 0:
            self.prot_proj = nn.Sequential(
                nn.Linear(cfg.prot_emb_dim, d),
                nn.LayerNorm(d),
            )

        # Morpheme channel (CNN #1)
        if cfg.use_cis_cnn:
            self.cis_cnn = CisRegulatoryCNN(
                channels=cfg.cis_channels,
                emb_dim=cfg.cis_emb_dim,
                dropout=cfg.dropout,
                dilations=tuple(cfg.cis_dilations),
            )
            # bias=False ensures completely masked (all-N) promoters contribute exact 0.0
            self.cis_to_word = nn.Linear(cfg.cis_emb_dim, d, bias=False)
            self.cis_cohesion_head = nn.Sequential(
                nn.Linear(cfg.cis_emb_dim, cfg.cis_emb_dim, bias=False),
                nn.GELU(),
                nn.Linear(cfg.cis_emb_dim, cfg.cis_emb_dim, bias=False),
            )

        # Syntactic geometry channel
        if cfg.use_geometry:
            self.geom_proj = nn.Sequential(
                nn.Linear(cfg.geom_dim, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, d),
            )

        self.word_norm = nn.LayerNorm(d)
        self.word_drop = nn.Dropout(cfg.dropout)

        # Sentence-level encoder: interleaved Phrase CNN (#2) + RoPE Transformer
        if cfg.use_phrase_cnn:
            self.phrase_cnns = nn.ModuleList([
                MultiScalePhraseCNN(d, dropout=cfg.dropout)
                for _ in range(max(1, cfg.n_layers // 2))
            ])
        if cfg.use_transformer:
            self.layers = nn.ModuleList([
                RoPETransformerBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout)
                for _ in range(cfg.n_layers)
            ])
        self.final_norm = nn.LayerNorm(d)

        # Task heads
        self.mlm_head = nn.Linear(d, cfg.vocab_cluster if cfg.use_cluster_id else cfg.vocab_domain)
        if cfg.use_prot_emb_mlm and cfg.prot_emb_dim > 0:
            self.prot_mlm_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, cfg.prot_emb_dim),
            )
        self.bgc_bio_head = nn.Linear(d, cfg.n_bio_tags)       # O / B / I exact boundary tags
        self.bgc_cls_head = nn.Linear(d, cfg.n_bgc_classes)    # product class logits per gene
        self.bgc_bin_head = nn.Linear(d, 1)                    # binary BGC score per gene

    def _pool_domains(self, domain_ids: torch.Tensor) -> torch.Tensor:
        # domain_ids: [B, L, M]
        emb = self.domain_emb(domain_ids)  # [B, L, M, D]
        valid = domain_ids != 0
        scores = self.domain_score(emb).squeeze(-1).masked_fill(~valid, -1e4)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        denom = weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = weights / denom
        return (emb * weights.unsqueeze(-1)).sum(dim=2)  # [B, L, D]

    def encode_cis(self, cis_dna: torch.Tensor, gene_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # cis_dna: [B, L, 4, W] -> cis_word [B, L, D], cis_z [B, L, cis_emb_dim]
        B, L, C, W = cis_dna.shape
        flat = cis_dna.reshape(B * L, C, W)
        flat_m = gene_mask.reshape(B * L)
        if bool(flat_m.any()):
            cis_out = self.cis_cnn(flat[flat_m])
            out = torch.zeros((B * L, self.cfg.cis_emb_dim), device=cis_dna.device, dtype=cis_out.dtype)
            out[flat_m] = cis_out
        else:
            out = torch.zeros((B * L, self.cfg.cis_emb_dim), device=cis_dna.device, dtype=cis_dna.dtype)
        cis_emb = out.view(B, L, self.cfg.cis_emb_dim)
        has_any = (cis_dna.abs().sum(dim=(2, 3), keepdim=False) > 0) & gene_mask
        cis_word = self.cis_to_word(cis_emb)
        cis_z = F.normalize(self.cis_cohesion_head(cis_emb).float(), dim=-1) * has_any.unsqueeze(-1).float()
        return cis_word * has_any.unsqueeze(-1).to(cis_word.dtype), cis_z

    def forward(
        self,
        domain_ids: torch.Tensor,
        gene_mask: torch.Tensor,
        cluster_ids: Optional[torch.Tensor] = None,
        protein_emb: Optional[torch.Tensor] = None,
        cis_dna: Optional[torch.Tensor] = None,
        geom: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        B, L = gene_mask.shape
        x = self._pool_domains(domain_ids)

        if self.cfg.use_cluster_id and cluster_ids is not None:
            c_vec = self.cluster_emb(cluster_ids)
            if self.training and self.cfg.modality_dropout > 0:
                keep = (torch.rand((B, L, 1), device=x.device) >= self.cfg.modality_dropout).to(x.dtype)
                c_vec = c_vec * keep
            x = x + c_vec

        if self.cfg.prot_emb_dim > 0 and protein_emb is not None:
            x = x + self.prot_proj(protein_emb)

        cis_z = None
        if self.cfg.use_cis_cnn and cis_dna is not None:
            cis_word, cis_z = self.encode_cis(cis_dna, gene_mask)
            if self.training and self.cfg.modality_dropout > 0:
                keep = (torch.rand((B, L, 1), device=x.device) >= self.cfg.modality_dropout).to(x.dtype)
                cis_word = cis_word * keep
            x = x + cis_word

        if self.cfg.use_geometry and geom is not None:
            x = x + self.geom_proj(geom)

        m = gene_mask.unsqueeze(-1).to(x.dtype)
        x = self.word_drop(self.word_norm(x)) * m

        if self.cfg.use_transformer:
            cos, sin = _build_rope_cache(
                L, self.cfg.d_model // self.cfg.n_heads, device=x.device, dtype=x.dtype
            )
            p_idx = 0
            for i, layer in enumerate(self.layers):
                if self.cfg.use_phrase_cnn and i % 2 == 0 and p_idx < len(self.phrase_cnns):
                    x = self.phrase_cnns[p_idx](x, gene_mask)
                    p_idx += 1
                x = layer(x, gene_mask, cos, sin)
            while self.cfg.use_phrase_cnn and p_idx < len(self.phrase_cnns):
                x = self.phrase_cnns[p_idx](x, gene_mask)
                p_idx += 1
        elif self.cfg.use_phrase_cnn:
            for pcnn in self.phrase_cnns:
                x = pcnn(x, gene_mask)

        h = self.final_norm(x) * m
        out = {
            "hidden": h,
            "mlm_logits": self.mlm_head(h),
            "bgc_bio_logits": self.bgc_bio_head(h),
            "bgc_cls_logits": self.bgc_cls_head(h),
            "bgc_bin_logits": self.bgc_bin_head(h).squeeze(-1),
        }
        if hasattr(self, "prot_mlm_head"):
            out["prot_mlm_pred"] = self.prot_mlm_head(h)
        if cis_z is not None:
            out["cis_z"] = cis_z
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def info_nce_cohesion_loss(
    cis_z: torch.Tensor,
    pos_pairs: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """In-batch symmetric InfoNCE pulling co-regulated/syntenic gene pairs together.

    cis_z: [N_genes, D] L2-normalized vectors.
    pos_pairs: [P, 2] integer indices into cis_z.
    """
    if pos_pairs.shape[0] < 2:
        return cis_z.sum() * 0.0
    z1 = cis_z[pos_pairs[:, 0]]
    z2 = cis_z[pos_pairs[:, 1]]
    logits = (z1 @ z2.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
