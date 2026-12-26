"""Pure-Python genome -> ordered gene-sentence + neighbor-CDS-masked cis-DNA builder.

Zero external bioinformatics dependencies (works cleanly on Windows & Google Colab).
Enforces lessons from Penthorum V6-B / V8 / V9 audits:
  - Deterministic canonical transcript per gene (longest valid CDS, tie-break by ID).
  - Strict strand-oriented 5' upstream window ending at annotated 5' start (CDS/mRNA start).
  - Neighbor-CDS-only masking: masks ONLY neighboring genes' CDS exons (preserving
    neighboring non-coding/intronic DNA) and records exact valid_cis_frac & masked_bp.
  - Emits SHA-256 provenance manifest alongside ordered gene table TSV.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict
import gzip
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple


_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def revcomp(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]


def parse_fasta(path: Path, keep_ids: Optional[set[str]] = None) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    cur_id: Optional[str] = None
    chunks: List[str] = []
    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None and (keep_ids is None or cur_id in keep_ids):
                    seqs[cur_id] = "".join(chunks).upper()
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                if keep_ids is None or (cur_id in keep_ids):
                    chunks.append(line)
    if cur_id is not None and (keep_ids is None or cur_id in keep_ids):
        seqs[cur_id] = "".join(chunks).upper()
    return seqs


def _parse_attrs(attr_str: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in attr_str.strip().split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


@dataclass
class GeneRecord:
    species: str
    seqid: str
    gene_order_idx: int
    gene_id: str
    rep_transcript_id: str
    start_1based: int
    end_1based: int
    strand: str
    cds_len_bp: int
    left_gap_bp: int
    right_gap_bp: int
    cis_valid_frac: float
    cis_neighbor_cds_masked_bp: int
    cis_edge_pad_bp: int
    cis_gc_frac: float
    has_annotated_utr: bool


def parse_gff3_genes(
    gff_path: Path,
    seqid_filter: Optional[set[str]] = None,
) -> tuple[Dict[str, dict], Dict[str, List[Tuple[int, int]]], bool]:
    """Return (representative_gene_dict, cds_intervals_by_seqid, any_utr_feature)."""
    genes: Dict[str, dict] = {}
    tx_to_gene: Dict[str, str] = {}
    tx_meta: Dict[str, dict] = {}
    tx_cds: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    any_utr = False

    with open_text(gff_path) as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            seqid, _, ftype, s_str, e_str, _, strand, _, attr_str = parts
            if seqid_filter is not None and seqid not in seqid_filter:
                continue
            s, e = int(s_str), int(e_str)
            if s > e:
                s, e = e, s
            attrs = _parse_attrs(attr_str)
            fid = attrs.get("ID", "")
            parent_raw = attrs.get("Parent", "")
            parents = [p.strip() for p in parent_raw.split(",") if p.strip()]

            if ftype == "gene" and fid:
                genes[fid] = {"seqid": seqid, "start": s, "end": e, "strand": strand}
            elif ftype in ("mRNA", "transcript") and fid and parents:
                gid = parents[0]
                tx_to_gene[fid] = gid
                tx_meta[fid] = {"seqid": seqid, "start": s, "end": e, "strand": strand, "gene_id": gid}
            elif ftype == "CDS" and parents:
                for p in parents:
                    tx_cds[p].append((s, e))
            elif ftype in ("five_prime_UTR", "three_prime_UTR", "UTR"):
                any_utr = True

    # Build per-gene CDS union intervals for neighbor-CDS-only masking (V6-B lesson)
    gene_cds_union: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    cds_by_seqid_owner: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    for tx_id, intervals in tx_cds.items():
        gid = tx_to_gene.get(tx_id)
        if not gid:
            continue
        meta = tx_meta.get(tx_id)
        if not meta:
            continue
        for s, e in intervals:
            gene_cds_union[gid].append((s, e))
            cds_by_seqid_owner[meta["seqid"]].append((s, e, gid))

    # Deterministic representative transcript: longest CDS, tie-break by transcript ID
    rep_by_gene: Dict[str, dict] = {}
    tx_by_gene: Dict[str, List[str]] = defaultdict(list)
    for tx_id, gid in tx_to_gene.items():
        if tx_id in tx_cds:
            tx_by_gene[gid].append(tx_id)

    for gid, txs in tx_by_gene.items():
        best_tx = min(
            txs,
            key=lambda t: (-sum(e - s + 1 for s, e in tx_cds[t]), t),
        )
        m = tx_meta[best_tx]
        cds_len = sum(e - s + 1 for s, e in tx_cds[best_tx])
        ginfo = genes.get(gid, m)
        rep_by_gene[gid] = {
            "gene_id": gid,
            "rep_tx": best_tx,
            "seqid": ginfo["seqid"],
            "start": int(ginfo["start"]),
            "end": int(ginfo["end"]),
            "tx_start": int(m["start"]),
            "tx_end": int(m["end"]),
            "cds_start": min(s for s, _ in tx_cds[best_tx]),
            "cds_end": max(e for _, e in tx_cds[best_tx]),
            "strand": ginfo["strand"],
            "cds_len_bp": cds_len,
        }

    # Index sorted intervals for fast overlap queries
    for seqid in cds_by_seqid_owner:
        cds_by_seqid_owner[seqid].sort(key=lambda t: (t[0], t[1]))
    return rep_by_gene, cds_by_seqid_owner, any_utr


def extract_upstream_masked(
    genome_seq: str,
    anchor_start_1based: int,
    anchor_end_1based: int,
    strand: str,
    owner_gid: str,
    seqid_cds_intervals: List[Tuple[int, int, str]],
    window_bp: int = 1024,
) -> tuple[str, int, int, float, float]:
    """Extract strand-oriented 5' upstream window with neighbor-CDS-only masking.

    Returns (seq_5to3, neighbor_cds_masked_bp, edge_pad_bp, valid_frac, gc_frac).
    """
    chrom_len = len(genome_seq)
    if strand == "+":
        # Upstream is [anchor_start - window_bp, anchor_start - 1] (1-based inclusive)
        w_end = anchor_start_1based - 1
        w_start = w_end - window_bp + 1
        clip_start = max(1, w_start)
        clip_end = min(chrom_len, w_end)
        pad_left = max(0, 1 - w_start)
        pad_right = max(0, w_end - chrom_len)
    else:
        # Minus strand: upstream is [anchor_end + 1, anchor_end + window_bp]
        w_start = anchor_end_1based + 1
        w_end = w_start + window_bp - 1
        clip_start = max(1, w_start)
        clip_end = min(chrom_len, w_end)
        pad_left = max(0, 1 - w_start)
        pad_right = max(0, w_end - chrom_len)

    if clip_start > clip_end:
        return "N" * window_bp, 0, window_bp, 0.0, 0.0

    raw = list(genome_seq[clip_start - 1 : clip_end])
    masked_bp = 0
    # Neighbor CDS overlap masking (binary search / linear scan bounded by w_start..w_end)
    for cs, ce, cgid in seqid_cds_intervals:
        if ce < clip_start:
            continue
        if cs > clip_end:
            break
        if cgid == owner_gid:
            continue
        os_ = max(cs, clip_start) - clip_start
        oe_ = min(ce, clip_end) - clip_start
        for i in range(os_, oe_ + 1):
            if raw[i] != "N":
                raw[i] = "N"
                masked_bp += 1

    # Assemble genomic-order slice, pad edges with N, then orient 5'->3'
    assembled = ("N" * pad_left) + "".join(raw) + ("N" * pad_right)
    if len(assembled) != window_bp:
        raise RuntimeError(f"Expected window {window_bp}, got {len(assembled)} for {owner_gid}")
    seq_5to3 = assembled if strand == "+" else revcomp(assembled)

    valid_chars = [c for c in seq_5to3 if c in "ACGT"]
    valid_n = len(valid_chars)
    valid_frac = valid_n / float(window_bp)
    gc_frac = (sum(1 for c in valid_chars if c in "GC") / valid_n) if valid_n > 0 else 0.0
    return seq_5to3, masked_bp, pad_left + pad_right, valid_frac, gc_frac


def build_species_sentences(
    species: str,
    fasta_path: Path,
    gff_path: Path,
    out_dir: Path,
    window_bp: int = 1024,
    anchor_mode: str = "cds",
    seqids: Optional[set[str]] = None,
) -> dict:
    """Parse one genome and write ordered gene table + masked cis-DNA FASTA + manifest."""
    if anchor_mode not in ("cds", "mrna"):
        raise ValueError("anchor_mode must be 'cds' or 'mrna'")

    out_dir.mkdir(parents=True, exist_ok=True)
    genome = parse_fasta(fasta_path, keep_ids=seqids)
    rep_genes, cds_intervals, any_utr = parse_gff3_genes(gff_path, seqid_filter=seqids)

    by_seqid: Dict[str, List[dict]] = defaultdict(list)
    for g in rep_genes.values():
        if g["seqid"] in genome:
            by_seqid[g["seqid"]].append(g)

    records: List[GeneRecord] = []
    tsv_path = out_dir / f"{species}.genes.tsv"
    cis_fa_path = out_dir / f"{species}.cis_{window_bp}bp.fasta"

    with open(tsv_path, "w", encoding="utf-8") as f_tsv, open(cis_fa_path, "w", encoding="utf-8") as f_fa:
        cols = list(GeneRecord.__dataclass_fields__.keys())
        f_tsv.write("\t".join(cols) + "\n")
        for seqid in sorted(by_seqid.keys()):
            glist = sorted(by_seqid[seqid], key=lambda g: (g["start"], g["end"], g["gene_id"]))
            chrom_seq = genome[seqid]
            iv_list = cds_intervals.get(seqid, [])
            n = len(glist)
            for idx, g in enumerate(glist):
                left_gap = max(0, g["start"] - glist[idx - 1]["end"] - 1) if idx > 0 else -1
                right_gap = max(0, glist[idx + 1]["start"] - g["end"] - 1) if idx + 1 < n else -1
                a_start = g["cds_start"] if anchor_mode == "cds" else g["tx_start"]
                a_end = g["cds_end"] if anchor_mode == "cds" else g["tx_end"]
                seq_5to3, masked_bp, edge_pad, valid_frac, gc_frac = extract_upstream_masked(
                    chrom_seq, a_start, a_end, g["strand"], g["gene_id"], iv_list, window_bp=window_bp
                )
                rec = GeneRecord(
                    species=species,
                    seqid=seqid,
                    gene_order_idx=idx,
                    gene_id=g["gene_id"],
                    rep_transcript_id=g["rep_tx"],
                    start_1based=g["start"],
                    end_1based=g["end"],
                    strand=g["strand"],
                    cds_len_bp=g["cds_len_bp"],
                    left_gap_bp=left_gap,
                    right_gap_bp=right_gap,
                    cis_valid_frac=round(valid_frac, 6),
                    cis_neighbor_cds_masked_bp=masked_bp,
                    cis_edge_pad_bp=edge_pad,
                    cis_gc_frac=round(gc_frac, 6),
                    has_annotated_utr=any_utr,
                )
                records.append(rec)
                f_tsv.write("\t".join(str(asdict(rec)[c]) for c in cols) + "\n")
                f_fa.write(f">{species}|{seqid}|{idx}|{g['gene_id']}|{g['strand']}\n{seq_5to3}\n")

    manifest = {
        "species": species,
        "anchor_mode": anchor_mode,
        "window_bp": window_bp,
        "n_seqids": len(by_seqid),
        "n_genes": len(records),
        "any_annotated_utr": any_utr,
        "mean_valid_cis_frac": round(sum(r.cis_valid_frac for r in records) / max(1, len(records)), 6),
        "mean_neighbor_cds_masked_bp": round(
            sum(r.cis_neighbor_cds_masked_bp for r in records) / max(1, len(records)), 2
        ),
        "inputs": {
            "fasta": str(fasta_path),
            "fasta_sha256": sha256_file(fasta_path),
            "gff": str(gff_path),
            "gff_sha256": sha256_file(gff_path),
        },
        "outputs": {
            "genes_tsv": str(tsv_path),
            "genes_tsv_sha256": sha256_file(tsv_path),
            "cis_fasta": str(cis_fa_path),
            "cis_fasta_sha256": sha256_file(cis_fa_path),
        },
    }
    mpath = out_dir / f"{species}.manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
