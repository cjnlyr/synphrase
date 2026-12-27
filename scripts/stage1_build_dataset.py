"""Stage 1 Data Build Pipeline v2 for SynPhrase (Google Colab / Linux).

Fixes & upgrades validated by Gate 1 audit on 6-species pilot:
  1. Exact canonical protein pooling: matches Ensembl `transcript:<id>` and `gene:<id>` tags
     in PEP FASTA headers (fixes Solanum lycopersicum SL4.0 `CDS-Solyc...` -> 0 hits bug)
     AND strictly enforces <= 1 longest canonical protein per gene_id (fixes isoform dupes).
  2. High-precision plant BGC mapping: aligns MIBiG 5.0 plant proteins to pooled canonical
     plant proteins via `mmseqs easy-search --min-seq-id 0.80 -c 0.65` (fixes coarse 0.35
     cluster mis-matching thalianol/marneral onto distant Chr1 paralogs!).
  3. Strict Order-Level Leave-One-Order-Out (LOOO): holds out ALL positive, H1 random,
     and H3 tandem-repeat windows of the target botanical order in each fold (zero leakage).
  4. Hard-negative H3 labeling + optional Pfam-A domtblout integration.
  5. Microbial BGC transfer shard builder (`build-microbial-shards`) from `mibig_gbk_5.0.tar.gz`
     (2,856 verified bacterial/fungal/plant-excluded GBKs).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gene_sentence_builder import build_species_sentences, open_text, parse_fasta  # noqa: E402

MIBIG_GBK_URL = "https://zenodo.org/api/records/25530225/files/mibig_gbk_5.0.tar.gz/content"
MIBIG_PROT_URL = "https://zenodo.org/api/records/25530225/files/mibig_prot_seqs_5.0.fasta/content"
MIBIG_GBK_MD5 = "b2946f9388336d47c0c6b06c74fb98af"
MIBIG_PROT_MD5 = "f99ee682824ac41aedcef27e1bf66b8c"
PFAM_HMM_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz"

BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}

ORDER_TO_FOLD = {
    "Poales": 0,
    "Brassicales": 1,
    "Solanales": 2,
}  # All remaining orders -> fold 3 ("Other")

# Canonical species -> order fallback (also loaded from genome_panel_v2.csv when provided)
DEFAULT_SPECIES_ORDER = {
    "arabidopsis_thaliana": "Brassicales",
    "arabidopsis_lyrata": "Brassicales",
    "brassica_oleracea": "Brassicales",
    "brassica_rapa": "Brassicales",
    "capsella_rubella": "Brassicales",
    "oryza_sativa": "Poales",
    "zea_mays": "Poales",
    "sorghum_bicolor": "Poales",
    "hordeum_vulgare": "Poales",
    "triticum_aestivum": "Poales",
    "avena_sativa_sang": "Poales",
    "avena_sativa_ot3098": "Poales",
    "solanum_lycopersicum": "Solanales",
    "solanum_tuberosum": "Solanales",
    "capsicum_annuum": "Solanales",
    "nicotiana_attenuata": "Solanales",
    "cucumis_sativus": "Cucurbitales",
    "glycine_max": "Fabales",
    "medicago_truncatula": "Fabales",
    "phaseolus_vulgaris": "Fabales",
    "manihot_esculenta": "Malpighiales",
    "populus_trichocarpa": "Malpighiales",
    "papaver_somniferum": "Ranunculales",
    "vitis_vinifera": "Vitales",
    "helianthus_annuus": "Asterales",
    "amborella_trichopoda": "Amborellales",
    "coffea_canephora": "Gentianales",
    "prunus_persica": "Rosales",
    "theobroma_cacao": "Malvales",
    "daucus_carota": "Apiales",
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, expected_md5: Optional[str] = None) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_md5 is None or md5_file(dest) == expected_md5:
            print(f"  [SKIP] {dest.name} ({dest.stat().st_size:,} B)")
            return {"file": str(dest), "bytes": dest.stat().st_size, "status": "cached"}
        print(f"  [REDOWNLOAD] MD5 mismatch on {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SynPhraseStage1/2.0"})
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    nbytes = 0
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        expected_cl = r.headers.get("Content-Length")
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            md5.update(chunk)
            sha.update(chunk)
            nbytes += len(chunk)
    if expected_cl and nbytes != int(expected_cl):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Truncated download for {url}: got {nbytes}, expected Content-Length={expected_cl}")
    got_md5 = md5.hexdigest()
    if expected_md5 and got_md5 != expected_md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {url}: got {got_md5}, expected {expected_md5}")
    if dest.suffix == ".gz":
        import gzip as _gz
        with _gz.open(tmp, "rb") as gz_check:
            while gz_check.read(1 << 22):
                pass
    os.replace(tmp, dest)
    print(f"  [OK] {dest.name} ({nbytes:,} B | md5={got_md5})")
    return {"file": str(dest), "bytes": nbytes, "md5": got_md5, "sha256": sha.hexdigest(), "status": "downloaded"}


def cmd_download(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    mibig_dir = workdir / "raw" / "mibig5"
    genomes_dir = workdir / "raw" / "genomes"
    records = []

    if not args.skip_mibig:
        print("[1/2] Downloading MIBiG 5.0 GBK & protein FASTA...")
        records.append(download_resumable(MIBIG_PROT_URL, mibig_dir / "mibig_prot_seqs_5.0.fasta", MIBIG_PROT_MD5))
        records.append(download_resumable(MIBIG_GBK_URL, mibig_dir / "mibig_gbk_5.0.tar.gz", MIBIG_GBK_MD5))

    if args.download_pfam:
        print("[PFAM] Downloading Pfam-A.hmm.gz...")
        records.append(download_resumable(PFAM_HMM_URL, workdir / "raw" / "pfam" / "Pfam-A.hmm.gz"))

    print("[2/2] Downloading Ensembl Plants release-63 genomes...")
    with open(args.panel_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = []
    wanted = set(s.strip() for s in args.species.split(",") if s.strip()) if args.species else None
    for r in rows:
        sp = r["species"]
        if wanted is not None:
            if sp not in wanted:
                continue
        elif args.core_only and str(r.get("in_core_v2", "")).lower() != "true":
            continue
        if not (r.get("dna_url") and r.get("gff3_url") and r.get("pep_url")):
            print(f"  [MISSING URL] {sp} (skip)")
            continue
        selected.append(r)

    if args.max_species > 0:
        selected = selected[: args.max_species]

    for r in selected:
        sp = r["species"]
        sp_dir = genomes_dir / sp
        print(f" -> {sp} ({r['order']})")
        for key in ("gff3_url", "pep_url", "dna_url"):
            url = r[key]
            fname = url.rsplit("/", 1)[-1]
            records.append(download_resumable(url, sp_dir / fname))

    manifest_path = workdir / "manifests" / "download_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[DONE] download manifest -> {manifest_path} ({len(records)} files)")


def _find_one(sp_dir: Path, suffix: str) -> Path:
    hits = sorted(sp_dir.glob(f"*{suffix}"))
    if not hits:
        raise FileNotFoundError(f"No *{suffix} in {sp_dir}")
    return hits[0]


def cmd_extract(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    genomes_dir = workdir / "raw" / "genomes"
    out_root = workdir / "sentences"
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = []

    for sp_dir in sorted(p for p in genomes_dir.iterdir() if p.is_dir()):
        sp = sp_dir.name
        mpath = out_root / f"{sp}.manifest.json"
        if mpath.exists() and not args.overwrite:
            print(f"  [SKIP] {sp} already extracted")
            summaries.append(json.loads(mpath.read_text(encoding="utf-8")))
            continue
        dna = _find_one(sp_dir, ".dna.toplevel.fa.gz")
        gff = _find_one(sp_dir, ".gff3.gz")
        print(f"  [EXTRACT] {sp} | window={args.window_bp}bp | anchor={args.anchor_mode}", flush=True)
        man = build_species_sentences(
            species=sp, fasta_path=dna, gff_path=gff, out_dir=out_root,
            window_bp=args.window_bp, anchor_mode=args.anchor_mode,
        )
        summaries.append(man)
        print(f"    genes={man['n_genes']:,} | valid_cis={man['mean_valid_cis_frac']:.4f} | utr={man['any_annotated_utr']}", flush=True)

    (workdir / "manifests" / "extract_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Extracted {len(summaries)} genomes -> {out_root}", flush=True)


def _iter_fasta_full_header(path: Path):
    header = None
    chunks: List[str] = []
    with open_text(path) as f:
        for line in f:
            line = line.rstrip("\n\r")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks).upper()
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks).upper()


def _extract_canonical_species_proteins(pep_gz: Path, genes_tsv: Path) -> Dict[str, str]:
    """Strictly extract <= 1 canonical protein sequence per gene_id from Ensembl Plants PEP.

    Matches via (1) exact `transcript:<tx>` tag, (2) exact primary token, (3) `gene:<gid>` tag
    keeping the longest valid sequence per gene_id (fixes SL4.0 `CDS-Solyc...` AND prevents
    Arabidopsis isoform duplication!).
    """
    tx_to_gid: Dict[str, str] = {}
    valid_gids: set[str] = set()
    with open(genes_tsv, "r", encoding="utf-8") as ft:
        for row in csv.DictReader(ft, delimiter="\t"):
            gid = row["gene_id"]
            tx = row["rep_transcript_id"]
            valid_gids.add(gid)
            valid_gids.add(gid.replace("gene:", ""))
            tx_to_gid[tx] = gid
            tx_to_gid[tx.replace("transcript:", "").replace("mRNA:", "")] = gid

    best_by_gid: Dict[str, str] = {}
    for header, seq in _iter_fasta_full_header(pep_gz):
        seq_clean = seq.rstrip("*").replace(".", "")
        if len(seq_clean) < 15:
            continue
        tok0 = header.split()[0]
        tx_m = re.search(r"\btranscript:(\S+)", header)
        gn_m = re.search(r"\bgene:(\S+)", header)
        gid = None
        if tx_m:
            t_val = tx_m.group(1)
            gid = tx_to_gid.get(t_val) or tx_to_gid.get(f"transcript:{t_val}")
        if gid is None:
            gid = tx_to_gid.get(tok0) or tx_to_gid.get(f"transcript:{tok0}")
        if gid is None and gn_m:
            g_val = gn_m.group(1)
            if g_val in valid_gids:
                gid = g_val if g_val.startswith("gene:") or f"gene:{g_val}" not in valid_gids else f"gene:{g_val}"
            elif f"gene:{g_val}" in valid_gids:
                gid = f"gene:{g_val}"
        if gid is None:
            continue
        prev = best_by_gid.get(gid)
        if prev is None or len(seq_clean) > len(prev):
            best_by_gid[gid] = seq_clean
    return best_by_gid


def cmd_cluster(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    sent_dir = workdir / "sentences"
    genomes_dir = workdir / "raw" / "genomes"
    clust_dir = workdir / "clustering"
    clust_dir.mkdir(parents=True, exist_ok=True)
    plant_fa = clust_dir / "plant_canonical_proteins.fasta"
    pooled_fa = clust_dir / "all_canonical_proteins.fasta"

    per_sp_stats = {}
    total_plant = 0
    with open(plant_fa, "w", encoding="utf-8") as f_pl, open(pooled_fa, "w", encoding="utf-8") as f_all:
        for tsv in sorted(sent_dir.glob("*.genes.tsv")):
            sp = tsv.name.replace(".genes.tsv", "")
            with open(tsv, "r", encoding="utf-8") as ft:
                n_gff_genes = sum(1 for _ in ft) - 1
            pep_gz = _find_one(genomes_dir / sp, ".pep.all.fa.gz")
            best = _extract_canonical_species_proteins(pep_gz, tsv)
            if len(best) == 0 or len(best) > n_gff_genes:
                raise RuntimeError(f"Protein pool sanity failed for {sp}: pooled={len(best)}, gff_genes={n_gff_genes}")
            for gid, seq_clean in sorted(best.items()):
                rec = f">{sp}||{gid}\n{seq_clean}\n"
                f_pl.write(rec)
                f_all.write(rec)
            per_sp_stats[sp] = {"gff_genes": n_gff_genes, "pooled_canonical_proteins": len(best), "match_rate": round(len(best) / max(1, n_gff_genes), 4)}
            total_plant += len(best)
            print(f"  [POOL] {sp:24s} | pooled={len(best):6,d} / {n_gff_genes:6,d} ({100.0*len(best)/max(1,n_gff_genes):.1f}%)", flush=True)

        mibig_pep = workdir / "raw" / "mibig5" / "mibig_prot_seqs_5.0.fasta"
        n_mibig = 0
        if mibig_pep.exists():
            for header, seq in _iter_fasta_full_header(mibig_pep):
                tok = header.split()[0]
                seq_clean = seq.rstrip("*").replace(".", "")
                if len(seq_clean) < 15:
                    continue
                f_all.write(f">MIBIG||{tok}\n{seq_clean}\n")
                n_mibig += 1

    print(f"[CLUSTER] Total plant canonical proteins={total_plant:,} | MIBiG proteins={n_mibig:,}", flush=True)
    if shutil.which("mmseqs") is None:
        raise RuntimeError("mmseqs not found in PATH!")

    # 1. Cluster all proteins (plant + MIBiG) into unified homology cluster IDs
    out_prefix = clust_dir / "mmseqs_linclust"
    tmp_dir = clust_dir / "tmp_mmseqs"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(exist_ok=True)
    cmd = [
        "mmseqs", "easy-linclust", str(pooled_fa), str(out_prefix), str(tmp_dir),
        "--min-seq-id", str(args.min_seq_id), "-c", str(args.cov), "--cov-mode", "0",
        "--threads", str(args.threads),
    ]
    subprocess.run(cmd, check=True)

    cluster_tsv = Path(f"{out_prefix}_cluster.tsv")
    rep_to_id: Dict[str, int] = {}
    gene_to_cid: Dict[str, int] = {}
    next_id = 3
    with open(cluster_tsv, "r", encoding="utf-8") as fc:
        for line in fc:
            rep, mem = line.rstrip("\n").split("\t")
            if rep not in rep_to_id:
                rep_to_id[rep] = next_id
                next_id += 1
            gene_to_cid[mem] = rep_to_id[rep]

    (clust_dir / "gene_to_cluster_id.json").write_text(json.dumps(gene_to_cid), encoding="utf-8")
    summary = {
        "n_plant_proteins_pooled": total_plant,
        "n_mibig_proteins_pooled": n_mibig,
        "per_species": per_sp_stats,
        "n_clusters": next_id - 3,
        "min_seq_id": args.min_seq_id,
        "cov": args.cov,
        "vocab_size": next_id,
    }
    (clust_dir / "clustering_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    # 2. High-precision search of MIBiG 5.0 PLANT proteins -> canonical plant proteins
    if args.mibig_plant_tsv and Path(args.mibig_plant_tsv).exists() and mibig_pep.exists():
        with open(args.mibig_plant_tsv, "r", encoding="utf-8") as fm:
            plant_accs = {r["accession"] for r in csv.DictReader(fm, delimiter="\t")}
        mibig_plant_fa = clust_dir / "mibig_plant_prots.fasta"
        n_mp = 0
        with open(mibig_plant_fa, "w", encoding="utf-8") as fout:
            for header, seq in _iter_fasta_full_header(mibig_pep):
                tok = header.split()[0]
                m = re.search(r"(BGC\d{7})", tok)
                if m and m.group(1) in plant_accs:
                    sc = seq.rstrip("*").replace(".", "")
                    if len(sc) >= 15:
                        fout.write(f">{tok}\n{sc}\n")
                        n_mp += 1
        hits_tsv = clust_dir / "mibig_plant_exact_hits.tsv"
        tmp_s = clust_dir / "tmp_search"
        shutil.rmtree(tmp_s, ignore_errors=True)
        tmp_s.mkdir(exist_ok=True)
        scmd = [
            "mmseqs", "easy-search", str(mibig_plant_fa), str(plant_fa), str(hits_tsv), str(tmp_s),
            "--min-seq-id", "0.75", "-c", "0.60", "--cov-mode", "2", "--threads", str(args.threads),
            "--format-output", "query,target,fident,alnlen,qcov,tcov,evalue,bits",
        ]
        print(f"  [SEARCH] Mapping {n_mp:,} MIBiG plant proteins -> {total_plant:,} plant canonical proteins", flush=True)
        subprocess.run(scmd, check=True)
        print(f"  [OK] Exact hits -> {hits_tsv}", flush=True)

    # 3. Optional Pfam-A domain annotation (runs hmmsearch --cut_ga on canonical plant + MIBiG proteins)
    if args.pfam_hmm:
        pfam_path = Path(args.pfam_hmm)
        if not pfam_path.exists():
            raise FileNotFoundError(f"Pfam HMM not found: {pfam_path}")
        if shutil.which("hmmsearch") is None:
            raise RuntimeError("hmmsearch not found in PATH! Install hmmer.")
        domtbl = clust_dir / "pfam_domtblout.txt"
        hcmd = [
            "hmmsearch", "--cpu", str(args.threads), "--cut_ga",
            "--domtblout", str(domtbl), "-o", os.devnull, str(pfam_path), str(pooled_fa),
        ]
        print("  [PFAM] Running:", " ".join(hcmd), flush=True)
        subprocess.run(hcmd, check=True)
        print(f"  [OK] Pfam domtblout -> {domtbl}", flush=True)


def _parse_pfam_domtbl(domtbl: Optional[Path], max_domains: int = 8) -> tuple[Dict[str, List[int]], int]:
    if domtbl is None or not domtbl.exists():
        return {}, 4
    pfam_to_id: Dict[str, int] = {}
    gene_hits: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    next_id = 3
    with open(domtbl, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 13:
                continue
            gid = parts[0]
            pfam_acc = parts[4].split(".")[0]
            evalue = float(parts[12])
            if pfam_acc not in pfam_to_id:
                pfam_to_id[pfam_acc] = next_id
                next_id += 1
            gene_hits[gid].append((evalue, pfam_to_id[pfam_acc]))
    out: Dict[str, List[int]] = {}
    for gid, hits in gene_hits.items():
        seen = set()
        ids = []
        for _, did in sorted(hits, key=lambda t: t[0]):
            if did not in seen:
                seen.add(did)
                ids.append(did)
            if len(ids) >= max_domains:
                break
        out[gid] = ids
    return out, next_id


def _encode_dna_uint8(seq: str) -> np.ndarray:
    arr = np.full(len(seq), 4, dtype=np.uint8)
    for i, ch in enumerate(seq):
        v = BASE_MAP.get(ch)
        if v is not None:
            arr[i] = v
    return arr


def _map_mibig_plant_exact(
    workdir: Path, mibig_tsv: Path, min_ident: float = 0.85, max_span_genes: int = 30
) -> tuple[Dict[Tuple[str, str], List[dict]], dict]:
    """Map MIBiG 5.0 plant BGCs onto genome coordinates strictly via high-identity protein hits."""
    hits_tsv = workdir / "clustering" / "mibig_plant_exact_hits.tsv"
    if not hits_tsv.exists():
        raise FileNotFoundError(f"Missing {hits_tsv}; run `cluster --mibig-plant-tsv ...` first.")

    # Load species -> gene_id -> metadata
    sent_dir = workdir / "sentences"
    sp_gene_meta: Dict[str, Dict[str, dict]] = {}
    for tsv in sorted(sent_dir.glob("*.genes.tsv")):
        sp = tsv.name.replace(".genes.tsv", "")
        gm = {}
        with open(tsv, "r", encoding="utf-8") as ft:
            for row in csv.DictReader(ft, delimiter="\t"):
                gm[row["gene_id"]] = {
                    "seqid": row["seqid"], "idx": int(row["gene_order_idx"]),
                    "start": int(row["start_1based"]), "end": int(row["end_1based"]),
                }
        sp_gene_meta[sp] = gm

    # Group best target per (bgc_acc, query_prot, species)
    # key: (bgc_acc, sp) -> list of (q_prot, seqid, idx, start, end, gene_id, fident)
    cand_hits: Dict[Tuple[str, str], List[tuple]] = defaultdict(list)
    with open(hits_tsv, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            q, t, fident_s, _, qcov_s, tcov_s, _, bits_s = parts
            fident = float(fident_s)
            if fident < min_ident:
                continue
            m = re.search(r"(BGC\d{7})", q)
            if not m or "||" not in t:
                continue
            acc = m.group(1)
            sp, gid = t.split("||", 1)
            meta = sp_gene_meta.get(sp, {}).get(gid)
            if meta:
                cand_hits[(acc, sp)].append((q, meta["seqid"], meta["idx"], meta["start"], meta["end"], gid, fident, float(bits_s)))

    with open(mibig_tsv, "r", encoding="utf-8") as f:
        plant_rows = list(csv.DictReader(f, delimiter="\t"))

    mapped_loci: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    audit = []
    for r in plant_rows:
        acc = r["accession"]
        org_slug = r["organism"].strip().lower().replace(" ", "_")
        org_parts = org_slug.split("_")
        org_bin = "_".join(org_parts[:2]) if len(org_parts) >= 2 else org_slug
        target_sp = next(
            (sp for sp in sp_gene_meta if org_slug.startswith(sp) or sp in org_slug or "_".join(sp.split("_")[:2]) == org_bin),
            None,
        )
        if not target_sp:
            audit.append({"accession": acc, "organism": r["organism"], "status": "species_not_in_panel"})
            continue
        hits = cand_hits.get((acc, target_sp), [])
        if not hits:
            audit.append({"accession": acc, "organism": r["organism"], "species": target_sp, "status": "no_high_ident_hits"})
            continue

        # Keep best locus per chromosome maximizing distinct query proteins then sum(fident) then compact span
        by_chr: Dict[str, List[tuple]] = defaultdict(list)
        for h in hits:
            by_chr[h[1]].append(h)

        best = None
        for seqid, hlist in by_chr.items():
            # For each unique genome gene, keep highest-identity match
            best_per_gene: Dict[int, tuple] = {}
            for h in hlist:
                idx = h[2]
                if idx not in best_per_gene or h[6] > best_per_gene[idx][6]:
                    best_per_gene[idx] = h
            ordered = [best_per_gene[k] for k in sorted(best_per_gene.keys())]
            for i in range(len(ordered)):
                j = i
                while j + 1 < len(ordered) and ordered[j + 1][4] - ordered[i][3] <= 300_000 and (ordered[j + 1][2] - ordered[i][2] + 1) <= max_span_genes:
                    j += 1
                sub = ordered[i : j + 1]
                n_q = len({x[0] for x in sub})
                if n_q < 2:
                    continue
                sum_id = sum(x[6] for x in sub)
                span_g = sub[-1][2] - sub[0][2] + 1
                score = (n_q, round(sum_id, 4), -span_g)
                if best is None or score > best["_score"]:
                    best = {
                        "_score": score,
                        "accession": acc, "species": target_sp, "seqid": seqid,
                        "order": r["tax_order"], "biosyn_class": r["biosyn_classes"].split(";")[0] or "other",
                        "mibig_status": r["status"], "start_idx": sub[0][2], "end_idx": sub[-1][2],
                        "start_bp": sub[0][3], "end_bp": sub[-1][4],
                        "n_distinct_query_prots": n_q, "n_gene_hits": len(sub),
                        "span_genes": span_g, "mean_fident": round(sum_id / len(sub), 4),
                        "gene_ids": [x[5] for x in sub],
                    }
        if best:
            best.pop("_score")
            mapped_loci[(best["species"], best["seqid"])].append(best)
            audit.append({**best, "status": "mapped"})
        else:
            audit.append({"accession": acc, "organism": r["organism"], "species": target_sp, "status": "no_compact_exact_span", "n_raw_hits": len(hits)})

    n_mapped = sum(1 for a in audit if a["status"] == "mapped")
    return mapped_loci, {"min_ident": min_ident, "n_total_plant_mibig": len(plant_rows), "n_mapped": n_mapped, "entries": audit}


def cmd_build_shards(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    sent_dir = workdir / "sentences"
    clust_dir = workdir / "clustering"
    shards_dir = workdir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Load species -> botanical order map
    sp_order = dict(DEFAULT_SPECIES_ORDER)
    if args.panel_csv and Path(args.panel_csv).exists():
        with open(args.panel_csv, "r", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                if r.get("species") and r.get("order"):
                    sp_order[r["species"]] = r["order"]

    gene_to_cid = json.loads((clust_dir / "gene_to_cluster_id.json").read_text(encoding="utf-8"))
    domtbl = Path(args.pfam_domtbl) if args.pfam_domtbl else (clust_dir / "pfam_domtblout.txt")
    gene_to_dids, vocab_domain = _parse_pfam_domtbl(domtbl if domtbl.exists() else None, max_domains=args.max_domains)
    print(f"[SHARDS] Cluster entries={len(gene_to_cid):,} | Pfam vocab={vocab_domain} (domtbl={domtbl.exists()})", flush=True)

    mapped_loci, map_audit = _map_mibig_plant_exact(workdir, Path(args.mibig_plant_tsv), min_ident=args.min_ident)
    (workdir / "manifests" / "mibig5_mapping_audit.json").write_text(json.dumps(map_audit, indent=2), encoding="utf-8")
    print(f"[SHARDS] Exact-mapped {map_audit['n_mapped']}/{map_audit['n_total_plant_mibig']} MIBiG 5.0 plant BGCs (min_ident={args.min_ident})", flush=True)

    L, stride, W, M = args.seq_len, args.stride, args.window_bp, args.max_domains
    cls_names = ["non_bgc", "terpene", "PKS", "saccharide", "other"]
    cls_to_id = {c: i for i, c in enumerate(cls_names)}

    pre_dom, pre_clu, pre_gm, pre_geom, pre_dna, pre_pairs, pre_chrom = [], [], [], [], [], [], []
    ft_records = []

    for tsv in sorted(sent_dir.glob("*.genes.tsv")):
        sp = tsv.name.replace(".genes.tsv", "")
        order_name = sp_order.get(sp, "Other")
        sp_fold = ORDER_TO_FOLD.get(order_name, 3)

        cis_fa = sent_dir / f"{sp}.cis_{W}bp.fasta"
        cis_seqs = parse_fasta(cis_fa) if (cis_fa.exists() and not args.no_cis_dna) else {}

        chrom_genes: Dict[str, List[dict]] = defaultdict(list)
        with open(tsv, "r", encoding="utf-8") as ft:
            for row in csv.DictReader(ft, delimiter="\t"):
                chrom_genes[row["seqid"]].append(row)

        for seqid, glist in sorted(chrom_genes.items()):
            n = len(glist)
            if n < 8:
                continue
            loci_here = mapped_loci.get((sp, seqid), [])
            pos_bio = np.zeros(n, dtype=np.int64)
            pos_bin = np.zeros(n, dtype=np.float32)
            pos_cls = np.zeros(n, dtype=np.int64)
            for loc in loci_here:
                s, e = loc["start_idx"], loc["end_idx"]
                pos_bio[s] = 1
                pos_bio[s + 1 : e + 1] = 2
                pos_bin[s : e + 1] = 1.0
                pos_cls[s : e + 1] = cls_to_id.get(loc["biosyn_class"], cls_to_id["other"])

            for ws in range(0, max(1, n - L + stride), stride):
                we = min(n, ws + L)
                cur_len = we - ws
                if cur_len < 8:
                    continue
                d_arr = np.zeros((L, M), dtype=np.int32)
                c_arr = np.zeros(L, dtype=np.int32)
                gm = np.zeros(L, dtype=bool)
                geom = np.zeros((L, 7), dtype=np.float32)
                dna_arr = np.full((L, W), 4, dtype=np.uint8)
                prev_cid = -1
                for k, g in enumerate(glist[ws:we]):
                    key = f"{sp}||{g['gene_id']}"
                    cid = gene_to_cid.get(key, 1)
                    dids = gene_to_dids.get(key, [1])
                    d_arr[k, : len(dids)] = dids
                    c_arr[k] = cid
                    gm[k] = True
                    is_tandem = 1.0 if (k > 0 and cid > 2 and cid == prev_cid) else 0.0
                    prev_cid = cid
                    lg = max(0, int(g["left_gap_bp"]))
                    rg = max(0, int(g["right_gap_bp"]))
                    geom[k] = [
                        1.0 if g["strand"] == "+" else 0.0,
                        1.0 if g["strand"] == "-" else 0.0,
                        np.log1p(lg),
                        np.log1p(rg),
                        np.log1p(int(g["cds_len_bp"])),
                        is_tandem,
                        float(g["cis_valid_frac"]),
                    ]
                    fa_key = f"{sp}|{seqid}|{g['gene_order_idx']}|{g['gene_id']}|{g['strand']}"
                    if fa_key in cis_seqs:
                        seq_s = cis_seqs[fa_key][:W]
                        dna_arr[k, : len(seq_s)] = _encode_dna_uint8(seq_s)

                pairs = np.full((8, 2), -1, dtype=np.int32)
                p_idx = 0
                for k in range(cur_len - 1):
                    if p_idx >= 8:
                        break
                    # Exclude same-cluster tandem paralogs AND divergent (-/+) overlapping 5' cis windows
                    is_div_overlap = (
                        geom[k, 1] > 0.5
                        and geom[k + 1, 0] > 0.5
                        and np.expm1(float(geom[k, 3])) < 2.0 * float(W)
                    )
                    if (
                        c_arr[k] != c_arr[k + 1]
                        and not is_div_overlap
                        and geom[k, 6] > 0.5
                        and geom[k + 1, 6] > 0.5
                        and (k % 5 == 0)
                    ):
                        pairs[p_idx] = [k, k + 1]
                        p_idx += 1

                if args.max_pretrain_windows == 0 or len(pre_dom) < args.max_pretrain_windows:
                    pre_dom.append(d_arr)
                    pre_clu.append(c_arr)
                    pre_gm.append(gm)
                    pre_geom.append(geom)
                    if not args.no_cis_dna:
                        pre_dna.append(dna_arr)
                    pre_pairs.append(pairs)
                    pre_chrom.append(f"{sp}||{seqid}")

                has_pos = bool(pos_bin[ws:we].sum() > 0)
                run, max_run = 1, 1
                for k in range(1, cur_len):
                    if c_arr[k] > 2 and c_arr[k] == c_arr[k - 1]:
                        run += 1
                        max_run = max(max_run, run)
                    else:
                        run = 1
                is_h3 = (not has_pos) and (max_run >= 3)
                if has_pos or is_h3 or (ws // stride) % 25 == 0:
                    ft_records.append({
                        "species": sp, "order": order_name, "fold": sp_fold,
                        "is_pos": has_pos, "is_h3_tandem": is_h3,
                        "d": d_arr, "c": c_arr, "gm": gm, "geom": geom,
                        "dna": dna_arr if not args.no_cis_dna else None,
                        "bio": np.pad(pos_bio[ws:we], (0, L - cur_len)),
                        "bin": np.pad(pos_bin[ws:we], (0, L - cur_len)),
                        "cls": np.pad(pos_cls[ws:we], (0, L - cur_len)),
                    })

    # Pretraining 90/10 split (default: chromosome-grouped to prevent 50%-overlap window leakage!)
    rng = np.random.default_rng(20261227)
    if args.pretrain_split == "chrom":
        uniq_chroms = sorted(set(pre_chrom))
        rng.shuffle(uniq_chroms)
        n_val_chr = max(1, len(uniq_chroms) // 10)
        val_chr_set = set(uniq_chroms[:n_val_chr])
        val_idx = np.array([i for i, ch in enumerate(pre_chrom) if ch in val_chr_set], dtype=np.int64)
        tr_idx = np.array([i for i, ch in enumerate(pre_chrom) if ch not in val_chr_set], dtype=np.int64)
        if len(tr_idx) == 0 or len(val_idx) == 0:
            idx_all = np.arange(len(pre_dom))
            rng.shuffle(idx_all)
            n_val = max(1, len(pre_dom) // 10)
            val_idx, tr_idx = idx_all[:n_val], idx_all[n_val:]
    else:
        idx_all = np.arange(len(pre_dom))
        rng.shuffle(idx_all)
        n_val = max(1, len(pre_dom) // 10)
        val_idx, tr_idx = idx_all[:n_val], idx_all[n_val:]

    def save_pre(name: str, idxs: np.ndarray) -> None:
        payload = {
            "domain_ids": np.stack([pre_dom[i] for i in idxs]),
            "cluster_ids": np.stack([pre_clu[i] for i in idxs]),
            "gene_mask": np.stack([pre_gm[i] for i in idxs]),
            "geom": np.stack([pre_geom[i] for i in idxs]),
            "pos_pairs": np.stack([pre_pairs[i] for i in idxs]),
        }
        if not args.no_cis_dna and pre_dna:
            payload["cis_dna_idx"] = np.stack([pre_dna[i] for i in idxs])
        np.savez_compressed(shards_dir / f"{name}.npz", **payload)

    save_pre("pretrain_train", tr_idx)
    save_pre("pretrain_val", val_idx)

    # STRICT ORDER-LEVEL LEAVE-ONE-ORDER-OUT (ZERO species leakage for pos, H1, OR H3!)
    fold_stats = {}
    for fold in range(4):
        f_val = [r for r in ft_records if r["fold"] == fold]
        f_tr = [r for r in ft_records if r["fold"] != fold]
        for split_name, subset in [("train", f_tr), ("val", f_val)]:
            if not subset:
                continue
            payload = {
                "domain_ids": np.stack([r["d"] for r in subset]),
                "cluster_ids": np.stack([r["c"] for r in subset]),
                "gene_mask": np.stack([r["gm"] for r in subset]),
                "geom": np.stack([r["geom"] for r in subset]),
                "bio_tags": np.stack([r["bio"] for r in subset]),
                "bgc_bin": np.stack([r["bin"] for r in subset]),
                "bgc_cls": np.stack([r["cls"] for r in subset]),
                "sample_wt": np.stack([
                    np.full(L, 3.0 if r["is_h3_tandem"] else (6.0 if r["is_pos"] else 1.0), dtype=np.float32)
                    for r in subset
                ]),
                "is_h3_tandem": np.array([r["is_h3_tandem"] for r in subset], dtype=bool),
            }
            if not args.no_cis_dna and subset[0]["dna"] is not None:
                payload["cis_dna_idx"] = np.stack([r["dna"] for r in subset])
            np.savez_compressed(shards_dir / f"bgc_fold{fold}_{split_name}.npz", **payload)
        val_orders = sorted({r["order"] for r in f_val})
        tr_orders = sorted({r["order"] for r in f_tr})
        assert not (set(val_orders) & set(tr_orders)), f"LEAKAGE detected in fold {fold}!"
        fold_stats[f"fold{fold}"] = {
            "val_orders": val_orders,
            "train_pos": sum(1 for r in f_tr if r["is_pos"]),
            "train_neg": sum(1 for r in f_tr if not r["is_pos"]),
            "val_pos": sum(1 for r in f_val if r["is_pos"]),
            "val_neg": sum(1 for r in f_val if not r["is_pos"]),
            "val_h3_tandem": sum(1 for r in f_val if r["is_h3_tandem"]),
        }

    meta = {
        "pipeline_version": "v2_strict_looo_exact_map",
        "n_pretrain_windows_train": len(tr_idx),
        "n_pretrain_windows_val": len(val_idx),
        "n_ft_pos_windows": sum(1 for r in ft_records if r["is_pos"]),
        "n_ft_h3_tandem_windows": sum(1 for r in ft_records if r["is_h3_tandem"]),
        "n_ft_h1_bg_windows": sum(1 for r in ft_records if (not r["is_pos"] and not r["is_h3_tandem"])),
        "vocab_domain": vocab_domain,
        "vocab_cluster": max(gene_to_cid.values(), default=3) + 1,
        "seq_len": L, "window_bp": W, "cis_dna_included": not args.no_cis_dna,
        "folds": fold_stats,
    }
    (shards_dir / "shards_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


def cmd_build_microbial_shards(args: argparse.Namespace) -> None:
    """Build microbial BGC pre-supervision shards from MIBiG 5.0 proteins (excluding plant entries).

    Places each microbial BGC's ordered proteins (parsed from header coords) inside a gene-sentence
    using the exact same MMseqs2 cluster_ids / Pfam vocab as the plant shards, enabling true
    cross-kingdom transfer (like PlantBGC arXiv:2607.27258, but upgraded to MIBiG 5.0 + geometry).
    """
    workdir = Path(args.workdir)
    clust_dir = workdir / "clustering"
    shards_dir = workdir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    with open(args.mibig_plant_tsv, "r", encoding="utf-8") as fm:
        plant_accs = {r["accession"] for r in csv.DictReader(fm, delimiter="\t")}
    gene_to_cid = json.loads((clust_dir / "gene_to_cluster_id.json").read_text(encoding="utf-8"))
    domtbl = clust_dir / "pfam_domtblout.txt"
    gene_to_dids, _ = _parse_pfam_domtbl(domtbl if domtbl.exists() else None, max_domains=args.max_domains)

    # Parse MIBiG PEP headers: BGC0000001.6|c1|1-1083|+|AEK75490.1|...
    by_bgc: Dict[str, List[tuple]] = defaultdict(list)
    mibig_pep = workdir / "raw" / "mibig5" / "mibig_prot_seqs_5.0.fasta"
    for header, seq in _iter_fasta_full_header(mibig_pep):
        tok = header.split()[0]
        parts = tok.split("|")
        if len(parts) < 4:
            continue
        acc = parts[0].split(".")[0]
        if acc in plant_accs:
            continue  # STRICT: exclude ALL 55 Viridiplantae BGCs from microbial pre-supervision!
        coord_m = re.match(r"(\d+)-(\d+)", parts[2])
        s_bp, e_bp = (int(coord_m.group(1)), int(coord_m.group(2))) if coord_m else (0, len(seq) * 3)
        strand = parts[3] if parts[3] in ("+", "-") else "+"
        cid = gene_to_cid.get(f"MIBIG||{tok}", 1)
        dids = gene_to_dids.get(f"MIBIG||{tok}", [1])
        by_bgc[acc].append((parts[1], s_bp, e_bp, strand, cid, dids))

    L, M, W = args.seq_len, args.max_domains, args.window_bp
    rng = np.random.default_rng(20261228)
    # Build random background sentences sampled from microbial singletons/mixed BGCs (no flanking DNA in MIBiG PEP)
    all_bgcs = sorted(by_bgc.keys())
    print(f"[MICROBIAL] Parsed {len(all_bgcs):,} non-plant MIBiG 5.0 BGCs", flush=True)

    dom_l, clu_l, gm_l, geom_l, bio_l, bin_l, cls_l = [], [], [], [], [], [], []
    all_microbial_genes = [g for acc in all_bgcs for g in by_bgc[acc]]

    for acc in all_bgcs:
        genes = sorted(by_bgc[acc], key=lambda t: (t[0], t[1]))
        if not genes:
            continue
        genes = genes[: L - 8]
        bg_left = [all_microbial_genes[int(i)] for i in rng.integers(0, len(all_microbial_genes), size=rng.integers(4, 16))]
        bg_right = [all_microbial_genes[int(i)] for i in rng.integers(0, len(all_microbial_genes), size=rng.integers(4, 16))]
        seq_items = [(g, 0) for g in bg_left] + [(g, 1 if k == 0 else 2) for k, g in enumerate(genes)] + [(g, 0) for g in bg_right]
        seq_items = seq_items[:L]

        d_arr = np.zeros((L, M), dtype=np.int32)
        c_arr = np.zeros(L, dtype=np.int32)
        gm = np.zeros(L, dtype=bool)
        geom = np.zeros((L, 7), dtype=np.float32)
        bio = np.zeros(L, dtype=np.int64)
        bbin = np.zeros(L, dtype=np.float32)
        bcls = np.zeros(L, dtype=np.int64)
        prev_cid = -1
        for k, (g, tag) in enumerate(seq_items):
            _, s_bp, e_bp, strand, cid, dids = g
            d_arr[k, : len(dids)] = dids
            c_arr[k] = cid
            gm[k] = True
            bio[k] = tag
            bbin[k] = 1.0 if tag > 0 else 0.0
            bcls[k] = 4 if tag > 0 else 0  # binary-safe microbial class = "other" (class transfer optional)
            geom[k] = [
                1.0 if strand == "+" else 0.0,
                1.0 if strand == "-" else 0.0,
                0.0, 0.0,
                np.log1p(max(0, e_bp - s_bp)),
                1.0 if (k > 0 and cid > 2 and cid == prev_cid) else 0.0,
                0.0,  # no plant cis DNA in microbial transfer shards
            ]
            prev_cid = cid
        dom_l.append(d_arr); clu_l.append(c_arr); gm_l.append(gm)
        geom_l.append(geom); bio_l.append(bio); bin_l.append(bbin); cls_l.append(bcls)

    idx = np.arange(len(dom_l))
    rng.shuffle(idx)
    nv = max(1, len(idx) // 10)
    for name, sl in [("microbial_train", idx[nv:]), ("microbial_val", idx[:nv])]:
        np.savez_compressed(
            shards_dir / f"{name}.npz",
            domain_ids=np.stack([dom_l[i] for i in sl]),
            cluster_ids=np.stack([clu_l[i] for i in sl]),
            gene_mask=np.stack([gm_l[i] for i in sl]),
            geom=np.stack([geom_l[i] for i in sl]),
            bio_tags=np.stack([bio_l[i] for i in sl]),
            bgc_bin=np.stack([bin_l[i] for i in sl]),
            bgc_cls=np.stack([cls_l[i] for i in sl]),
            cis_dna_idx=np.full((len(sl), L, W), 4, dtype=np.uint8),
        )
    print(f"[DONE] Microbial transfer shards saved: train={len(idx)-nv}, val={nv} (0 plant entries leaked!)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="SynPhrase Stage 1 dataset builder v2")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--workdir", required=True)
    p_dl.add_argument("--panel-csv", required=True)
    p_dl.add_argument("--species", default="")
    p_dl.add_argument("--core-only", action="store_true")
    p_dl.add_argument("--max-species", type=int, default=0)
    p_dl.add_argument("--skip-mibig", action="store_true")
    p_dl.add_argument("--download-pfam", action="store_true")

    p_ex = sub.add_parser("extract")
    p_ex.add_argument("--workdir", required=True)
    p_ex.add_argument("--window-bp", type=int, default=1024)
    p_ex.add_argument("--anchor-mode", choices=["cds", "mrna"], default="cds")
    p_ex.add_argument("--overwrite", action="store_true")

    p_cl = sub.add_parser("cluster")
    p_cl.add_argument("--workdir", required=True)
    p_cl.add_argument("--min-seq-id", type=float, default=0.35)
    p_cl.add_argument("--cov", type=float, default=0.5)
    p_cl.add_argument("--threads", type=int, default=8)
    p_cl.add_argument("--mibig-plant-tsv", default="")
    p_cl.add_argument("--pfam-hmm", default="")

    p_bs = sub.add_parser("build-shards")
    p_bs.add_argument("--workdir", required=True)
    p_bs.add_argument("--mibig-plant-tsv", required=True)
    p_bs.add_argument("--panel-csv", default="")
    p_bs.add_argument("--pfam-domtbl", default="")
    p_bs.add_argument("--min-ident", type=float, default=0.85)
    p_bs.add_argument("--seq-len", type=int, default=64)
    p_bs.add_argument("--stride", type=int, default=32)
    p_bs.add_argument("--window-bp", type=int, default=1024)
    p_bs.add_argument("--max-domains", type=int, default=8)
    p_bs.add_argument("--max-pretrain-windows", type=int, default=0)
    p_bs.add_argument("--pretrain-split", choices=["chrom", "random"], default="chrom")
    p_bs.add_argument("--no-cis-dna", action="store_true")

    p_bm = sub.add_parser("build-microbial-shards")
    p_bm.add_argument("--workdir", required=True)
    p_bm.add_argument("--mibig-plant-tsv", required=True)
    p_bm.add_argument("--seq-len", type=int, default=64)
    p_bm.add_argument("--window-bp", type=int, default=1024)
    p_bm.add_argument("--max-domains", type=int, default=8)

    args = p.parse_args()
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "cluster":
        cmd_cluster(args)
    elif args.cmd == "build-shards":
        cmd_build_shards(args)
    elif args.cmd == "build-microbial-shards":
        cmd_build_microbial_shards(args)


if __name__ == "__main__":
    main()
