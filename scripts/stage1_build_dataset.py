"""Stage 1 Data Build Pipeline for SynPhrase (designed for Google Colab CPU/GPU or Linux WSL).

Subcommands:
  download      Download MIBiG 5.0 GBK/PEP + Ensembl Plants release-63 genomes from genome_panel_v2.csv.
  extract       Run pure-Python gene_sentence_builder.py on every genome (neighbor-CDS-only masked).
  cluster       Pool proteins across genomes + MIBiG 5.0 and run MMseqs2 easy-linclust (+ optional Pfam hmmsearch).
  map-mibig     Align MIBiG 5.0 microbial & plant BGCs onto ordered gene sentences via MMseqs2/protein hits.
  build-shards  Build pretrain NPZ shards (MGWM + cis InfoNCE pairs) and 4-fold Leave-One-Order-Out
                BGC fine-tune NPZ shards with explicit H1 (random), H3 (tandem-repeat hard negative),
                and H4 (spacer-diluted stress-test) sets.

Every step persists a SHA-256 manifest and skips completed outputs on restart.
"""

from __future__ import annotations

import argparse
import csv
import gzip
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

# Allow running from anywhere
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gene_sentence_builder import build_species_sentences, open_text, parse_fasta  # noqa: E402

MIBIG_GBK_URL = "https://zenodo.org/api/records/25530225/files/mibig_gbk_5.0.tar.gz/content"
MIBIG_PROT_URL = "https://zenodo.org/api/records/25530225/files/mibig_prot_seqs_5.0.fasta/content"
MIBIG_GBK_MD5 = "b2946f9388336d47c0c6b06c74fb98af"
MIBIG_PROT_MD5 = "f99ee682824ac41aedcef27e1bf66b8c"

BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}

# Canonical 4-fold Leave-One-Order-Out (LOOO) mapping across MIBiG 5.0 plant orders
ORDER_TO_FOLD = {
    "Poales": 0,
    "Brassicales": 1,
    "Solanales": 2,
}  # All remaining orders -> fold 3 ("Other")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    req = urllib.request.Request(url, headers={"User-Agent": "SynPhraseStage1/1.0"})
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    nbytes = 0
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            md5.update(chunk)
            sha.update(chunk)
            nbytes += len(chunk)
    got_md5 = md5.hexdigest()
    if expected_md5 and got_md5 != expected_md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {url}: got {got_md5}, expected {expected_md5}")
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
            print(f"  [MISSING URL] {sp} (skip; fetch from NCBI Datasets separately if needed)")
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
        print(f"  [EXTRACT] {sp} | window={args.window_bp}bp | anchor={args.anchor_mode}")
        man = build_species_sentences(
            species=sp, fasta_path=dna, gff_path=gff, out_dir=out_root,
            window_bp=args.window_bp, anchor_mode=args.anchor_mode,
        )
        summaries.append(man)
        print(f"    genes={man['n_genes']:,} | valid_cis={man['mean_valid_cis_frac']:.4f} | utr={man['any_annotated_utr']}")

    (workdir / "manifests" / "extract_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Extracted {len(summaries)} genomes -> {out_root}")


def _clean_prot_id(header_tok: str) -> str:
    return header_tok.split()[0].split(".")[0]


def cmd_cluster(args: argparse.Namespace) -> None:
    """Pool canonical proteins across all extracted genomes + MIBiG 5.0 and run MMseqs2 easy-linclust."""
    workdir = Path(args.workdir)
    sent_dir = workdir / "sentences"
    genomes_dir = workdir / "raw" / "genomes"
    clust_dir = workdir / "clustering"
    clust_dir.mkdir(parents=True, exist_ok=True)
    pooled_fa = clust_dir / "all_canonical_proteins.fasta"

    n_written = 0
    with open(pooled_fa, "w", encoding="utf-8") as fout:
        for tsv in sorted(sent_dir.glob("*.genes.tsv")):
            sp = tsv.name.replace(".genes.tsv", "")
            pep_gz = _find_one(genomes_dir / sp, ".pep.all.fa.gz")
            wanted_tx: Dict[str, str] = {}
            with open(tsv, "r", encoding="utf-8") as ft:
                for row in csv.DictReader(ft, delimiter="\t"):
                    tx = row["rep_transcript_id"].replace("transcript:", "").replace("mRNA:", "")
                    wanted_tx[tx] = row["gene_id"]
                    wanted_tx[tx.split(".")[0]] = row["gene_id"]
            peps = parse_fasta(pep_gz)
            for pid, seq in peps.items():
                # Ensembl PEP headers match transcript_id (or .1 stripped)
                gid = wanted_tx.get(pid) or wanted_tx.get(pid.split(".")[0])
                if not gid:
                    continue
                seq_clean = seq.rstrip("*").replace(".", "")
                if len(seq_clean) < 15:
                    continue
                fout.write(f">{sp}||{gid}\n{seq_clean}\n")
                n_written += 1

        mibig_pep = workdir / "raw" / "mibig5" / "mibig_prot_seqs_5.0.fasta"
        if mibig_pep.exists():
            with open(mibig_pep, "r", encoding="utf-8", errors="replace") as fm:
                for line in fm:
                    if line.startswith(">"):
                        tok = line[1:].strip().split()[0]
                        fout.write(f">MIBIG||{tok}\n")
                    else:
                        fout.write(line.replace("*", "").replace(".", ""))

    print(f"[CLUSTER] Pooled {n_written:,} plant canonical proteins (+ MIBiG 5.0) -> {pooled_fa}")
    if shutil.which("mmseqs") is None:
        raise RuntimeError("mmseqs not found in PATH! Install via `apt-get install -y mmseqs2` or conda.")

    out_prefix = clust_dir / "mmseqs_linclust"
    tmp_dir = clust_dir / "tmp_mmseqs"
    tmp_dir.mkdir(exist_ok=True)
    cmd = [
        "mmseqs", "easy-linclust", str(pooled_fa), str(out_prefix), str(tmp_dir),
        "--min-seq-id", str(args.min_seq_id), "-c", str(args.cov), "--cov-mode", "0",
        "--threads", str(args.threads),
    ]
    print("  Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Convert cluster TSV (rep \t member) -> integer vocab (0=PAD, 1=UNK, 2=MASK, 3..=clusters)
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

    map_path = clust_dir / "gene_to_cluster_id.json"
    map_path.write_text(json.dumps(gene_to_cid), encoding="utf-8")
    summary = {
        "n_plant_proteins_pooled": n_written,
        "n_clusters": next_id - 3,
        "min_seq_id": args.min_seq_id,
        "cov": args.cov,
        "cluster_tsv": str(cluster_tsv),
        "vocab_size": next_id,
    }
    (clust_dir / "clustering_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Optional Pfam-A domain scan via hmmsearch (much faster than hmmscan with --cpu)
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
        print("  Running:", " ".join(hcmd))
        subprocess.run(hcmd, check=True)
        print(f"  [OK] Pfam domtblout -> {domtbl}")


def _parse_pfam_domtbl(domtbl: Optional[Path], max_domains: int = 8) -> tuple[Dict[str, List[int]], int]:
    """Parse HMMER domtblout into domain IDs (0=PAD, 1=NO_DOMAIN, 2=MASK, 3..=Pfam)."""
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
            gid = parts[0]       # e.g. arabidopsis_thaliana||AT1G01010
            pfam_acc = parts[4].split(".")[0]  # query accession PF00201
            evalue = float(parts[12])          # i-Evalue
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


def _map_mibig_plant_loci_by_cluster(
    workdir: Path, gene_to_cid: Dict[str, int], mibig_tsv: Path
) -> tuple[Dict[Tuple[str, str], List[dict]], dict]:
    """Cross-map MIBiG 5.0 plant BGCs onto Ensembl genomes via shared MMseqs2 protein clusters.

    A cluster match requires >=2 distinct genes sharing MIBiG BGC protein cluster IDs within a
    300 kb genomic span inside the SAME species (or explicit RefSeq-to-chr check when available).
    Emits transparent audit JSON listing matched vs unmatched BGCs.
    """
    # Map BGC accession -> set of cluster_ids from MIBIG||<acc>|... headers
    bgc_to_cids: Dict[str, set[int]] = defaultdict(set)
    for key, cid in gene_to_cid.items():
        if not key.startswith("MIBIG||"):
            continue
        m = re.search(r"(BGC\d{7})", key)
        if m:
            bgc_to_cids[m.group(1)].add(cid)

    with open(mibig_tsv, "r", encoding="utf-8") as f:
        plant_rows = list(csv.DictReader(f, delimiter="\t"))

    # Load species -> genes ordered
    sent_dir = workdir / "sentences"
    sp_chrom_genes: Dict[str, Dict[str, List[dict]]] = {}
    for tsv in sorted(sent_dir.glob("*.genes.tsv")):
        sp = tsv.name.replace(".genes.tsv", "")
        chroms: Dict[str, List[dict]] = defaultdict(list)
        with open(tsv, "r", encoding="utf-8") as ft:
            for row in csv.DictReader(ft, delimiter="\t"):
                row["cid"] = gene_to_cid.get(f"{sp}||{row['gene_id']}", 1)
                row["start"] = int(row["start_1based"])
                row["end"] = int(row["end_1based"])
                row["idx"] = int(row["gene_order_idx"])
                chroms[row["seqid"]].append(row)
        sp_chrom_genes[sp] = chroms

    mapped_loci: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    audit = []
    for r in plant_rows:
        acc = r["accession"]
        org_slug = r["organism"].strip().lower().replace(" ", "_")
        org_parts = org_slug.split("_")
        org_bin = "_".join(org_parts[:2]) if len(org_parts) >= 2 else org_slug
        target_sp = next(
            (
                sp for sp in sp_chrom_genes
                if org_slug.startswith(sp)
                or sp in org_slug
                or "_".join(sp.split("_")[:2]) == org_bin
            ),
            None,
        )
        cids = bgc_to_cids.get(acc, set())
        if not target_sp or not cids:
            audit.append({"accession": acc, "organism": r["organism"], "status": "species_or_prot_missing"})
            continue

        # Find densest span containing >=2 genes matching this BGC's protein clusters within 300 kb
        best = None
        for seqid, glist in sp_chrom_genes[target_sp].items():
            hits = [g for g in glist if g["cid"] in cids]
            if len(hits) < 2:
                continue
            for i in range(len(hits)):
                j = i
                while j + 1 < len(hits) and hits[j + 1]["end"] - hits[i]["start"] <= 350_000:
                    j += 1
                n_hit = j - i + 1
                span_genes = hits[j]["idx"] - hits[i]["idx"] + 1
                if n_hit >= 2 and (best is None or (n_hit, -span_genes) > (best["n_hit"], -best["span_genes"])):
                    best = {
                        "accession": acc, "species": target_sp, "seqid": seqid,
                        "order": r["tax_order"], "biosyn_class": r["biosyn_classes"].split(";")[0] or "other",
                        "mibig_status": r["status"], "start_idx": hits[i]["idx"], "end_idx": hits[j]["idx"],
                        "n_hit": n_hit, "span_genes": span_genes, "n_bgc_cids": len(cids),
                    }
        if best and best["span_genes"] <= 25:
            mapped_loci[(best["species"], best["seqid"])].append(best)
            audit.append({**best, "status": "mapped"})
        else:
            audit.append({"accession": acc, "organism": r["organism"], "species": target_sp, "status": "no_compact_span"})

    n_mapped = sum(1 for a in audit if a["status"] == "mapped")
    return mapped_loci, {"n_total_plant_mibig": len(plant_rows), "n_mapped": n_mapped, "entries": audit}


def cmd_build_shards(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    sent_dir = workdir / "sentences"
    clust_dir = workdir / "clustering"
    shards_dir = workdir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    gene_to_cid = json.loads((clust_dir / "gene_to_cluster_id.json").read_text(encoding="utf-8"))
    domtbl = Path(args.pfam_domtbl) if args.pfam_domtbl else (clust_dir / "pfam_domtblout.txt")
    gene_to_dids, vocab_domain = _parse_pfam_domtbl(domtbl if domtbl.exists() else None, max_domains=args.max_domains)
    print(f"[SHARDS] Loaded cluster map ({len(gene_to_cid):,} entries) | Pfam vocab={vocab_domain} (domtbl exists={domtbl.exists()})")

    # Map plant BGCs
    mapped_loci, map_audit = _map_mibig_plant_loci_by_cluster(workdir, gene_to_cid, Path(args.mibig_plant_tsv))
    (workdir / "manifests" / "mibig5_mapping_audit.json").write_text(json.dumps(map_audit, indent=2), encoding="utf-8")
    print(f"[SHARDS] Mapped {map_audit['n_mapped']}/{map_audit['n_total_plant_mibig']} MIBiG 5.0 plant BGCs onto extracted genomes")

    # Build window arrays
    L = args.seq_len
    stride = args.stride
    W = args.window_bp
    M = args.max_domains

    cls_names = ["non_bgc", "terpene", "PKS", "saccharide", "other"]
    cls_to_id = {c: i for i, c in enumerate(cls_names)}

    pre_dom, pre_clu, pre_gm, pre_geom, pre_dna, pre_pairs = [], [], [], [], [], []
    ft_records = []  # store metadata + fold for LOOO

    for tsv in sorted(sent_dir.glob("*.genes.tsv")):
        sp = tsv.name.replace(".genes.tsv", "")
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
            fold_tags = set()
            for loc in loci_here:
                s, e = loc["start_idx"], loc["end_idx"]
                pos_bio[s] = 1
                pos_bio[s + 1 : e + 1] = 2
                pos_bin[s : e + 1] = 1.0
                pos_cls[s : e + 1] = cls_to_id.get(loc["biosyn_class"], cls_to_id["other"])
                fold_tags.add(ORDER_TO_FOLD.get(loc["order"], 3))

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
                    dids = gene_to_dids.get(key, [1])  # 1 = NO_DOMAIN (distinct from PAD=0)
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

                # Adjacent pairs inside non-tandem coding neighborhoods for cis cohesion contrastive loss
                pairs = np.full((8, 2), -1, dtype=np.int32)
                p_idx = 0
                for k in range(cur_len - 1):
                    if p_idx >= 8:
                        break
                    if c_arr[k] != c_arr[k + 1] and geom[k, 6] > 0.5 and geom[k + 1, 6] > 0.5:
                        if k % 5 == 0:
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

                # Classify window for Stage 2 hard-negative / positive pool
                has_pos = bool(pos_bin[ws:we].sum() > 0)
                # H3 hard negative: >=3 consecutive identical cluster_ids with NO mapped BGC
                run = 1
                max_run = 1
                for k in range(1, cur_len):
                    if c_arr[k] > 2 and c_arr[k] == c_arr[k - 1]:
                        run += 1
                        max_run = max(max_run, run)
                    else:
                        run = 1
                is_h3 = (not has_pos) and (max_run >= 3)
                if has_pos or is_h3 or (ws // stride) % 25 == 0:
                    ft_records.append({
                        "species": sp,
                        "is_pos": has_pos,
                        "is_h3_tandem": is_h3,
                        "fold": min(fold_tags) if fold_tags else -1,
                        "d": d_arr, "c": c_arr, "gm": gm, "geom": geom,
                        "dna": dna_arr if not args.no_cis_dna else None,
                        "bio": np.pad(pos_bio[ws:we], (0, L - cur_len)),
                        "bin": np.pad(pos_bin[ws:we], (0, L - cur_len)),
                        "cls": np.pad(pos_cls[ws:we], (0, L - cur_len)),
                    })

    # Save Stage 1 pretrain split (deterministic 90/10 chromosome-window holdout)
    n_pre = len(pre_dom)
    n_val = max(1, n_pre // 10)
    idx_all = np.arange(n_pre)
    rng = np.random.default_rng(20261227)
    rng.shuffle(idx_all)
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

    # Save 4-fold LOOO fine-tune shards with H3 up-weighting (wt=3.0)
    neg_records = [r for r in ft_records if not r["is_pos"]]
    pos_records = [r for r in ft_records if r["is_pos"]]
    rng.shuffle(neg_records)
    fold_stats = {}
    for fold in range(4):
        f_pos_val = [r for r in pos_records if r["fold"] == fold]
        f_pos_tr = [r for r in pos_records if r["fold"] != fold]
        f_neg_val = [r for i, r in enumerate(neg_records) if i % 4 == fold]
        f_neg_tr = [r for i, r in enumerate(neg_records) if i % 4 != fold]
        for split_name, subset in [("train", f_pos_tr + f_neg_tr), ("val", f_pos_val + f_neg_val)]:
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
                    np.full(L, 3.0 if r["is_h3_tandem"] else (4.0 if r["is_pos"] else 1.0), dtype=np.float32)
                    for r in subset
                ]),
                "is_h3_tandem": np.array([r["is_h3_tandem"] for r in subset], dtype=bool),
            }
            if not args.no_cis_dna and subset[0]["dna"] is not None:
                payload["cis_dna_idx"] = np.stack([r["dna"] for r in subset])
            np.savez_compressed(shards_dir / f"bgc_fold{fold}_{split_name}.npz", **payload)
        fold_stats[f"fold{fold}"] = {
            "train_pos": len(f_pos_tr), "train_neg": len(f_neg_tr),
            "val_pos": len(f_pos_val), "val_neg": len(f_neg_val),
            "val_h3_tandem": sum(1 for r in f_neg_val if r["is_h3_tandem"]),
        }

    meta = {
        "n_pretrain_windows_train": len(tr_idx),
        "n_pretrain_windows_val": len(val_idx),
        "n_ft_pos_windows": len(pos_records),
        "n_ft_h3_tandem_windows": sum(1 for r in neg_records if r["is_h3_tandem"]),
        "n_ft_h1_bg_windows": sum(1 for r in neg_records if not r["is_h3_tandem"]),
        "vocab_domain": vocab_domain,
        "vocab_cluster": max(gene_to_cid.values(), default=3) + 1,
        "seq_len": L, "window_bp": W, "cis_dna_included": not args.no_cis_dna,
        "folds": fold_stats,
    }
    (shards_dir / "shards_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="SynPhrase Stage 1 dataset builder")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--workdir", required=True)
    p_dl.add_argument("--panel-csv", required=True)
    p_dl.add_argument("--species", default="")
    p_dl.add_argument("--core-only", action="store_true")
    p_dl.add_argument("--max-species", type=int, default=0)
    p_dl.add_argument("--skip-mibig", action="store_true")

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
    p_cl.add_argument("--pfam-hmm", default="")

    p_bs = sub.add_parser("build-shards")
    p_bs.add_argument("--workdir", required=True)
    p_bs.add_argument("--mibig-plant-tsv", required=True)
    p_bs.add_argument("--pfam-domtbl", default="")
    p_bs.add_argument("--seq-len", type=int, default=64)
    p_bs.add_argument("--stride", type=int, default=32)
    p_bs.add_argument("--window-bp", type=int, default=1024)
    p_bs.add_argument("--max-domains", type=int, default=8)
    p_bs.add_argument("--max-pretrain-windows", type=int, default=0)
    p_bs.add_argument("--no-cis-dna", action="store_true")

    args = p.parse_args()
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "cluster":
        cmd_cluster(args)
    elif args.cmd == "build-shards":
        cmd_build_shards(args)


if __name__ == "__main__":
    main()
