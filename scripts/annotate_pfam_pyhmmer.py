"""Fast in-memory Pfam-A domain annotation via pyhmmer (85%-id rep propagation).

Writes a domtblout-compatible TSV matching stage1_build_dataset._parse_pfam_domtbl:
  col 0: target_name (species||gene_id or MIBIG||tok)
  col 4: query_accession (PFxxxxx)
  col 12: i_evalue
"""

from __future__ import annotations

import argparse
import gzip
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Annotate protein FASTA with Pfam-A via pyhmmer")
    p.add_argument("--pfam-hmm-gz", required=True)
    p.add_argument("--proteins-fasta", required=True)
    p.add_argument("--out-domtbl", required=True)
    p.add_argument("--cluster85-tsv", default="", help="Optional mmseqs linclust 0.85 TSV for fast rep->member propagation")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--max-seqs", type=int, default=0, help="Benchmark limit (0 = all)")
    args = p.parse_args()

    import pyhmmer

    t0 = time.time()
    pfam_path = Path(args.pfam_hmm_gz)
    # Decompress once to avoid slow gzip seek overhead inside pyhmmer
    if pfam_path.suffix == ".gz":
        raw_hmm = pfam_path.with_suffix("")
        if not raw_hmm.exists() or raw_hmm.stat().st_size == 0:
            raw_tmp = raw_hmm.with_suffix(".hmm.tmp")
            print(f"[PFAM] Decompressing {pfam_path.name} -> {raw_hmm.name}", flush=True)
            with gzip.open(pfam_path, "rb") as fin, open(raw_tmp, "wb") as fout:
                while True:
                    chunk = fin.read(1 << 22)
                    if not chunk:
                        break
                    fout.write(chunk)
            os.replace(raw_tmp, raw_hmm)
        hmm_src = raw_hmm
    else:
        hmm_src = pfam_path

    # Load sequences (optionally only 85%-id representatives)
    target_fa = Path(args.proteins_fasta)
    rep_to_members: dict[str, list[str]] = defaultdict(list)
    if args.cluster85_tsv and Path(args.cluster85_tsv).exists():
        with open(args.cluster85_tsv, "r", encoding="utf-8") as fc:
            for line in fc:
                rep, mem = line.rstrip("\n").split("\t")
                rep_to_members[rep].append(mem)
        print(f"[PFAM] Loaded 85%-id map: {len(rep_to_members):,} reps", flush=True)

    alphabet = pyhmmer.easel.Alphabet.amino()
    seqs = []
    with pyhmmer.easel.SequenceFile(str(target_fa), digital=True, alphabet=alphabet) as sf:
        for seq in sf:
            seqs.append(seq)
            if args.max_seqs > 0 and len(seqs) >= args.max_seqs:
                break
    print(f"[PFAM] Loaded {len(seqs):,} sequences in {time.time()-t0:.1f}s; streaming HMMs (cpus={args.cpus})...", flush=True)

    out_path = Path(args.out_domtbl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp")
    n_models = 0
    n_hits = 0
    t_scan = time.time()

    with open(tmp_out, "w", encoding="utf-8") as fout, pyhmmer.plan7.HMMFile(str(hmm_src)) as hf:
        for hits in pyhmmer.hmmer.hmmsearch(hf, seqs, cpus=args.cpus, bit_cutoffs="gathering"):
            n_models += 1
            # pyhmmer >= 0.11 uses hits.query.name / hits.query.accession; older versions used hits.query_name
            q_obj = getattr(hits, "query", None)
            q_name_raw = getattr(q_obj, "name", None) if q_obj is not None else getattr(hits, "query_name", None)
            q_acc_raw = getattr(q_obj, "accession", None) if q_obj is not None else getattr(hits, "query_accession", None)
            if q_name_raw is None:
                q_name_raw = f"MODEL_{n_models}"
            q_name = q_name_raw.decode() if isinstance(q_name_raw, bytes) else str(q_name_raw)
            if not q_acc_raw:
                q_acc_raw = q_name
            q_acc = (q_acc_raw.decode() if isinstance(q_acc_raw, bytes) else str(q_acc_raw)).split(".")[0]
            for hit in hits:
                if not hit.included:
                    continue
                t_name = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
                best_ie = min((dom.i_evalue for dom in hit.domains if dom.included), default=hit.evalue)
                members = rep_to_members.get(t_name, [t_name])
                for mem in members:
                    # Standard 13+ column domtblout subset: [0]=target [4]=query_acc [12]=i_evalue
                    fout.write(f"{mem}\t-\t0\t{q_name}\t{q_acc}\t0\t{hit.evalue:.3e}\t{hit.score:.1f}\t0\t1\t1\t0\t{best_ie:.3e}\n")
                    n_hits += 1
            if n_models % 250 == 0 and n_models <= 1000:
                el = time.time() - t_scan
                print(f"  [PFAM] {n_models:,} HMMs scanned | {n_hits:,} hits | {el:.1f}s ({n_models/max(el,1e-6):.1f} HMM/s)", flush=True)
            elif n_models % 2500 == 0:
                el = time.time() - t_scan
                print(f"  [PFAM] {n_models:,} HMMs scanned | {n_hits:,} hits | {el:.1f}s ({n_models/max(el,1e-6):.1f} HMM/s)", flush=True)

    os.replace(tmp_out, out_path)
    print(f"[DONE] Pfam-A scan complete: {n_models:,} HMMs, {n_hits:,} hits in {time.time()-t_scan:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
