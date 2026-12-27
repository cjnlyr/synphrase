"""Extract frozen ESM-2 mean-pooled protein embeddings (Bacformer-style continuous gene words).

Intended for Colab GPU execution during the 20-species SynPhrase v2.5 A100 campaign:
  1. Reads canonical protein FASTA (`>species||gene_id` / `>MIBIG||...`).
  2. Length-sorts proteins, computes FP16 mean-pooled hidden states (excluding BOS/EOS/PAD)
     using `facebook/esm2_t12_35M_UR50D` (480-d, default) or `t6_8M` (320-d) / `t30_150M` (640-d).
  3. Saves deterministic `esm2_embeddings.npz` (`keys`, `embs` float16 [N, D], `model_name`).
  4. Optional `--inject-shards-dir` is left as a separate step requiring `gene_keys` inside NPZ.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def read_fasta(path: Path, max_aa: int = 1022) -> list[tuple[str, str]]:
    recs = []
    hdr = None
    chunks: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    seq = "".join(chunks).upper().rstrip("*")[:max_aa]
                    recs.append((hdr, seq))
                hdr = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if hdr is not None:
            seq = "".join(chunks).upper().rstrip("*")[:max_aa]
            recs.append((hdr, seq))
    return recs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fasta", required=True, help="Canonical protein FASTA (>species||gene_id)")
    p.add_argument("--out-npz", required=True)
    p.add_argument("--model-name", default="facebook/esm2_t12_35M_UR50D")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-aa", type=int, default=1022)
    args = p.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    recs = read_fasta(Path(args.fasta), max_aa=args.max_aa)
    # Length-sort for minimal padding waste on GPU
    order = sorted(range(len(recs)), key=lambda i: len(recs[i][1]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"[ESM2] model={args.model_name} | n_seqs={len(recs):,} | device={device} | dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name, torch_dtype=dtype).to(device).eval()
    emb_dim = int(model.config.hidden_size)
    embs = np.zeros((len(recs), emb_dim), dtype=np.float16)

    with torch.inference_mode():
        for s in range(0, len(order), args.batch_size):
            idxs = order[s : s + args.batch_size]
            seqs = [recs[i][1] for i in idxs]
            enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=args.max_aa + 2)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            out = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            # Exclude BOS (pos 0) and EOS (last valid token) from residue mean pooling
            res_mask = attn_mask.clone().bool()
            res_mask[:, 0] = False
            eos_pos = attn_mask.sum(dim=1) - 1
            res_mask[torch.arange(len(idxs), device=device), eos_pos.clamp(min=0)] = False
            m_f = res_mask.unsqueeze(-1).to(out.dtype)
            pooled = (out * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
            embs[idxs] = pooled.cpu().numpy().astype(np.float16)
            if (s // args.batch_size) % 200 == 0:
                print(f"  done {min(len(order), s + args.batch_size):,}/{len(order):,} ({time.time() - t0:.1f}s)", flush=True)

    keys = np.array([r[0] for r in recs], dtype=object)
    out_p = Path(args.out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, keys=keys, embs=embs)
    meta = {
        "model_name": args.model_name,
        "n_seqs": len(recs),
        "emb_dim": emb_dim,
        "elapsed_sec": round(time.time() - t0, 2),
        "bytes": out_p.stat().st_size,
    }
    out_p.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[DONE]", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
