"""
Prepare a pre-tokenized C4 (en) corpus for cluster training.

Compute nodes on Prajna have no internet, so this runs in two phases:

  # 1) login node: download raw shards + GPT-2 tokenizer (network only, light CPU)
  python scripts/prepare_data.py download --n_train_files 15

  # 2) CPU-only Slurm job: tokenize into flat uint16 token files
  python scripts/prepare_data.py tokenize --train_tokens 2150000000 --procs 32

Output (data/c4_gpt2/):
  train.bin  uint16 GPT-2 token ids, documents separated by <|endoftext|>
  val.bin    same, from the official C4 validation split (held out)
  meta.json  token counts, source files, tokenizer
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "c4_raw"
OUT = ROOT / "data" / "c4_gpt2"
BASE = "https://huggingface.co/datasets/allenai/c4/resolve/main/en"


def train_name(i: int) -> str:
    return f"c4-train.{i:05d}-of-01024.json.gz"


def val_name(i: int) -> str:
    return f"c4-validation.{i:05d}-of-00008.json.gz"


def download(args) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    names = [train_name(i) for i in range(args.n_train_files)] + [val_name(0)]
    procs = []
    for n in names:
        dst = RAW / n
        if dst.exists() and dst.stat().st_size > 1_000_000:
            continue
        procs.append(subprocess.Popen(
            ["curl", "-sSfL", "--retry", "5", "-o", str(dst) + ".part", f"{BASE}/{n}"]))
        if len(procs) >= 4:
            procs.pop(0).wait()
    for p in procs:
        p.wait()
    for part in RAW.glob("*.part"):
        part.rename(str(part)[:-5])
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained("gpt2")          # cache tokenizer for offline use
    print("downloaded:", sorted(p.name for p in RAW.glob("*.json.gz")))


_tok = None


def _encode_file(path: str) -> str:
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained("gpt2")
    eot = _tok.eos_token_id
    out = Path(path).with_suffix(".tok.npy")
    if out.exists():
        return str(out)
    chunks: list[np.ndarray] = []
    batch: list[str] = []

    def flush():
        enc = _tok(batch)["input_ids"]
        flat = []
        for e in enc:
            flat.extend(e); flat.append(eot)
        chunks.append(np.asarray(flat, dtype=np.uint16))
        batch.clear()

    with gzip.open(path, "rt") as f:
        for line in f:
            batch.append(json.loads(line)["text"])
            if len(batch) == 2000:
                flush()
    if batch:
        flush()
    arr = np.concatenate(chunks)
    np.save(str(out) + ".tmp.npy", arr)
    os.replace(str(out) + ".tmp.npy", out)
    return str(out)


def tokenize(args) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    OUT.mkdir(parents=True, exist_ok=True)
    trains = sorted(str(p) for p in RAW.glob("c4-train.*.json.gz"))
    vals = sorted(str(p) for p in RAW.glob("c4-validation.*.json.gz"))
    with Pool(args.procs) as pool:
        tr_tok = pool.map(_encode_file, trains, chunksize=1)
        va_tok = pool.map(_encode_file, vals, chunksize=1)

    def concat(files, dst, cap):
        total = 0
        mm_path = OUT / (dst + ".tmp")
        with open(mm_path, "wb") as f:
            for fp in files:
                a = np.load(fp, mmap_mode="r")
                if cap and total + len(a) > cap:
                    a = a[: cap - total]
                f.write(np.ascontiguousarray(a).tobytes())
                total += len(a)
                if cap and total >= cap:
                    break
        os.replace(mm_path, OUT / dst)
        return total

    n_tr = concat(tr_tok, "train.bin", args.train_tokens)
    n_va = concat(va_tok, "val.bin", args.val_tokens)
    meta = {"tokenizer": "gpt2", "dtype": "uint16", "train_tokens": n_tr, "val_tokens": n_va,
            "train_files": [Path(p).name for p in trains], "val_files": [Path(p).name for p in vals]}
    json.dump(meta, open(OUT / "meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))
    if n_tr < args.train_tokens:
        print(f"WARNING: only {n_tr:,} train tokens (< {args.train_tokens:,}); download more files.",
              file=sys.stderr)


def fwedu(args) -> None:
    """Second corpus: FineWeb-Edu sample-10BT parquet -> data/fwedu_gpt2/{train,val}.bin.
    val = the LAST val_tokens of the last file (never in train)."""
    import pyarrow.parquet as pq
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ["TOKENIZERS_PARALLELISM"] = "false"
    raw = ROOT / "data" / "fwedu_raw"; out = ROOT / "data" / "fwedu_gpt2"; out.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in raw.glob("*.parquet"))
    jobs = []
    for f in files:
        n = pq.ParquetFile(f).num_row_groups
        jobs += [(f, g) for g in range(n)]
    with Pool(args.procs) as pool:
        parts = pool.map(_encode_rowgroup, jobs, chunksize=1)
    allt = np.concatenate(parts)
    val = allt[-args.val_tokens:]
    train = allt[:-args.val_tokens][: args.train_tokens]
    train.tofile(out / "train.bin"); val.tofile(out / "val.bin")
    meta = {"tokenizer": "gpt2", "dtype": "uint16", "train_tokens": int(len(train)), "val_tokens": int(len(val)),
            "source": "HuggingFaceFW/fineweb-edu sample/10BT", "files": [Path(f).name for f in files]}
    json.dump(meta, open(out / "meta.json", "w"), indent=2); print(meta)


def _encode_rowgroup(job):
    global _tok
    import pyarrow.parquet as pq
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained("gpt2")
    f, g = job
    texts = pq.ParquetFile(f).read_row_group(g, columns=["text"]).column("text").to_pylist()
    out = []
    for i in range(0, len(texts), 2000):
        for e in _tok(texts[i:i + 2000])["input_ids"]:
            out.extend(e); out.append(_tok.eos_token_id)
    return np.asarray(out, dtype=np.uint16)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--n_train_files", type=int, default=15)
    t = sub.add_parser("tokenize")
    t.add_argument("--train_tokens", type=int, default=2_150_000_000)
    t.add_argument("--val_tokens", type=int, default=20_000_000)
    t.add_argument("--procs", type=int, default=16)
    fw = sub.add_parser("fwedu")
    fw.add_argument("--train_tokens", type=int, default=2_100_000_000)
    fw.add_argument("--val_tokens", type=int, default=20_000_000)
    fw.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    {"download": download, "tokenize": tokenize, "fwedu": fwedu}[a.cmd](a)
