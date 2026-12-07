"""
Build source-skewed (non-IID) worker shards from the SAME C4 documents as train.bin.

Each document is assigned to worker  hash(hostname(url)) % M,  so every worker
sees a disjoint set of websites (non-IID by source). Only documents that are
inside the IID corpus (the first `train_tokens` tokens, in file order) are used,
so the data *pool* matches the IID condition; only the partitioning differs.
Shards are truncated to equal length. Shard statistics (tokens, #hosts, entropy
of the host distribution) are written to skew_meta.json.

  python scripts/prepare_skew.py --M 4 --procs 16      (CPU-only job)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "c4_raw"
OUT = ROOT / "data" / "c4_gpt2"
M = 4
_tok = None


def host_bucket(url: str, m: int) -> tuple[int, str]:
    h = urlparse(url).hostname or ""
    h = h[4:] if h.startswith("www.") else h
    return int(hashlib.md5(h.encode()).hexdigest(), 16) % m, h


def _split(job):
    """
    Reuse the existing per-file token arrays (c4_raw/*.tok.npy, identical tokenization and
    document order as train.bin): documents are delimited by <|endoftext|>; only the URLs are
    read from the raw json. Returns per-worker token arrays restricted to the first `cap` tokens.
    """
    path, cap, m = job
    toks = np.load(path.replace(".json.gz", ".json.tok.npy"))
    ends = np.flatnonzero(toks == 50256) + 1                    # exclusive end of each document
    buckets, hosts = [], [Counter() for _ in range(m)]
    with gzip.open(path, "rt") as f:
        for line in f:
            b, h = host_bucket(json.loads(line)["url"], m)
            buckets.append((b, h))
    assert len(buckets) == len(ends), f"{path}: {len(buckets)} docs vs {len(ends)} EOT"
    starts = np.concatenate([[0], ends[:-1]])
    keep = ends <= cap                                          # same document cut-off as train.bin
    per = [[] for _ in range(m)]
    for (b, h), s0, e0, k in zip(buckets, starts, ends, keep):
        if not k:
            break
        per[b].append(toks[s0:e0])
        hosts[b][h] += int(e0 - s0)
    per = [np.concatenate(x) if x else np.zeros(0, np.uint16) for x in per]
    return path, per, hosts, int(min(cap, ends[-1]))


def main():
    global M
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    M = a.M
    meta = json.load(open(OUT / "meta.json"))
    budget = meta["train_tokens"]                      # same cut-off as the IID corpus
    files = [str(RAW / n) for n in meta["train_files"]]
    lens = [len(np.load(f.replace(".json.gz", ".json.tok.npy"), mmap_mode="r")) for f in files]
    jobs, used = [], 0
    for f, n in zip(files, lens):                      # per-file cap reproduces train.bin's cut-off
        if used >= budget:
            break
        jobs.append((f, min(n, budget - used), M)); used += min(n, budget - used)
    with Pool(a.procs) as pool:
        res = pool.map(_split, jobs, chunksize=1)
    shards = [[] for _ in range(M)]
    hosts = [Counter() for _ in range(M)]
    used = 0
    for _, per, hc, n in res:
        for b in range(M):
            shards[b].append(per[b]); hosts[b].update(hc[b])
        used += n
    arrs = [np.concatenate(s) for s in shards]
    L = min(len(x) for x in arrs)
    stats = []
    for w, x in enumerate(arrs):
        x[:L].tofile(OUT / f"train_skew_w{w}.bin.tmp")
        os.replace(OUT / f"train_skew_w{w}.bin.tmp", OUT / f"train_skew_w{w}.bin")
        tot = sum(hosts[w].values())
        ent = -sum(c / tot * math.log(c / tot) for c in hosts[w].values())
        stats.append({"worker": w, "tokens_before_trim": int(len(x)), "tokens": int(L),
                      "n_hosts": len(hosts[w]), "host_entropy_nats": ent,
                      "top_hosts": hosts[w].most_common(5)})
    json.dump({"M": M, "rule": "md5(hostname) % M", "pool_tokens": used, "per_worker": stats},
              open(OUT / "skew_meta.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


def _set_m(m):
    global M
    M = m


if __name__ == "__main__":
    main()
