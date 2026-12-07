"""
Dataset and data-loading utilities.

Shard modes (controlled by DataConfig.shard_mode):
  "iid"          – randomly permuted equal-size shards (one per worker)
  "domain_skew"  – workers see different domains of the corpus
  "clone"        – all workers see identical data (Clone-DiLoCo control)
  "shuffle"      – independent shuffles of the same corpus

For the smoke test / local debugging, a "synthetic" corpus mode generates
random token tensors without any real data dependency.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Iterator, List, Optional

import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, IterableDataset


# ---------------------------------------------------------------------------
# Synthetic corpus (for smoke tests / CI)
# ---------------------------------------------------------------------------

class SyntheticTokenDataset(IterableDataset):
    """
    Infinite stream of random token sequences.
    Deterministic given (vocab_size, seq_len, worker_seed).
    """

    def __init__(self, vocab_size: int, seq_len: int, seed: int = 0) -> None:
        self.vocab_size = vocab_size
        self.seq_len    = seq_len
        self.seed       = seed

    def __iter__(self) -> Iterator[Tensor]:
        rng = torch.Generator()
        rng.manual_seed(self.seed)
        while True:
            tokens = torch.randint(0, self.vocab_size, (self.seq_len + 1,), generator=rng)
            yield tokens


# ---------------------------------------------------------------------------
# Token-stream dataset (real corpora loaded via HuggingFace datasets)
# ---------------------------------------------------------------------------

class TokenStreamDataset(IterableDataset):
    """
    Streams and packs tokens from a HuggingFace dataset (in-memory or streaming).

    Supports:
      - Datasets with "text" column (tokenizes on-the-fly with tokenizer_name)
      - Pre-tokenized datasets with "input_ids" column
      - Packing variable-length sequences into fixed-length (seq_len + 1) blocks
      - Infinite cyclic stream or bounded token stream

    Parameters
    ----------
    hf_dataset : datasets.Dataset or datasets.IterableDataset
        A HuggingFace dataset yielding dicts with "text" or "input_ids".
    tokenizer_name : str
        HuggingFace tokenizer identifier (e.g. "gpt2").
    seq_len : int
        Context window length. Emits chunks of size seq_len + 1.
    seed : int
        Shuffle seed for this worker's shard.
    """

    def __init__(
        self,
        hf_dataset,
        tokenizer_name: str = "gpt2",
        seq_len: int = 512,
        seed: int = 0,
    ) -> None:
        self._ds            = hf_dataset
        self.tokenizer_name = tokenizer_name
        self.seq_len        = seq_len
        self._seed          = seed
        self._tokenizer     = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer  # type: ignore
                tok = AutoTokenizer.from_pretrained(self.tokenizer_name, use_fast=True)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                self._tokenizer = tok
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load tokenizer '{self.tokenizer_name}'. "
                    f"Ensure `transformers` is installed. Error: {e}"
                )
        return self._tokenizer

    def __iter__(self) -> Iterator[Tensor]:
        tokenizer = None
        buf: list[int] = []

        # Apply shuffle if streaming dataset supports it
        ds_iter = self._ds
        if hasattr(ds_iter, "shuffle"):
            try:
                ds_iter = ds_iter.shuffle(seed=self._seed, buffer_size=10_000)
            except Exception:
                pass

        while True:
            processed_any = False
            for item in ds_iter:
                processed_any = True
                if "input_ids" in item:
                    tok_ids = item["input_ids"]
                elif "text" in item:
                    if tokenizer is None:
                        tokenizer = self._get_tokenizer()
                    text = item["text"]
                    if not text:
                        continue
                    tok_ids = tokenizer.encode(text)
                    if tokenizer.eos_token_id is not None:
                        tok_ids.append(tokenizer.eos_token_id)
                else:
                    continue

                buf.extend(tok_ids)
                while len(buf) >= self.seq_len + 1:
                    chunk = buf[: self.seq_len + 1]
                    buf   = buf[self.seq_len + 1 :]
                    yield torch.tensor(chunk, dtype=torch.long)

            if not processed_any:
                break


# ---------------------------------------------------------------------------
# Shard builder
# ---------------------------------------------------------------------------

def build_worker_datasets(
    corpus: str,
    tokenizer_name: str,
    seq_len: int,
    M_workers: int,
    shard_mode: str,
    shard_seed: int,
    vocab_size: int,
    token_budget: int = 0,
) -> List[IterableDataset]:
    """
    Return a list of M datasets — one per worker.

    Parameters
    ----------
    corpus       : "synthetic" | "c4" | "dolma" | "fineweb"
    tokenizer_name : "gpt2" or huggingface tokenizer name
    seq_len      : sequence length
    M_workers    : number of replicas (1 for SNOO/SW-AdamW)
    shard_mode   : "iid" | "domain_skew" | "clone" | "shuffle"
    shard_seed   : base seed; each worker offset by worker index
    vocab_size   : vocabulary size
    token_budget : total training tokens
    """

    if corpus == "synthetic":
        datasets = []
        for w in range(M_workers):
            # clone mode -> all workers share identical seed
            worker_seed = shard_seed if shard_mode == "clone" else shard_seed + w
            datasets.append(SyntheticTokenDataset(vocab_size, seq_len, seed=worker_seed))
        return datasets

    # Real corpus path
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        raise ImportError("Install `datasets` to use real corpora: pip install datasets")

    if corpus == "c4":
        dataset_name = "allenai/c4"
        dataset_subset = "en"
    elif corpus == "fineweb":
        dataset_name = "HuggingFaceFW/fineweb"
        dataset_subset = None
    else:
        raise ValueError(f"Unsupported corpus: {corpus!r}")

    datasets = []
    for w in range(M_workers):
        worker_seed = shard_seed if shard_mode == "clone" else shard_seed + w
        worker_shard_idx = 0 if shard_mode == "clone" else w

        # Load streaming split
        if dataset_subset:
            ds = load_dataset(dataset_name, dataset_subset, split="train", streaming=True)
        else:
            ds = load_dataset(dataset_name, split="train", streaming=True)

        # Worker sharding for streaming dataset
        if M_workers > 1 and shard_mode != "clone" and hasattr(ds, "shard"):
            try:
                ds = ds.shard(num_shards=M_workers, index=worker_shard_idx)
            except Exception:
                pass

        datasets.append(
            TokenStreamDataset(
                hf_dataset=ds,
                tokenizer_name=tokenizer_name,
                seq_len=seq_len,
                seed=worker_seed,
            )
        )

    return datasets


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def make_dataloader(
    dataset: IterableDataset,
    batch_size: int,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader from a worker dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,
    )


# ---------------------------------------------------------------------------
# Batch unpacking helper
# ---------------------------------------------------------------------------

def unpack_batch(batch: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    """
    Given a batch of shape (B, seq_len+1), return:
      input_ids  : (B, seq_len)   — tokens 0..T-1
      targets    : (B, seq_len)   — tokens 1..T   (next-token labels)
    """
    batch = batch.to(device, non_blocking=True)
    return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


# ---------------------------------------------------------------------------
# Pre-tokenized memmap corpus (used for all real-data cluster runs)
# ---------------------------------------------------------------------------

_TOKEN_CACHE: dict = {}


def _load_tokens(path: str):
    """
    Read the whole token file into RAM once per process (shared by all workers).
    Random 0.5-2 KB reads straight from Lustre cost ~ms each and starved the GPU
    (15k vs 60k+ tok/s); one sequential read of the 4.3 GB file takes seconds.
    """
    import numpy as np
    if path not in _TOKEN_CACHE:
        _TOKEN_CACHE[path] = np.fromfile(path, dtype=np.uint16)
    return _TOKEN_CACHE[path]


class MemmapBatcher:
    """
    Deterministic, resumable batch source over a flat uint16 token file
    produced by scripts/prepare_data.py.

    The file is cut into non-overlapping windows of (seq_len + 1) tokens.
    A seeded permutation of the window indices defines the global order;
    worker `w` of `M` reads windows perm[w::M] ("iid" shards, disjoint) or
    all of perm ("clone" — identical stream on every worker).

    State = number of windows consumed, so a checkpoint restores the exact
    data position (no repeated or skipped batches after resume).
    """

    def __init__(self, path: str | Path, seq_len: int, batch_size: int,
                 worker_idx: int = 0, n_workers: int = 1, shard_mode: str = "iid",
                 seed: int = 42, shuffle: bool = True) -> None:
        import numpy as np
        self.path       = str(path)
        self.seq_len    = seq_len
        self.batch_size = batch_size
        self._data      = _load_tokens(self.path)
        n_windows       = len(self._data) // (seq_len + 1)
        # iid    : one seeded permutation, worker w takes every M-th window (disjoint shards)
        # shuffle: every worker gets its OWN permutation of the whole corpus (overlap allowed)
        # clone  : every worker reads the identical stream
        # skew   : caller passes a per-worker file; each worker reads all of it
        perm_seed = seed + 1000 * worker_idx if shard_mode == "shuffle" else seed
        if shuffle:
            order = np.random.default_rng(perm_seed).permutation(n_windows)
        else:
            order = np.arange(n_windows)
        if shard_mode == "iid" and n_workers > 1:
            order = order[worker_idx::n_workers]
        self._order = order
        self.pos    = 0          # windows consumed
        self.epoch  = 0
        if len(self._order) < batch_size:
            raise ValueError(f"{self.path}: only {len(self._order)} windows for this shard")

    def __len__(self) -> int:
        return len(self._order)

    def __iter__(self):
        return self

    def __next__(self) -> Tensor:
        import numpy as np
        if self.pos + self.batch_size > len(self._order):
            # Wrap around (only happens if token budget exceeds shard size)
            self.pos = 0
            self.epoch += 1
        idx = np.sort(self._order[self.pos:self.pos + self.batch_size])
        self.pos += self.batch_size
        L = self.seq_len + 1
        arr = np.stack([self._data[i * L:(i + 1) * L] for i in idx]).astype(np.int64)
        out = torch.from_numpy(arr)
        return out.pin_memory() if torch.cuda.is_available() else out

    def state_dict(self) -> dict:
        return {"pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, sd: dict) -> None:
        self.pos, self.epoch = int(sd["pos"]), int(sd["epoch"])


class FixedEvalSet:
    """Re-iterable, fixed validation set: every evaluation sees the same tokens."""

    def __init__(self, path: str | Path, seq_len: int, batch_size: int, n_tokens: int) -> None:
        self._b = MemmapBatcher(path, seq_len, batch_size, shuffle=False)
        L = seq_len
        self.n_batches = max(1, min(len(self._b) // batch_size, -(-n_tokens // (batch_size * L))))

    def __iter__(self):
        self._b.pos = 0
        for _ in range(self.n_batches):
            yield next(self._b)
