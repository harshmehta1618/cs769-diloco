"""
Zero-shot downstream evaluation (HellaSwag val, PIQA val, ARC-Easy test) of a finished run.

Same prompt formats and metrics as lm-evaluation-harness:
  acc      = argmax of summed continuation log-likelihood
  acc_norm = argmax of log-likelihood / continuation length in bytes
Data are pre-downloaded parquet files in data/downstream/ (compute nodes are offline).

  python scripts/eval_downstream.py runs/<run> [runs/<run2> ...]   -> runs/<run>/downstream.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.train import build_model_from_cfg          # noqa: E402
from src.utils.config import load_config                # noqa: E402

D = ROOT / "data" / "downstream"


def _hs_pre(t: str) -> str:
    import re
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def tasks():
    hs = pd.read_parquet(D / "hellaswag_val.parquet")
    for r in hs.itertuples():
        ctx = r.ctx_a + " " + r.ctx_b.capitalize()
        yield "hellaswag", _hs_pre(r.activity_label + ": " + ctx), [" " + _hs_pre(e) for e in r.endings], int(r.label)
    pq_ = pd.read_parquet(D / "piqa_val.parquet")
    for r in pq_.itertuples():
        yield "piqa", f"Question: {r.goal}\nAnswer:", [" " + r.sol1, " " + r.sol2], int(r.label)
    arc = pd.read_parquet(D / "arc_easy_test.parquet")
    for r in arc.itertuples():
        labels = list(r.choices["label"])
        key = r.answerKey
        yield "arc_easy", f"Question: {r.question}\nAnswer:", [" " + t for t in r.choices["text"]], labels.index(key)


@torch.no_grad()
def score(model, tok, ctx: str, conts: list[str], device, max_len: int) -> list[float]:
    c_ids = tok.encode(ctx)
    seqs, spans = [], []
    for c in conts:
        x_ids = tok.encode(c)
        ids = (c_ids + x_ids)[-(max_len + 1):]
        seqs.append(ids); spans.append(len(x_ids))
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), tok.eos_token_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s)
    inp = inp.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, _ = model(inp[:, :-1])
    logp = F.log_softmax(logits.float(), -1)
    out = []
    for i, s in enumerate(seqs):
        n = spans[i]; end = len(s) - 1
        tgt = inp[i, end - n + 1: end + 1]
        out.append(logp[i, end - n: end].gather(-1, tgt[:, None]).sum().item())
    return out


def evaluate(run_dir: Path, device) -> dict:
    from transformers import AutoTokenizer
    cfg = load_config(run_dir / "config.yaml")
    model = build_model_from_cfg(cfg)
    model.load_state_dict(torch.load(run_dir / "final_model.pt", map_location="cpu"))
    model.to(device).eval()
    tok = AutoTokenizer.from_pretrained("gpt2")
    max_len = model.cfg.seq_len
    res: dict = {}
    for name, ctx, conts, label in tasks():
        ll = score(model, tok, ctx, conts, device, max_len)
        nb = [len(c.encode()) for c in conts]
        r = res.setdefault(name, {"n": 0, "acc": 0, "acc_norm": 0})
        r["n"] += 1
        r["acc"] += int(max(range(len(ll)), key=lambda i: ll[i]) == label)
        r["acc_norm"] += int(max(range(len(ll)), key=lambda i: ll[i] / nb[i]) == label)
    out = {k: {"n": v["n"], "acc": v["acc"] / v["n"], "acc_norm": v["acc_norm"] / v["n"]} for k, v in res.items()}
    json.dump(out, open(run_dir / "downstream.json", "w"), indent=2)
    return out


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for rd in sys.argv[1:]:
        rd = Path(rd)
        if (rd / "downstream.json").exists() or not (rd / "final_model.pt").exists():
            continue
        print(rd.name, evaluate(rd, dev), flush=True)
