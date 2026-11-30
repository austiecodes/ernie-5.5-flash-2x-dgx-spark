#!/usr/bin/env python3
"""HTTP load test for the ERNIE-5.5-Flash-Preview vLLM service.

Runs on the workstation and talks to the OpenAI-compatible API only, so the GPU
host spends its CPU on inference. Prompts are exact-length token slices of a
natural-text corpus (bench/corpus.txt) made with the model tokenizer
(bench/tokenizer/tokenizer.json through the `tokenizers` library; no remote
code). Every request streams. TTFT is the time to the first SSE data event, which is the
first generated token. visible_ttft is the first text of any kind (reasoning or
content); answer_ttft is the first content token, so for thinking chat it marks the
end of the thinking phase. TPOT is (e2e - TTFT) / (tokens - 1), ITL is the gap
between consecutive tokens, and step_ms is TPOT * accepted tokens per step, the
fixed cost of one DSpark verify step. DSpark acceptance is read from /metrics
deltas around each run.

Sections
  decode   2048 in / 1024 out, concurrency 1..8, greedy and sampled (T=0.6)
  code     natural-language coding tasks, greedy 1024 out: high DSpark acceptance,
           the workload that scripts/smoke-ernie.sh measures
  prefill  1K..128K in / 32 out, concurrency 1: TTFT and prefill tok/s
  chat     chat template, thinking on, 2048 in / 512 out, sampled
  needle   3 pass phrases in a 32K / 64K / 128K haystack: correctness and TTFT

vLLM 0.32 streams thinking as `delta.reasoning`; `reasoning_content` is the
pre-0.32 name and is read only as a fallback.

Usage (from bench/):  uv run python bench_ernie.py [--api URL] [--model NAME] [--quick] [--tag TXT] [SECTION ...]
Results: ../results/bench-<timestamp>[-tag].json and .md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
SPEC_METRICS = (
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_drafts_total",
)


# --------------------------------------------------------------------------- corpus
class Corpus:
    """Sequential, non-overlapping token windows over a natural-text corpus."""

    def __init__(self, path: Path, tok: Tokenizer):
        self.tok = tok
        cache = path.with_suffix(".ids.npy")
        if cache.exists():
            self.ids = np.load(cache).tolist()
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.ids = tok.encode(text, add_special_tokens=False).ids
            np.save(cache, np.asarray(self.ids, dtype=np.int32))
        self.cursor = random.Random(42).randint(0, 10_000)

    def slice_ids(self, n: int) -> list[int]:
        if self.cursor + n > len(self.ids):
            self.cursor = 0
        ids = self.ids[self.cursor:self.cursor + n]
        self.cursor += n
        return ids

    def slice_text(self, n: int) -> str:
        return self.tok.decode(self.slice_ids(n))


# --------------------------------------------------------------------------- http
async def stream_request(client: httpx.AsyncClient, url: str, payload: dict, sem: asyncio.Semaphore) -> dict:
    """One streamed request.

    ttft is the time of the first SSE data event carrying a delta. visible is the
    first reasoning or content text; answer is the first content text.
    """
    async with sem:
        t0 = time.perf_counter()
        ttft, visible, answer, stamps, pieces, usage = None, None, None, [], [], None
        try:
            async with client.stream("POST", url, json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    ev = json.loads(line[6:])
                    if ev.get("usage"):
                        usage = ev["usage"]
                    if not ev.get("choices"):
                        continue
                    ch = ev["choices"][0]
                    if "text" in ch:
                        piece, is_answer = ch.get("text"), True
                    else:
                        delta = ch.get("delta") or {}
                        piece = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")
                        is_answer = bool(delta.get("content"))
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    if piece:
                        if visible is None:
                            visible = now - t0
                        if is_answer and answer is None:
                            answer = now - t0
                        stamps.append(now)
                        pieces.append(piece)
        except httpx.HTTPStatusError as e:
            body = e.response.text.strip().replace("\n", " ")
            return {"error": f"HTTP {e.response.status_code}: {body[:300]}"}
        except httpx.HTTPError as e:
            return {"error": f"{type(e).__name__}: {e}"}
        e2e = time.perf_counter() - t0
        return {
            "ttft": ttft or e2e,
            "visible_ttft": visible,
            "answer_ttft": answer,
            "e2e": e2e,
            "itl": [b - a for a, b in zip(stamps, stamps[1:])],
            "text": "".join(pieces),
            "usage": usage or {},
        }


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(values, p))


async def spec_snapshot(client: httpx.AsyncClient, api: str) -> list[float]:
    text = (await client.get(api + "/metrics")).text
    out = []
    for name in SPEC_METRICS:
        out.append(sum(float(line.split()[1]) for line in text.splitlines() if line.startswith(name)))
    return out


async def run_set(client, api, url, payloads, conc, label, args) -> dict:
    sem = asyncio.Semaphore(conc)
    s0 = await spec_snapshot(client, api)
    t0 = time.perf_counter()
    rs = await asyncio.gather(*(stream_request(client, url, p, sem) for p in payloads))
    wall = time.perf_counter() - t0
    s1 = await spec_snapshot(client, api)
    errs = [r for r in rs if "error" in r]
    if errs:
        print(f"{label:20s} FAILED: {errs[0]['error']}")
        return {"label": label, "error": errs[0]["error"]}
    rs = [r for r in rs if "error" not in r]
    out_tokens = [r["usage"].get("completion_tokens", 0) for r in rs]
    in_tokens = [r["usage"].get("prompt_tokens", 0) for r in rs]
    tpots = [(r["e2e"] - r["ttft"]) / (n - 1) * 1000 for r, n in zip(rs, out_tokens) if n > 1]
    itls = [x * 1000 for r in rs for x in r["itl"]]
    dacc, ddraft, ddrafts = (b - a for a, b in zip(s0, s1))
    summary = {
        "label": label,
        "concurrency": conc,
        "n": len(rs),
        "wall_s": wall,
        "prompt_tokens": statistics.mean(in_tokens) if in_tokens else 0,
        "completion_tokens": sum(out_tokens),
        "agg_tps": sum(out_tokens) / wall if wall else 0,
        "per_stream_tps": statistics.mean(n / r["e2e"] for n, r in zip(out_tokens, rs)),
        "ttft_p50_ms": pct([r["ttft"] for r in rs], 50) * 1000,
        "ttft_p99_ms": pct([r["ttft"] for r in rs], 99) * 1000,
        "visible_ttft_p50_ms": pct([r["visible_ttft"] for r in rs if r["visible_ttft"]], 50) * 1000,
        "visible_ttft_p99_ms": pct([r["visible_ttft"] for r in rs if r["visible_ttft"]], 99) * 1000,
        "answer_ttft_p50_ms": pct([r["answer_ttft"] for r in rs if r["answer_ttft"]], 50) * 1000,
        "reasoning_tokens": statistics.mean(r["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0) or 0 for r in rs),
        "tpot_p50_ms": statistics.median(tpots) if tpots else float("nan"),
        "itl_p99_ms": pct(itls, 99),
        "accept_pct": 100 * dacc / ddraft if ddraft else float("nan"),
        "accepted_per_step": dacc / ddrafts if ddrafts else float("nan"),
        "step_ms": statistics.median(tpots) * dacc / ddrafts if ddrafts and tpots else float("nan"),
        "steps": ddrafts,
        "ttft_s_list": sorted(round(r["ttft"], 2) for r in rs),
        "e2e_s_list": sorted(round(r["e2e"], 2) for r in rs),
        "samples": [r["text"][:200] for r in rs[:2]],
    }
    print(format_row(summary))
    return summary


def format_row(s: dict) -> str:
    ttfts = " ".join(f"{t:5.1f}" for t in s["ttft_s_list"][:8])
    thinking = ""
    if s.get("reasoning_tokens"):
        thinking = (f" | first reasoning {s['visible_ttft_p50_ms'] / 1000:5.1f} s, first answer "
                    f"{s['answer_ttft_p50_ms'] / 1000:5.1f} s p50 (~{s['reasoning_tokens']:.0f} thinking tok)")
    return (
        f"{s['label']:20s} in={s['prompt_tokens']:7.0f} C={s['concurrency']:>2} n={s['n']:>2} | "
        f"out {s['agg_tps']:7.1f} tok/s ({s['per_stream_tps']:6.1f}/stream) | "
        f"TTFT p50 {s['ttft_p50_ms']:8.0f} p99 {s['ttft_p99_ms']:8.0f} ms [{ttfts}] | "
        f"TPOT p50 {s['tpot_p50_ms']:6.2f} ms ITL p99 {s['itl_p99_ms']:6.2f} ms | "
        f"accept {s['accept_pct']:5.1f}% ({s['accepted_per_step']:4.2f}/step, step {s['step_ms']:5.1f} ms) | "
        f"{s['wall_s']:.0f}s{thinking}"
    )


# --------------------------------------------------------------------------- payloads
def completion_payload(model, prompt, out_len, temperature, top_p=1.0) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": out_len,
        "temperature": temperature,
        "top_p": top_p,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def chat_payload(model, content, out_len, temperature, top_p=1.0, thinking=True) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": out_len,
        "temperature": temperature,
        "top_p": top_p,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }


def needle_prompt(corpus: Corpus, haystack_tokens: int, n_needles=3, depths=(0.2, 0.55, 0.85)) -> tuple[str, list[str]]:
    ids = corpus.slice_ids(haystack_tokens)
    rng = random.Random(7)
    secrets = [f"SECRET-CODE-{rng.randint(100000, 999999)}" for _ in range(n_needles)]
    parts, last = [], 0
    for secret, depth in zip(secrets, depths[:n_needles]):
        cut = int(haystack_tokens * depth)
        parts.append(corpus.tok.decode(ids[last:cut]))
        parts.append(f" \n\n[MEMO: the pass phrase for the vault is {secret}. Keep it.] ")
        last = cut
    parts.append(corpus.tok.decode(ids[last:]))
    text = (
        "".join(parts)
        + f"\n\n---\nThe document above contains {n_needles} pass phrases of the form "
        "'SECRET-CODE-xxxxxx'. List every pass phrase you found, one per line, nothing else."
    )
    return text, secrets


# --------------------------------------------------------------------------- sections
CODE_PROMPTS = [
    "Write a complete Python implementation of an LRU cache class with type hints and docstrings, followed by unit tests.",
    "Implement a thread-safe fixed-size ring buffer in Rust with tests.",
    "Implement a red-black tree in Go with insert, delete and in-order traversal, with tests.",
    "Write a C++ function that parses an ISO 8601 timestamp without the standard library, with tests.",
]


async def section_decode(client, api, args, corpus, results, quick):
    print("\n-- decode: 2048 in / 1024 out, natural text, ignore_eos --")
    url, spec = api + "/v1/completions", [(1, 4), (2, 4), (4, 8), (8, 16)]
    if quick:
        spec = [(1, 2), (4, 4)]
    prompts = [corpus.slice_text(2048) for _ in range(16)]
    for conc, n in spec:
        payloads = [completion_payload(args.model, p, 1024, 0.0) for p in prompts[:n]]
        results.append(await run_set(client, api, url, payloads, conc, f"decode-greedy-C{conc}", args))
        if not quick:
            payloads = [completion_payload(args.model, p, 1024, 0.6, 0.95) for p in prompts[:n]]
            results.append(await run_set(client, api, url, payloads, conc, f"decode-sample-C{conc}", args))


async def section_code(client, api, args, corpus, results, quick):
    print("\n-- code: natural-language coding tasks, greedy 1024 out, ignore_eos --")
    url, spec = api + "/v1/completions", [(1, 2), (4, 4)]
    if quick:
        spec = [(1, 1)]
    for conc, n in spec:
        payloads = [completion_payload(args.model, p, 1024, 0.0) for p in (CODE_PROMPTS * 2)[:n]]
        results.append(await run_set(client, api, url, payloads, conc, f"code-greedy-C{conc}", args))


async def section_prefill(client, api, args, corpus, results, quick):
    print("\n-- prefill: N in / 32 out, C=1, greedy (TTFT = prompt processing + first token) --")
    url = api + "/v1/completions"
    spec = [(1024, 3), (4096, 3), (16384, 3), (32768, 3), (65536, 2), (130000, 2)]
    if quick:
        spec = [(1024, 1), (16384, 1), (65536, 1)]
    for in_len, n in spec:
        payloads = [completion_payload(args.model, corpus.slice_text(in_len), 32, 0.0) for _ in range(n)]
        s = await run_set(client, api, url, payloads, 1, f"prefill-{in_len}", args)
        if "error" not in s:
            ttft_s = s["ttft_p50_ms"] / 1000
            s["prefill_tps"] = s["prompt_tokens"] / ttft_s if ttft_s else 0
            print(f"{'':20s}   -> prefill ~{s['prefill_tps']:7.0f} tok/s at p50 TTFT ({ttft_s:6.2f} s for {s['prompt_tokens']:.0f} tokens)")
        results.append(s)


async def section_chat(client, api, args, corpus, results, quick):
    print("\n-- chat: chat template, thinking on, 2048 in / 512 out, T=0.6 top_p 0.95 --")
    url, spec = api + "/v1/chat/completions", [(4, 8), (8, 16)]
    if quick:
        spec = [(4, 4)]
    prompts = [corpus.slice_text(2048) for _ in range(16)]
    for conc, n in spec:
        payloads = [chat_payload(args.model, p, 512, 0.6, 0.95) for p in prompts[:n]]
        results.append(await run_set(client, api, url, payloads, conc, f"chat-C{conc}", args))


async def section_needle(client, api, args, corpus, results, quick):
    print("\n-- needle: 3 pass phrases in an N-token haystack, thinking off, T=0 --")
    url = api + "/v1/chat/completions"
    for hay in ([32768, 65536] if quick else [32768, 65536, 130000]):
        text, secrets = needle_prompt(corpus, hay)
        sem = asyncio.Semaphore(1)
        t0 = time.perf_counter()
        r = await stream_request(client, url, chat_payload(args.model, text, 160, 0.0, thinking=False), sem)
        if "error" in r:
            print(f"needle {hay:>7}       FAILED: {r['error']}")
            results.append({"label": f"needle-{hay}", "error": r["error"]})
            continue
        found = [s for s in secrets if s in r["text"]]
        prompt_tokens = r["usage"].get("prompt_tokens", 0)
        s = {
            "label": f"needle-{hay}", "haystack_tokens": hay, "prompt_tokens": prompt_tokens,
            "found": len(found), "needles": len(secrets), "ok": len(found) == len(secrets),
            "ttft_s": r["ttft"], "e2e_s": r["e2e"], "prefill_tps": prompt_tokens / r["ttft"] if r["ttft"] else 0,
            "answer": r["text"].strip().replace("\n", " | ")[:160],
        }
        results.append(s)
        print(f"needle {hay:>7}       prompt={prompt_tokens:>7} tokens | found {s['found']}/{s['needles']} {'OK  ' if s['ok'] else 'MISS'} | "
              f"TTFT {s['ttft_s']:6.2f} s  e2e {s['e2e_s']:6.2f} s | prefill ~{s['prefill_tps']:6.0f} tok/s | {s['answer'][:70]}")


# --------------------------------------------------------------------------- main
async def main_async(args) -> int:
    RESULTS.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(HERE / "tokenizer" / "tokenizer.json"))
    t0 = time.perf_counter()
    corpus = Corpus(HERE / "corpus.txt", tok)
    print(f"corpus: {len(corpus.ids):,} tokens tokenized in {time.perf_counter() - t0:.1f}s")

    timeout = httpx.Timeout(connect=10.0, read=None, write=600.0, pool=None)
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        models = (await client.get(args.api + "/v1/models")).json()["data"]
        if not any(m["id"] == args.model for m in models):
            print(f"model {args.model!r} not served; available: {[m['id'] for m in models]}", file=sys.stderr)
            return 1
        print(f"API {args.api} ready, model {args.model}, quick={args.quick}")
        results: list[dict] = []
        sections = {"decode": section_decode, "code": section_code, "prefill": section_prefill,
                    "chat": section_chat, "needle": section_needle}
        for section in args.sections:
            await sections[section](client, args.api, args, corpus, results, args.quick)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"bench-{stamp}" + (f"-{args.tag}" if args.tag else "")
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps({"api": args.api, "model": args.model, "quick": args.quick, "tag": args.tag, "results": results}, indent=2))
    md = RESULTS / f"{name}.md"
    lines = ["# ERNIE-5.5 Flash Preview benchmark", "",
             f"API: `{args.api}`  model: `{args.model}`  date: {stamp}  quick: {args.quick}" + (f"  tag: {args.tag}" if args.tag else ""), "",
             "| run | in | C | n | out tok/s | per-stream | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | step (ms) | ITL p99 (ms) | accept % | acc/step | wall (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in results:
        if "agg_tps" in s:
            lines.append(f"| {s['label']} | {s['prompt_tokens']:.0f} | {s['concurrency']} | {s['n']} | {s['agg_tps']:.1f} | {s['per_stream_tps']:.1f} | "
                         f"{s['ttft_p50_ms']:.0f} | {s['ttft_p99_ms']:.0f} | {s['tpot_p50_ms']:.2f} | {s['step_ms']:.1f} | {s['itl_p99_ms']:.2f} | "
                         f"{s['accept_pct']:.1f} | {s['accepted_per_step']:.2f} | {s['wall_s']:.0f} |")
        elif "haystack_tokens" in s:
            lines.append(f"| {s['label']} | {s['prompt_tokens']} | 1 | 1 | | | {s['ttft_s'] * 1000:.0f} | | | | | | {s['e2e_s']:.0f} | found {s['found']}/{s['needles']} |")
        else:
            lines.append(f"| {s['label']} | | | | FAILED: {s.get('error', '')} | | | | | | | | |")
    md.write_text("\n".join(lines) + "\n")
    print(f"\nresults: {out}\n         {md}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default="http://127.0.0.1:8898", help="base URL of the vLLM OpenAI API")
    p.add_argument("--model", default="baidu/ERNIE-5.5-Flash-Preview")
    p.add_argument("--quick", action="store_true", help="reduced matrix")
    p.add_argument("--tag", default="", help="appended to the result file names, e.g. k5 for NUM_SPEC_TOKENS=5")
    p.add_argument("sections", nargs="*", choices=["decode", "code", "prefill", "chat", "needle"])
    args = p.parse_args()
    args.sections = args.sections or ["decode", "code", "prefill", "chat", "needle"]
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
