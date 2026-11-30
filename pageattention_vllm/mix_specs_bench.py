import asyncio
import statistics
import time
from dataclasses import dataclass

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from sequence import SamplingParams, Sequence
from bench import submit_bench


class PerRowLengthCriteria(StoppingCriteria):
    """让静态 HF batch 中的每一行生成到自己指定的长度。"""

    def __init__(self, padded_prompt_len, target_lens):
        self.padded_prompt_len = padded_prompt_len
        self.target_lens = torch.tensor(target_lens, dtype=torch.long)

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids.shape[1] - self.padded_prompt_len
        targets = self.target_lens.to(input_ids.device)
        return generated >= targets


class HFStepTimer(StoppingCriteria):
    """在 HF 每生成一个 token 后记录一个时间戳。"""

    def __init__(self):
        self.times = []

    def __call__(self, input_ids, scores, **kwargs):
        torch.cuda.synchronize()
        self.times.append(time.perf_counter())
        return torch.zeros(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )


@dataclass(frozen=True)
class Request:
    """一份不可变的请求描述，避免多轮测量复用已经被修改的 Sequence。"""

    prompt_ids: tuple
    out_tokens: int
    spec_name: str = ""

    @property
    def prompt_tokens(self):
        return len(self.prompt_ids)


def make_ids(n_tokens, seed):
    """固定长度 token 序列，不套 chat template，长度完全可控。"""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, 30000, (n_tokens,), generator=g).tolist()


def specs_to_requests(specs):
    """把 Spec 展开成固定 trace。两边使用完全相同的 prompt 和输出预算。"""
    requests = []
    for spec_index, spec in enumerate(specs):
        for i in range(spec.B):
            ids = make_ids(spec.prompt_tokens, seed=spec_index * 100000 + i)
            requests.append(Request(tuple(ids), spec.out_tokens, spec.name))
    expected = sum(r.out_tokens for r in requests)
    return requests, expected


def new_sequence(request):
    sp = SamplingParams(
        temperature=0.0,
        ignore_eos=True,
        max_new_tokens=request.out_tokens,
        max_input_tokens=request.prompt_tokens,
    )
    return Sequence(tokens=list(request.prompt_ids), sp=sp)


def request_meta(requests):
    return [
        {
            "spec": r.spec_name,
            "prompt_tokens": r.prompt_tokens,
            "out_tokens": r.out_tokens,
        }
        for r in requests
    ]


def pct(xs, p):
    """nearest-rank 分位数。调用方负责处理空列表。"""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def valid_rec(rec):
    return rec is not None and rec[0] is not None


def fmt_seconds(seconds, digits=1):
    if seconds is None:
        return f"{'-':>11}"
    return f"{seconds * 1e3:>11.{digits}f}"


def _summarize_runs(results, title):
    """汇总 list[run]，每个 run 对应一轮完整 trace。

    run["recs"] 是 [(ttft, tpot), ...]，run["requests"] 与之一一对应。
    这样 mini-vLLM 和 HF 都按"每个请求一行"输出，而不等长请求的 TPOT
    不会被其他长请求的尾部污染。
    """
    print("\n" + "=" * 96)
    print(f"{title}\n")
    print(f"{'n':>4}{'req':>5}"
          f"{'TTFT p50':>11}{'TTFT p90':>11}"
          f"{'TPOT p50':>11}{'TPOT p90':>11}{'tok/s':>9}")
    print("-" * 96)

    runs = list(results)
    flat = [rec for run in runs for rec in run["recs"] if valid_rec(rec)]
    ttft = [rec[0] for rec in flat]
    tpot = [rec[1] for rec in flat if rec[1] is not None]

    produced = sum(run["tokens"] for run in runs)
    expected = sum(run["expected"] for run in runs)
    wall = sum(run["wall"] for run in runs)
    stuck = sum(run.get("stuck", 0) for run in runs)
    throughput = produced / wall if wall else 0.0

    if produced != expected or stuck:
        print(f"  ! 有效输出 {produced}/{expected} 个 token，未跑完序列数 {stuck}")

    print(f"{len(runs):>4}{len(flat):>5}"
          f"{fmt_seconds(pct(ttft, .5) if ttft else None)}"
          f"{fmt_seconds(pct(ttft, .9) if ttft else None)}"
          f"{fmt_seconds(pct(tpot, .5) if tpot else None, 2)}"
          f"{fmt_seconds(pct(tpot, .9) if tpot else None, 2)}"
          f"{throughput:>9.0f}")

    rows = []
    for repeat, run in enumerate(runs):
        metas = run.get("requests", [])
        for req_index, rec in enumerate(run["recs"]):
            if not valid_rec(rec):
                continue
            meta = metas[req_index] if req_index < len(metas) else {}
            rows.append({
                "engine": title,
                "repeat": repeat,
                "req": req_index,
                "spec": meta.get("spec", ""),
                "prompt_tokens": meta.get("prompt_tokens"),
                "out_tokens": meta.get("out_tokens"),
                "ttft_ms": rec[0] * 1e3,
                "tpot_ms": None if rec[1] is None else rec[1] * 1e3,
                "wall_ms": run["wall"] * 1e3,
            })

    print("-" * 96)
    print("TTFT 从提交/到达算起；TPOT 只统计该请求自己活跃的 decode 区间。")
    print("吞吐 = 有效输出 token / 总墙钟时间；padding 不计入有效输出。")
    return rows


def summarize(results):
    return _summarize_runs(results, "mini-vLLM")


def hf_summarize(results):
    return _summarize_runs(results, "HF generate")


async def run_spec(eng, requests, expected):
    """让 mini-vLLM 跑完一整份 trace。"""
    assert not eng.scheduler.running and not eng.scheduler.waiting, "上一组没跑完"
    eng.scheduler.finished_and_cached.clear()
    eng.scheduler.rejected.clear()
    eng.cache.reset()

    # 每轮重新创建 Sequence，不能复用上一轮已经追加了输出的对象
    seqs = [new_sequence(r) for r in requests]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in seqs:
        submit_bench(eng, s)
        assert s.done is not None

    await asyncio.gather(*(s.done.wait() for s in seqs))
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    stuck = list(eng.scheduler.running) + list(eng.scheduler.waiting)
    for s in stuck:
        if s.seq_id in eng.cache.tables:
            eng.cache.free_seq(s.seq_id)
    eng.scheduler.running.clear()
    eng.scheduler.waiting.clear()

    recs = []
    for s, request in zip(seqs, requests):
        ok = len(s.times) == request.out_tokens + 1
        recs.append((s.TTFT, s.TPOT) if ok else None)

    produced = sum(max(0, len(s.times) - 1) for s in seqs)
    return {
        "wall": wall,
        "recs": recs,
        "tokens": produced,
        "expected": expected,
        "stuck": len(stuck),
        "requests": request_meta(requests),
    }


@torch.no_grad()
def hf_generate_timed(eng, requests, submit_t=None):
    """跑一个静态 HF batch，并返回每一行自己的 TTFT/TPOT。

    submit_t 是整份 trace 的提交时刻。后续静态 batch 的请求会因此把
    等待前一批的时间也计入 TTFT；TPOT 仍只算自己活跃的 decode 区间。
    """
    model = eng.model
    target_lens = [r.out_tokens for r in requests]
    prompt_lens = [r.prompt_tokens for r in requests]
    max_prompt = max(prompt_lens)
    max_new_tokens = max(target_lens)

    pad_id = eng.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eng.tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    # decoder-only 的批处理生成使用左 padding，保证每行最后一个位置都是
    # 自己真实的 prompt token；mask 告诉模型左侧哪些是 padding。
    input_ids = torch.full(
        (len(requests), max_prompt), pad_id,
        dtype=torch.long, device=eng.cfg.device,
    )
    attention_mask = torch.zeros(
        (len(requests), max_prompt),
        dtype=torch.long, device=eng.cfg.device,
    )
    for i, request in enumerate(requests):
        n = request.prompt_tokens
        input_ids[i, -n:] = torch.tensor(
            request.prompt_ids, dtype=torch.long, device=eng.cfg.device
        )
        attention_mask[i, -n:] = 1

    length_criteria = PerRowLengthCriteria(max_prompt, target_lens)
    timer = HFStepTimer()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if submit_t is None:
        submit_t = t0

    model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        use_cache=True,
        # 长度完全由 PerRowLengthCriteria 控制，避免 EOS 提前结束
        eos_token_id=-1,
        pad_token_id=pad_id,
        stopping_criteria=StoppingCriteriaList([length_criteria, timer]),
    )

    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    assert len(timer.times) == max_new_tokens, (
        f"实际记录了 {len(timer.times)} 步，预期 {max_new_tokens} 步"
    )

    recs = []
    for n in target_lens:
        ttft = timer.times[0] - submit_t
        tpot = ((timer.times[n - 1] - timer.times[0]) / (n - 1)
                if n > 1 else None)
        recs.append((ttft, tpot))

    return {
        "wall": wall,
        "recs": recs,
        "tokens": sum(target_lens),
        "expected": sum(target_lens),
        "stuck": 0,
        "requests": request_meta(requests),
        "step_times": timer.times,
    }


def run_hf_trace(eng, requests):
    """按 max_seq 分批顺序跑完整份 trace，模拟静态批处理不能补位。"""
    batch_size = eng.cfg.max_seq
    trace_t0 = time.perf_counter()
    recs, metas = [], []
    produced = 0

    for start in range(0, len(requests), batch_size):
        batch = requests[start:start + batch_size]
        result = hf_generate_timed(eng, batch, submit_t=trace_t0)
        recs.extend(result["recs"])
        metas.extend(result["requests"])
        produced += result["tokens"]

    return {
        "wall": time.perf_counter() - trace_t0,
        "recs": recs,
        "tokens": produced,
        "expected": sum(r.out_tokens for r in requests),
        "stuck": 0,
        "requests": metas,
    }


async def warmup(eng, requests, expected, min_rounds=3, max_rounds=6, tol=0.10):
    hist = []
    for i in range(max_rounds):
        result = await run_spec(eng, requests, expected)
        ttfts = [x[0] for x in result["recs"] if valid_rec(x)]
        if not ttfts:
            raise RuntimeError("warmup 没有一个请求跑完")
        value = statistics.median(ttfts)
        hist.append(value)
        print(f"    warmup#{i + 1} wall {result['wall'] * 1e3:8.1f} ms   "
              f"TTFT p50 {value * 1e3:7.1f} ms")
        if (len(hist) >= 2 and i + 1 >= min_rounds
                and abs(hist[-1] - hist[-2]) / hist[-2] < tol):
            print(f"    -> 预热完成（{i + 1} 轮后 TTFT 稳定）")
            return
    print(f"    ! {max_rounds} 轮后 TTFT 仍在变，结果可能受升频或抢占影响")


async def bench(eng, requests, expected, warmup_rounds, repeats):
    serve_task = asyncio.create_task(eng.serve())
    try:
        await warmup(eng, requests, expected, min_rounds=warmup_rounds)
        results = []
        # 混合 trace 的顺序固定，不能每轮随机打乱，否则两边处理的就不是
        # 同一份请求轨迹，TTFT 也会失去可比性。
        for _ in range(repeats):
            results.append(await run_spec(eng, requests, expected))
        return results
    finally:
        serve_task.cancel()
        try:
            await serve_task
        except asyncio.CancelledError:
            pass


async def make_hf_batch(eng, requests, warmup_rounds, repeats):
    for _ in range(warmup_rounds):
        run_hf_trace(eng, requests)
    return [run_hf_trace(eng, requests) for _ in range(repeats)]


def capacity_warning(cfg, requests):
    for request in requests:
        need = -(-(request.prompt_tokens + request.out_tokens) // cfg.block_size)
        if need > cfg.num_blocks:
            print(f"  ! 单个请求约需 {need} 块 > num_blocks={cfg.num_blocks}")


async def run_mixspecs(eng, specs, warmup_rounds, repeats):
    requests, expected = specs_to_requests(specs)
    capacity_warning(eng.cfg, requests)
    my_results = await bench(eng, requests, expected, warmup_rounds, repeats)
    hf_results = await make_hf_batch(eng, requests, warmup_rounds, repeats)
    my_rows = summarize(my_results)
    hf_rows = hf_summarize(hf_results)
    return my_rows, hf_rows
