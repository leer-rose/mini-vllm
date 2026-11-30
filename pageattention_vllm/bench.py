import asyncio
import random
import statistics #统计计算模块
import time
from dataclasses import dataclass

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from sequence import SamplingParams, Sequence
from cache_hashkey import DEFAULT_CACHE_SCOPE
from engine import Rejected


def submit_bench(eng, seq):
    """benchmark 使用当前的 submit 接口；非流式请求不需要 out 队列。"""
    try:
        eng.submit(seq, stream=False, cache_scope=DEFAULT_CACHE_SCOPE)
    except Rejected as exc:
        # submit 在校验失败时不会创建 done；给 benchmark 一个已完成的
        # 本地事件，让这一组可以汇总为失败记录而不是永久等待。
        seq.finished = True
        seq.finish_reason = "length"
        seq.error = exc.reason
        seq.done = asyncio.Event()
        seq.done.set()


#generate 在每生成一个 token 之后调用StoppingCriteria
#这样就可以自己实现一个StoppingCriteria子类来打点时间戳
class HFStepTimer(StoppingCriteria):
    def __init__(self):
        self.times = []

    def __call__(self, input_ids, scores, **kwargs):
        # generate 默认是异步发射 CUDA kernel 的；
        # 不同步的话，记到的可能只是 kernel 入队时间
        torch.cuda.synchronize()
        self.times.append(time.perf_counter())

        # 不主动停止，交给 max_new_tokens / min_new_tokens 控制长度
        #这个返回值是(batch,) 的 bool tensor，True 表示该样本停止生成
        #全 False → 没有任何样本要求停止
        return torch.zeros(
            input_ids.shape[0],
            dtype=torch.bool,
            device=input_ids.device,
        )

def make_ids(n_tokens, seed):
    """固定长度 token 序列。不套 chat template，长度才完全可控。

    随机 token 的语义是乱的，但计时只关心 shape 和 kernel；
    这也是吞吐压测里造定长 prompt 的标准做法。
    """
    g = torch.Generator().manual_seed(seed) #创建一个独立的随机数生成器，并用 seed 初始化。
    return torch.randint(1000, 30000, (n_tokens,), generator=g).tolist() #形状是n_tokens的一维张量然后转换为list


def pct(xs, p):
    """nearest-rank 分位数，够用且不引入依赖。"""
    xs = sorted(xs)
    #口径和标准 nearest-rank 差一位、还受浮点截断影响
    return xs[min(len(xs) - 1, int(p * len(xs)))]#边界保护，防止在p=1时超过边界


async def run_spec(eng, spec, seed):
    """跑一组固定条件，返回每条请求的 (TTFT, TPOT) 和整组墙钟时间还有输出总和。"""
    # 起点一致：页表 + 前缀哈希都清掉，避免上一组/上一轮命中缓存
    assert not eng.scheduler.running and not eng.scheduler.waiting, "上一组没跑完"
    eng.scheduler.finished_and_cached.clear()
    eng.scheduler.rejected.clear()
    eng.cache.reset()

    #根据specs的B来构造B个sequence，用来模拟B个请求并发
    seqs = []
    for i in range(spec.B):
        sp = SamplingParams(
            temperature=0.0,          # greedy：可复现，且走 argmax 这条 kernel 路径
            ignore_eos=True,          # 不让 EOS 提前截断，输出长度才是常量
            max_new_tokens=spec.out_tokens,
            # bench 直接构造 Sequence，不经过 Session 的输入校验；
            # 这里把本轮实际输入长度填入必填的 SamplingParams 元数据。
            max_input_tokens=spec.prompt_tokens,
        )
        seqs.append(Sequence(tokens=make_ids(spec.prompt_tokens, seed + i), sp=sp))

    # t0 在提交之前：TTFT 从"请求发出"算起，排队时间也属于它
    torch.cuda.synchronize()
    t0 = time.perf_counter()#时间墙的起始位置
    #加入引擎中，并显示保证完成信号是event
    for s in seqs:
        submit_bench(eng, s)
        assert s.done is not None

    # 当前 engine 由后台 serve() 持续驱动；每个 seq 完成或被拒绝时，
    # engine 会 set 对应的 done。这里只等待本组请求，不去停止整个引擎。
    await asyncio.gather(*(s.done.wait() for s in seqs))#将每个s.done打包成task
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0 #时间墙的终止位置

    # 块容量不够时 schedule() 可能提前 break，把没跑完的序列清出来
    stuck = list(eng.scheduler.running) + list(eng.scheduler.waiting)
    for s in stuck:
        if s.seq_id in eng.cache.tables:
            eng.cache.free_seq(s.seq_id)
    eng.scheduler.running.clear()
    eng.scheduler.waiting.clear()

    recs = []#里面存每一seq的TTFT和TPOT
    for s in seqs:
        ok = len(s.times) == spec.out_tokens + 1      # 提交 + 每个输出 token
        recs.append((s.TTFT, s.TPOT) if ok else None)

    produced = sum(max(0, len(s.times) - 1) for s in seqs)#全部的seq的输出总和
    return {
        "wall": wall,
        "recs": recs,
        "tokens": produced,
        "expected": spec.B * spec.out_tokens,
        "stuck": len(stuck),
    }

@torch.no_grad()
def hf_generate_timed(model, input_ids, attention_mask, out_tokens):
    timer = HFStepTimer()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=out_tokens,
        min_new_tokens=out_tokens,  # 防止 EOS 提前结束
        do_sample=False,            # 和你的 greedy 对齐
        repetition_penalty=1.0,
        use_cache=True,
        stopping_criteria=StoppingCriteriaList([timer]),#这是一个可调用对象列表
    )

    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    assert len(timer.times) == out_tokens, (
        f"实际记录了 {len(timer.times)} 步，预期 {out_tokens} 步"
    )

    ttft = timer.times[0] - t0
    tpot = (
        (timer.times[-1] - timer.times[0]) / (out_tokens - 1)
        if out_tokens > 1 else None
    )

    return {
        "wall": wall,
        "ttft": ttft,
        "tpot": tpot,
        "step_times": timer.times,
    }

async def warmup(eng, spec, min_rounds=3, max_rounds=6, tol=0.10):
    """每个条件单独预热。每个spec条件单独预热多轮

    为什么要按条件分开：B 变了 GEMM/attention 的 shape 就变了，prompt 长度
    决定 chunked prefill 切几片，采样参数决定走 argmax 还是 topk/sort。
    每种组合都是第一次调用，都有一遍 kernel 懒加载/autotune 的成本。

    为什么用 TTFT 的稳定性而不是固定次数：笔记本 GPU 负载上来才升频，
    "跑一次"既加载不完 kernel 也升不满时钟。连续两轮 TTFT 差异 < tol 才认为
    进入稳态；一直不稳就把结果标成可疑。
    """
    hist = []
    for i in range(max_rounds):
        r = await run_spec(eng, spec, seed=10_000 + i)
        ttfts = [x[0] for x in r["recs"] if x]
        if not ttfts:
            raise RuntimeError(f"{spec.name}: warmup 没有一个请求跑完")
        v = statistics.median(ttfts)#计算中位数
        hist.append(v)
        print(f"    warmup#{i + 1} {spec.name:<18} "
              f"wall {r['wall'] * 1e3:8.1f} ms   TTFT p50 {v * 1e3:7.1f} ms")
        if (len(hist) >= 2 and i + 1 >= min_rounds
                and abs(hist[-1] - hist[-2]) / hist[-2] < tol):
            print(f"    -> {spec.name} 预热完成（{i + 1} 轮后 TTFT 稳定）")
            return
    print(f"    ! {spec.name}: {max_rounds} 轮后 TTFT 仍在变，"
          f"可能还在升频或被其他进程抢占；这一组数字仅供参考")


async def bench(eng, specs, warmup_rounds, repeats):
    # 整个测量过程共用一个后台引擎循环；run_spec 只等待本组 seq.done。
    serve_task = asyncio.create_task(eng.serve())
    try:
        #外层条件，内层轮转
        for spec in specs:
            await warmup(eng, spec, min_rounds=warmup_rounds)

        results = {spec: [] for spec in specs}
        # 外层轮次、内层条件轮转：否则 B=1 全落在冷机段、B=16 全落在热机段，
        # 条件之间会被温度/时钟漂移污染。
        #最后每个spec会产生repeats组数据
        for r in range(repeats):
            order = random.sample(specs, len(specs)) #不放回随机抽，为了保证不同spc排序的随机性
            for i, spec in enumerate(order):
                results[spec].append(
                    await run_spec(eng, spec, seed=r * 1000 + i))
        return results
    finally:
        serve_task.cancel()
        try:
            await serve_task
        except asyncio.CancelledError:
            pass


async def make_hf_batch(eng, specs, warmup_rounds, repeats):
    # 所有 prompt 等长，不需要 padding，避免把 padding 开销混进第一轮对比
    for spec in specs:
        for r in range(warmup_rounds):
            ids = torch.tensor(
                    [make_ids(spec.prompt_tokens, seed=r * 1000 + i)
                        for i in range(spec.B)],
                    device=eng.cfg.device,
                )
            mask = torch.ones_like(ids)
            hf_generate_timed(eng.model, ids, mask, spec.out_tokens)

    results = {spec: [] for spec in specs}
    for r in range(repeats):
        order = random.sample(specs, len(specs))
        for i, spec in enumerate(order):
            ids = torch.tensor(
                    [make_ids(spec.prompt_tokens, seed=r * 1000 + i)
                        for i in range(spec.B)],
                    device=eng.cfg.device,
                )
            mask = torch.ones_like(ids)
            results[spec].append(hf_generate_timed(eng.model, ids, mask, spec.out_tokens))

    return results


def summarize(results):
    print("\n" + "=" * 96)
    print(f"{'spec':<18}{'n':>4}{'req':>5}"
          f"{'TTFT p50':>11}{'TTFT p90':>11}"
          f"{'TPOT p50':>11}{'TPOT p90':>11}{'tok/s':>9}")
    print("-" * 96)

    rows = []
    for spec, runs in results.items():
        flat = [x for run in runs for x in run["recs"] if x]
        ttft = [x[0] for x in flat]
        tpot = [x[1] for x in flat if x[1] is not None]
        produced = sum(run["tokens"] for run in runs)
        expected = sum(run["expected"] for run in runs)
        wall = sum(run["wall"] for run in runs)

        # 吞吐用"总 token / 总时间"，不要对每轮的吞吐取中位数：
        # 比值取中位会给短轮次更高权重，而且它也不是服务器实际交付的速率。
        throughput = produced / wall if wall else 0.0

        if produced < expected or any(run["stuck"] for run in runs):
            print(f"  ! {spec.name}: 只生成了 {produced}/{expected} 个 token"
                  f"（检查 num_blocks / max_seq / context）")

        print(f"{spec.name:<18}{len(runs):>4}{len(ttft):>5}"
              f"{pct(ttft, .5) * 1e3:>11.1f}{pct(ttft, .9) * 1e3:>11.1f}"
              f"{pct(tpot, .5) * 1e3:>11.2f}{pct(tpot, .9) * 1e3:>11.2f}"
              f"{throughput:>9.0f}")

        for ri, run in enumerate(runs):
            for req, rec in enumerate(run["recs"]):
                if rec:
                    rows.append({
                        "spec": spec.name, "B": spec.B,
                        "prompt_tokens": spec.prompt_tokens,
                        "out_tokens": spec.out_tokens,
                        "repeat": ri, "req": req,
                        "ttft_ms": rec[0] * 1e3,
                        "tpot_ms": None if rec[1] is None else rec[1] * 1e3,
                    })
    print("-" * 96)
    print("TTFT 从提交时刻起算（含排队+prefill）；TPOT 只含 decode，不含 prefill。")
    print("吞吐 = 总产出 token / 总墙钟时间（不是每轮吞吐的中位数）。")
    return rows

def hf_summarize(results):
    """打印 HF 静态批处理的结果，并返回每个 batch 一行的原始数据。

    HF 的一次 generate 是一个静态 batch：同一批请求共享首 token 和后续
    decode step 的时间。因此这里的 p50/p90 按"测量轮次/batch"统计，
    req 列只表示这些 batch 总共覆盖了多少个请求，不表示有那么多独立的
    时间戳样本。
    """
    print("\n" + "=" * 96)
    print("HF generate 的数据（静态批处理）\n")
    print(f"{'spec':<18}{'n':>4}{'req':>5}"
          f"{'TTFT p50':>11}{'TTFT p90':>11}"
          f"{'TPOT p50':>11}{'TPOT p90':>11}{'tok/s':>9}")
    print("-" * 96)

    rows = []
    for spec, runs in results.items():
        if not runs:
            continue

        ttft = [run["ttft"] for run in runs]
        tpot = [run["tpot"] for run in runs if run["tpot"] is not None]
        wall = sum(run["wall"] for run in runs)
        produced = sum(spec.B * len(run["step_times"]) for run in runs)
        throughput = produced / wall if wall else 0.0

        print(f"{spec.name:<18}{len(runs):>4}{spec.B * len(runs):>5}"
              f"{pct(ttft, .5) * 1e3:>11.1f}{pct(ttft, .9) * 1e3:>11.1f}"
              f"{pct(tpot, .5) * 1e3:>11.2f}{pct(tpot, .9) * 1e3:>11.2f}"
              f"{throughput:>9.0f}")

        for repeat, run in enumerate(runs):
            n_out = len(run["step_times"])
            rows.append({
                "spec": spec.name,
                "B": spec.B,
                "prompt_tokens": spec.prompt_tokens,
                "out_tokens": spec.out_tokens,
                "repeat": repeat,
                "ttft_ms": run["ttft"] * 1e3,
                "tpot_ms": (None if run["tpot"] is None
                            else run["tpot"] * 1e3),
                "wall_ms": run["wall"] * 1e3,
                "throughput_tok_s": (spec.B * n_out / run["wall"]
                                     if run["wall"] else 0.0),
            })

    print("-" * 96)
    print("HF 的 TTFT/TPOT 按 batch 统计；同一 batch 内的请求共享 decode step 时间。")
    print("吞吐 = 总产出 token / 总墙钟时间。")
    return rows


def capacity_warning(cfg, specs):
    for s in specs:
        need = -(-(s.prompt_tokens + s.out_tokens) // cfg.block_size) * s.B
        if need > cfg.num_blocks:
            print(f"  ! {s.name}: 约需 {need} 块 > num_blocks={cfg.num_blocks}，"
                  f"会触发抢占，这组数不能当基线")


async def run_specs(eng, specs, warmup_rounds, repeats):
    capacity_warning(eng.cfg, specs)#计算每个spcs需要的block能不能被engine满足
    my_results = await bench(eng, specs, warmup_rounds, repeats)
    hf_results = await make_hf_batch(eng, specs, warmup_rounds, repeats)
    my_rows = summarize(my_results)
    hf_rows = hf_summarize(hf_results)
    return my_rows, hf_rows