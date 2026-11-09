from engine import MiniConfig, MiniVLLM
from session import Session
import asyncio
import torch
import time
from dataclasses import dataclass
import random
# 思考模式开着时，思考块也算输出 token，max_new_tokens 要给够，否则会卡在半截思考上
cfg = MiniConfig(max_new_tokens=2048)
eng = MiniVLLM(cfg)

WARMUP = 3
@dataclass(frozen=True)
class Spec:
    B: int
    prompt_tokens: int
    out_tokens: int

REPEATS = 10
async def warmup(eng, spec, n=WARMUP):
    for i in range(n):
        await run_once(eng, spec)          # run_once 内部每次 reset cache
    torch.cuda.synchronize()

async def run_once(eng, spec):
    eng.cache.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    recs = await asyncio.gather(*[one_request(eng, spec, i) for i in range(spec.B)])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return {"recs": recs, "wall": wall, "tokens": spec.B * spec.out_tokens}

async def bench(eng, specs):
    for spec in specs:                      # 每个条件单独预热
        for _ in range(3):
            await run_once(eng, spec)

    out = {s: [] for s in specs}
    for r in range(REPEATS):
        for spec in random.sample(specs, len(specs)):   # 轮转, 打散热漂移
            out[spec].append(await run_once(eng, spec))
    return out

def make_ids(n_tokens, seed):
    """直接造 token, 不用 chat template, 长度才可控"""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, 30000, (n_tokens,), generator=g).tolist()

def turn(sess, text):
    sess.add_request(text)
    asyncio.run(eng.run_until_done())
    answer = sess.get_answer()          # 先取回答，它会把 last_reasoning 一起填好
    if sess.last_reasoning:
        print(f"[思考]\n{sess.last_reasoning}\n")
    print(f"[回答]\n{answer or '(空 —— 多半是 max_new_tokens/context 用完了)'}\n")

prompt = "一句话解释kv cache"
s1 = Session(eng)
turn(s1, prompt)
prompt = "它为什么可以加速推理"
turn(s1, prompt)
