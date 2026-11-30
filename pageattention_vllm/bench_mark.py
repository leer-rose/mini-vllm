"""bench_mark.py —— 固定条件的 TTFT / TPOT / 吞吐基准

在本目录下运行（engine.py 用的是扁平 import）:
    cd pageattention_vllm
    python bench_mark.py --quick
    python bench_mark.py --repeats 10 --specs 1:128:64,4:128:64,8:128:64,16:128:64

TPOT 为什么只算 decode
----------------------
每个 Sequence 的 times 是:
    times[0]    = 提交时刻
    times[1]    = 第一个输出 token 的时刻（prefill 走完、采样出第一个 token）
    times[2..]  = 之后每个输出 token 的时刻

所以:
    TTFT = times[1] - times[0]                     排队 + prefill + 采样
    TPOT = (times[-1] - times[1]) / (n_out - 1)    纯 decode
    总延迟 = TTFT + (n_out - 1) * TPOT

prefill 只出现在 TTFT 里。如果 TPOT 从 times[0] 起算，prefill 就会被 TTFT
和 TPOT 各算一次，两个数相加也不再等于总延迟。prefill 步本身不产生输出
token，所以只要按"每个请求自己的 token 到达时间"记账，它天然进不了 TPOT。

为什么每轮都要 cache.reset()
----------------------------
free_seq 只是把块放回 evictable，hash 表仍然保留（这正是前缀缓存的意义）。
不重置的话，第二个相同 prompt 会命中前缀、prefill 被跳过，TTFT 会假性暴跌。
"""
import argparse #命令行参数解析器
import asyncio
import csv #CSV 文件读写库
import random
import statistics #统计计算模块
import subprocess #子进程管理模块
import time
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# 与 serve.py 使用同一份环境配置；cache_hashkey 在 import 时读取密钥。
load_dotenv(Path(__file__).resolve().with_name(".env"))

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from engine import MiniConfig, MiniVLLM
from sequence import SamplingParams, Sequence
from bench import run_specs
from mix_specs_bench import run_mixspecs
@dataclass(frozen=True)
class Spec:
    B: int              # 同时在飞的请求数
    prompt_tokens: int  # 输入 token 数（精确，不是字符数）
    out_tokens: int     # 每条序列固定生成多少个 token

    @property
    def name(self):
        return f"B{self.B}-P{self.prompt_tokens}-O{self.out_tokens}"

# 默认扫并发；再加一组长 prompt 用来看 chunked prefill 的影响
DEFAULT_SPECS = [
    Spec(1, 128, 64),
    Spec(2, 128, 64),
    Spec(4, 128, 64),
    Spec(8, 128, 64),
    Spec(16, 128, 64),
]
QUICK_SPECS = [Spec(1, 64, 16), Spec(4, 64, 16)]

def parse_specs(text):
    """按逗号拆分多组配置，再按:分成b, p, o"""
    specs = []
    for part in text.split(","):
        b, p, o = (int(x) for x in part.split(":"))
        specs.append(Spec(b, p, o))
    return specs

def pct(xs, p):
    """nearest-rank 分位数，够用且不引入依赖。"""
    xs = sorted(xs)
    #口径和标准 nearest-rank 差一位、还受浮点截断影响
    return xs[min(len(xs) - 1, int(p * len(xs)))]#边界保护，防止在p=1时超过边界

def write_csv(rows, path):
    if not path or not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n原始数据（每个请求一行）已写入 {path}")

def gpu_clocks():
    try:
        return subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=clocks.sm,power.draw,temperature.gpu",
             "--format=csv,noheader"],
            text=True).strip()
    except Exception:
        return None

def env_report(eng, specs):
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"torch    : {torch.__version__} (cuda {torch.version.cuda})")
    print(f"model    : {eng.cfg.model_id}")
    print(f"cache    : block_size={eng.cfg.block_size} "
          f"num_blocks={eng.cfg.num_blocks} kv_dtype={eng.cfg.kv_dtype}")
    print(f"engine   : limit_prefill_chunk={eng.cfg.limit_prefill_chunk} "
          f"max_seq={eng.cfg.max_seq} context={eng.cfg.context}")
    print(f"sampling : temperature=0 (greedy), ignore_eos=True, 输出长度固定")
    print(f"specs    : {', '.join(s.name for s in specs)}")
    clocks = gpu_clocks()
    print(f"clocks   : {clocks if clocks else 'n/a'}")
    print()

async def main(args):
    
    specs = parse_specs(args.specs) if args.specs else \
        (QUICK_SPECS if args.quick else DEFAULT_SPECS)
    max_B = max(s.B for s in specs)

    cfg = MiniConfig()
    # 当前 CUDA Graph 的配置/接口还未与 benchmark 对齐；测试先显式走
    # 稳定的非图路径，不在测试文件里修改引擎主体。
    cfg.enable_cuda_graph = True
    if args.model:
        cfg.model_id = args.model
    if args.num_blocks:
        cfg.num_blocks = args.num_blocks
    if cfg.max_seq < max_B and not args.mixspecs:
        print(f"max_seq {cfg.max_seq} -> {max_B}"
              f"（否则 B 超过 max_seq 的部分只是在排队，不是同时在飞）")
        cfg.max_seq = max_B

    print(f"加载模型: {cfg.model_id}")
    eng = MiniVLLM(cfg)
    env_report(eng, specs)#打印设备数据

    random.seed(args.seed)
    if args.mixspecs:
        my_rows, hf_rows = await run_mixspecs(eng, specs, args.warmup, args.repeats)
    else:
        my_rows, hf_rows = await run_specs(eng, specs, args.warmup, args.repeats)
    
    if args.out:
        out = Path(args.out)
        hf_out = out.with_name(f"{out.stem}_hf{out.suffix or '.csv'}")
        write_csv(my_rows, str(out))
        write_csv(hf_rows, str(hf_out))


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="小配置：2 组条件、3 次重复、2 轮预热")
    p.add_argument("--repeats", type=int, default=10,
                   help="每个条件正式测量多少轮（默认 10）")
    p.add_argument("--warmup", type=int, default=3,
                   help="每个条件至少预热多少轮（默认 3）")
    p.add_argument("--specs", type=str, default=None,
                   help='格式 "B:prompt:out,B:prompt:out,..."')
    p.add_argument("--mixspecs", action="store_true",
                   help="用于决定这轮测试是否将specs用于混合测试不定长seq")
    p.add_argument("--num-blocks", type=int, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--out", type=str, default="bench.csv",
                   help="原始数据 CSV 路径；传空字符串则不写")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args() #解析 sys.argv，返回 Namespace

    if args.quick:
        if args.repeats == 10:
            args.repeats = 3
        if args.warmup == 3:
            args.warmup = 2

    asyncio.run(main(args))


if __name__ == "__main__":
    cli()
