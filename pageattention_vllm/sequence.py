#用于管理每个sequence的数据结构
import itertools
from dataclasses import dataclass, field
import asyncio

seq_counter = itertools.count()#全局计数器，每一次next就会使变量加一

@dataclass
class SamplingParams:
    temperature: float = 0.0      # <=0 视为 greedy
    top_k: int = -1               # -1 关闭
    top_p: float = 1.0            # nucleus, 1.0 关闭,把词表按概率从大到小排，保留"累积概率刚达到 p"的那一小撮其余全砍掉
    repetition_penalty: float = 1.0 #用来乘-logits，结果相当于logits/p
    presence_penalty: float = 0.0 #logit − p，每个token无论次数都只减一次
    frequency_penalty: float = 0.0 #出现一次减一次，出现次数越多罚的越狠
    stop: list[str] = field(default_factory=list)#field就是每个实例都生成一个独立的默认值
    seed: int | None = None       # per-request RNG, 可复现，期望的数据类型是int或者None，不传参数就默认为None
    logprobs: int | None = None  #模型在每个位置有多确定、以及前 n 个候选 token 的分数
    max_new_tokens: int = 4096
    max_input_tokens: int = 8192
    ignore_eos: bool = False

@dataclass
class Sequence:
    tokens: list #完整的token流
    num_cached: int = 0
    output_ids: list = field(default_factory=list)#用list=[]会出现所有实例的output_ids都会指向同一个list
    finished: bool = False
    seq_id: int = field(default_factory=lambda: next(seq_counter))
    keep_cache: bool = False
    block_keys: list = field(default_factory=list)
    sp : SamplingParams = field(default_factory=SamplingParams)
    times: list = field(default_factory=list)
    done: asyncio.Event | None = None

    @property
    def num_pending(self) -> int:
        return len(self.tokens) - self.num_cached

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def TTFT(self):
        """提交 → 第一个输出 token。覆盖 排队 + prefill + 采样。"""
        return self.times[1] - self.times[0] if len(self.times) >= 2 else None

    @property
    def TPOT(self):
        """第一个输出 token → 最后一个输出 token 的平均间隔, 纯 decode。

        prefill 已经在 times[0] → times[1] 里, 所以必须从 times[1] 起算;
        从 times[0] 起算会让 prefill 被 TTFT 和 TPOT 各算一次。
        总延迟 = TTFT + (输出token数 - 1) * TPOT
        """
        n = len(self.times) - 1                       # 输出 token 数
        return (self.times[-1] - self.times[1]) / (n - 1) if n >= 2 else None