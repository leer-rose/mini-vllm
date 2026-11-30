#用于管理每个sequence的数据结构
import itertools
from dataclasses import dataclass, field
import asyncio
import torch
from cache_hashkey import DEFAULT_CACHE_SCOPE
from StopChecker import StopChecker
from detokenizer import IncrementalDetokenizer


seq_counter = itertools.count()#全局计数器，每一次next就会使变量加一

@dataclass
class SamplingParams:
    temperature: float = 0.0      # <=0 视为 greedy
    top_k: int = -1               # -1 关闭
    top_p: float = 1.0            # nucleus, 1.0 关闭,把词表按概率从大到小排，保留"累积概率刚达到 p"的那一小撮其余全砍掉
    repetition_penalty: float = 1.0 #用来乘-logits，结果相当于logits/p
    #presence_penalty和frequency_penalty同时设置会减两次
    presence_penalty: float = 0.0 #logit − p，每个token无论次数都只减一次
    frequency_penalty: float = 0.0 #出现一次减一次，出现次数越多罚的越狠
    stop: list[str] = field(default_factory=list)#生成到某段指定文本就结束, 这个在engine侧实现会比较好
    generator:torch.Generator | None = None
    seed: int | None = None       # per-request RNG, 可复现，期望的数据类型是int或者None，不传参数就默认为None
    #None:不返回 logprobs，零额外开销
    #0:只返回实际选中token的logprob
    #k>0额外返回概率最高的k个候选token及其logprob
    logprobs: int | None = None#控制是否进行logprobs
    max_new_tokens: int = 4096
    max_input_tokens: int = 8192
    ignore_eos: bool = False

@dataclass
class Sequence:
    tokens: list #完整的token流
    num_cached: int = 0
    output_ids: list = field(default_factory=list)#用list=[]会出现所有实例的output_ids都会指向同一个list
    output_text: str = "" #用来存完整输出文本
    emitted: int = 0 #用来记安全词数
    finished: bool = False
    tool_calls: list | None = None #用来存tool_calls的消息
    seq_id: int = field(default_factory=lambda: next(seq_counter))
    keep_cache: bool = False
    cache_scope: bytes = DEFAULT_CACHE_SCOPE
    block_keys: list = field(default_factory=list) #保存用于创建前缀共享块的hash key
    sp : SamplingParams = field(default_factory=SamplingParams)
    times: list = field(default_factory=list) #存储每个token的生成时间戳
    done: asyncio.Event | None = None #标志序列已完成
    finish_reason: str | None = None #完成的原因
    error: str | None = None #错误原因
    cancel_requested: bool = False #对话取消的标志
    out: asyncio.Queue | None = None #stream流式输出,存的是文本而非token id
    tokens_logprobs: list[dict] = field(default_factory=list)#模型在每个位置有多确定、以及前 n 个候选 token 的分数
    seen_tokens: torch.tensor | None = None #用来标记每个token出现过没有
    count_seen_tokens: torch.tensor | None = None #用来记录每个token出现过的次数
    stop_checker: StopChecker | None = None
    detokenizer: IncrementalDetokenizer | None = None

    def __post_init__(self):
        self.stop_checker = StopChecker(self.sp.stop)
        if self.sp.seed and not self.sp.generator:
            self.sp.generator = torch.Generator(device='cuda').manual_seed(self.sp.seed)
            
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


def signal_out(seq):
    """给流式消费者发结束哨兵。队列满(慢客户端触发取消)时先丢一个积压 token 腾位置,
    否则哨兵永远进不了队列, 消费者会永久挂在 out.get() 上"""
    if seq.out is None:
        return
    try:
        seq.out.put_nowait(None)
    except asyncio.QueueFull:
        #signal_out 是纯同步函数，单线程事件循环里没有 await 点，执行期间不可能有其他协程插进来；
        #外层刚捕获 QueueFull → 此刻队列必然是满的 → get_nowait() 必然成功；
        #腾出的槽位没有第二个生产者来抢（引擎是唯一生产者）→ 内层 put_nowait(None) 必然成功。
        try:
            seq.out.get_nowait()
            seq.out.put_nowait(None)
        except (asyncio.QueueEmpty, asyncio.QueueFull):
            pass