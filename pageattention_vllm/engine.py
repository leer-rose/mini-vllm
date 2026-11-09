import torch
import time
import queue
import asyncio
from transformers import AutoModelForCausalLM, AutoTokenizer, TorchAoConfig
from torchao.quantization import quantize_, Int4WeightOnlyConfig
from torchao.quantization.quantize_.workflows.int4.int4_packing_format import Int4PackingFormat
from sequence import Sequence
from paged_cache import PagedKVCache
from meta import build_step_meta
from forward_flat import forward_flat
from scheduler import Scheduler
from dataclasses import dataclass

@dataclass
class MiniConfig:
    model_id: str = "/home/augenster/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/manual"
    dtype: object = torch.bfloat16
    kv_dtype: object = torch.int8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    block_size: int = 16
    num_blocks: int = 2048
    max_seq: int = 8
    max_new_tokens = 4096
    max_input_tokens = 8192
    limit_prefill_chunk: int = 64
    context: int = 32*1024 #默认32k
    enable_thinking: bool = False  # Qwen3 思考模式; 关掉后模板会补一个空思考块
    flat_for_add: bool = False

class MiniVLLM:
    def __init__(self, cfg):
        self.wake = asyncio.Event()
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, dtype=cfg.dtype, quantization_config=TorchAoConfig(
            Int4WeightOnlyConfig(group_size=32,int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D)),
            device_map="cuda",low_cpu_mem_usage=True).eval()#TILE_PACKED_TO_4D 是一种为了极致性能而牺牲直观性的格式
        c = self.model.config
        self.hidden_dim = c.hidden_size
        self.num_qheads, self.num_kvheads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = c.head_dim
        self.cache = PagedKVCache(len(self.model.model.layers), self.num_kvheads, self.head_dim,
                                  cfg.num_blocks, cfg.block_size, cfg.kv_dtype, cfg.device)
        self.scheduler = Scheduler(self.cache, cfg.max_seq)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}

    def add_session(self, seq):
        # 每轮生成单独记账: times[0] 是提交时刻, 之后每个输出 token 追加一个
        seq.times = [time.perf_counter()]
        seq.finished = False
        seq.done = asyncio.Event()
        self.scheduler.add(seq)
        self.wake.set()

    async def serve(self):
        while True:
            seqs = self.scheduler.schedule()
            self.notify_finished(self.scheduler.take_rejected())

            if seqs is None:
                # running 和 waiting 都为空，可以等待新请求
                self.wake.clear()
                await self.wake.wait()
                continue

            finished = await self.step(seqs)
            self.notify_finished(finished)
            # 让等待 done 的 Session 有机会运行
            await asyncio.sleep(0)


    async def step(self, seqs):
        """推进一步。返回本步结束的序列, 由调用方决定怎么通知。"""
        with torch.no_grad():
            meta = build_step_meta(seqs, self.cache, self.cfg.limit_prefill_chunk)
            logits = forward_flat(self, meta)
            nxt = self.sample(logits[meta.last_idx], meta.seqs)

        # 等 GPU 真正算完再打时间戳; 否则测到的是 kernel 入队时间
        torch.cuda.synchronize()
        now = time.perf_counter()

        for b, s in enumerate(seqs):
            s.num_cached += int(meta.new_token[b])
            if s.num_cached < len(s.tokens):      # prefill 还没走完, 这一步不产 token
                continue
            k = int(nxt[b])
            budget = s.sp.max_new_tokens
            hit_eos = (not s.sp.ignore_eos) and k in self.eos_ids
            if hit_eos or len(s.output_ids) >= budget or len(s.tokens) >= self.cfg.context:
                s.finished = True
            else:
                s.tokens.append(k)
                s.output_ids.append(k)
                s.times.append(now)
        return self.scheduler.drop_finished()

    def notify_finished(self, seqs):
        """这个函数用来通知session取结果"""
        for s in seqs:
            if s.done is not None:
                s.done.set()

    def sample(self, logits, seqs):
        """logits: [B, vocab] → [B]"""
        out = torch.empty(len(seqs), dtype=torch.long, device=logits.device)
        probs = None
        for i, s in enumerate(seqs):
            lg = logits[i:i+1].float()
            p = s.sp
            if p.repetition_penalty != 1.0:          # 看该序列自己的历史
                cnt = torch.bincount(torch.tensor(s.tokens, device=lg.device),
                                    minlength=lg.size(-1)).bool() #统计每个token出现的次数
                lg[0, cnt] = torch.where(lg[0, cnt] > 0, lg[0, cnt] / p.repetition_penalty, 
                                         lg[0, cnt] * p.repetition_penalty)#向量化版的“if-else”
                #lg中为True的值取第二个参数的值，为False取最后一个参数的值
            if p.temperature <= 0:
                out[i] = lg.argmax(-1); continue
            lg = lg / p.temperature
            if p.top_k > 0:                          # ← 逐行算, 不能整批共用一个 k
                kth = lg.topk(min(p.top_k, lg.size(-1)), -1).values[:, -1:]
                lg = lg.masked_fill(lg < kth, float("-inf"))
                probs = lg.softmax(-1)
            if p.top_p < 1.0:                        # nucleus, 逐行
                st, idx = probs.sort(-1, descending=True)
                st = st.masked_fill(st.cumsum(-1) - st > p.top_p, 0.0)
                probs = torch.zeros_like(probs).scatter(-1, idx, st / st.sum(-1, keepdim=True))
            out[i] = torch.multinomial(probs, 1)
        return out