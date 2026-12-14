import torch
import time
import queue
import asyncio
import os
import re #正则表达式
import json
import uuid
from transformers import AutoModelForCausalLM, AutoTokenizer, TorchAoConfig
from torchao.quantization import quantize_, Int4WeightOnlyConfig
from torchao.quantization.quantize_.workflows.int4.int4_packing_format import Int4PackingFormat
from sequence import Sequence, signal_out
from paged_cache import PagedKVCache
from meta import build_step_meta
from forward_flat import forward_flat, forward_decode, DecodeGraphRunner
from scheduler import Scheduler
from dataclasses import dataclass
from cache_hashkey import DEFAULT_CACHE_SCOPE
from detokenizer import IncrementalDetokenizer

#<tool_call>\s*：匹配开头的标签和可能存在的空白。
#(\{.*?\})：核心捕获组。匹配一对大括号 {} 及其内部的内容（即 JSON 字符串）。? 表示非贪婪匹配，防止匹配到后面的括号。
#\s*</tool_call>：匹配结尾的标签和空白。
#re.DOTALL：让 . 能够匹配换行符（因为 JSON 可能会被模型格式化换行）。
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

class Rejected(Exception):
    def __init__(self, reason: str):  # "prompt_too_long" / "context_too_long"
        self.reason = reason

@dataclass
class MiniConfig:
    # 可用 MINIVLLM_MODEL_ID 指向本地快照或 Hugging Face 模型 id
    model_id: str = os.environ.get(
        "MINIVLLM_MODEL_ID",
        "/home/augenster/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/manual",
    )
    dtype: object = torch.bfloat16
    kv_dtype: object = torch.int8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    block_size: int = 16
    num_blocks: int = 1024 #16k，如果开到32k要减小graph的容量，不然会卸内存
    max_seq: int = 4
    max_new_tokens = 4096
    max_input_tokens = 4096
    limit_prefill_chunk: int = 64
    context: int = 16*1024 #默认16k
    max_keep_time = 6e5 #缓存保留10分钟
    enable_thinking: bool = False  # Qwen3 思考模式; 关掉后模板会补一个空思考块
    flat_for_add: bool = False
    enable_cuda_graph: bool = True
    graph_max_len: int = 2048
    graph_min_len: int = 128
    max_graph_bs = 4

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
        self.vocab_size = c.vocab_size
        self.cache = PagedKVCache(len(self.model.model.layers), self.num_kvheads, self.head_dim,
                                  cfg.num_blocks, cfg.block_size, cfg.kv_dtype, cfg.device)
        self.scheduler = Scheduler(self.cache, cfg.max_seq)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}
        #这个inv_freq参数应该是在forward里读取的，但是为了减少同步次数，直接放engine里之后复用
        self.inv_freq = self.model.model.rotary_emb.inv_freq.detach().float().to(self.cache.device)
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.graph_runners = {}
        self.graph_len_buckets = (128, 256, 512, 1024, 2048)
        if cfg.enable_cuda_graph:
            for B in range(1, cfg.max_graph_bs + 1):
                for Len in self.graph_len_buckets:
                    self.graph_runners[(B, Len)] = DecodeGraphRunner(self, B, Len, self.graph_pool)

    # *后面的参数标记为“必须用关键字传”，不能再按位置传
    def submit(self, seq, *, stream, cache_scope=DEFAULT_CACHE_SCOPE):
        """同步函数。连接入校验 + 账本初始化 + 入队，是唯一入口,不能有 await，否则会和 serve() 交错"""
        seq.cache_scope = cache_scope

        n_in = len(seq.tokens)

        if n_in > seq.sp.max_input_tokens:
            raise Rejected("prompt_too_long")
        
        budget = min(seq.sp.max_new_tokens, self.cfg.context - n_in)
        if budget <= 0:
            raise Rejected("context_too_long")
        #每次请求都是一次性的，直接改也不会出事
        seq.sp.max_new_tokens = budget

        # 回合级字段在这里统一清零 —— 不能用 add_session 那种只清 finished 的做法
        seq.output_ids = []
        seq.output_text = ""
        seq.emitted = 0
        seq.tokens_logprobs = []
        seq.finish_reason = seq.error = None
        seq.cancel_requested = False
        seq.finished = False
        seq.times = [time.perf_counter()]
        seq.done = asyncio.Event()
        seq.out = asyncio.Queue(maxsize=256) if stream else None
        seq.detokenizer = IncrementalDetokenizer(self.tokenizer, skip_special_tokens = True)

         # penalty 状态必须在这里初始化
        self.init_penalty_state(seq)

        self.scheduler.add(seq)
        self.wake.set()

    def cancel(self, seq):
        """只打标记 + 唤醒，不动 scheduler 内部列表"""
        seq.cancel_requested = True
        self.wake.set()

    def notify_finished(self, seqs, reason, error=None):   # 唯一的终态出口
        for seq in seqs:
            seq.finished = True
            if not seq.finish_reason:seq.finish_reason = reason
            if not seq.error:seq.error = error

            text = seq.detokenizer.flush()   # 清 UTF-8 尾字节
            seq.output_text += text

            #检测到了才调用
            if seq.stop_checker.use_tool:
                raw = seq.output_text
                calls, texts = self.parse_tool_calls(seq.output_text)
                #提取失败,解析出的文本就是原文本不用处理非流式输出
                if not calls:
                    if seq.out is not None:
                        seq.out.put_nowait(seq.output_text[seq.emitted:]) #流式添加
                        seq.tool_calls = None
                #提取成功
                else:
                    seq.finish_reason = "tool_calls"#不设置error，如果在调用tool的过程中出现error也应当保留error
                    if seq.out is not None:
                        seq.out.put_nowait(raw[seq.emitted:seq.stop_checker.tool_pos]) #只发出去了seq.emitted个文本
                        seq.out.put_nowait({"tool_calls": calls})
                        seq.emitted = seq.stop_checker.tool_pos
                    #提取成功后要处理非流式
                    else:
                        #去除字符串开头和结尾的“空白字符”（或者指定的字符），非流式直接换清洗过后的文本即可
                        seq.output_text = texts.strip()
                        seq.tool_calls = calls
            #未检测到调用tool
            else:
                seq.stop_checker.emit_upto(seq)

            signal_out(seq)
            if seq.done is not None:
                seq.done.set()


    def init_penalty_state(self, seq):
        #若有frequency_penalty才创建count_seen_tokens
        if seq.sp.frequency_penalty:
            seq.count_seen_tokens = torch.bincount(torch.tensor(seq.tokens, device=self.cfg.device),
                                minlength=self.vocab_size)
        #不直接进行count_seen_tokens的bool复用是因为之后step每一步都要进行bool转换开销大
        if seq.sp.repetition_penalty != 1.0 or seq.sp.presence_penalty:
            seq.seen_tokens = torch.zeros(
                        self.vocab_size, dtype=torch.bool, device=self.cfg.device
                    )
            seq.seen_tokens[
                torch.tensor(seq.tokens, device=self.cfg.device)
            ] = True

    async def serve(self):
        while True:
            #所有改变scheduler的列表的行为只能在scheduler里做
            if self.scheduler.rejected:
                seqs, error = self.scheduler.take_rejected()
                self.notify_finished(seqs, "length", error = error)
            seqs, error = self.scheduler.cancel_requested()
            if seqs:
                self.notify_finished(seqs, "length", error = error)
            seqs = self.scheduler.schedule()

            if seqs is None:
                # running 和 waiting 都为空，可以等待新请求
                self.wake.clear()
                self.cache.clear_evictable(self.cfg.max_keep_time)
                await self.wake.wait()
                continue

            self.notify_finished(await self.step(seqs), "stop")
            # 让等待 done 的 Session 有机会运行
            await asyncio.sleep(0)


    async def step(self, seqs):
        """推进一步。返回本步结束的序列, 由调用方决定怎么通知。"""
        starts = [seq.num_cached for seq in seqs]
        graph_out = self.try_graph_step(seqs)
        
        with torch.inference_mode():
            if graph_out is not None:
                logits, new_block, new_offset = graph_out

            else:
                meta = build_step_meta(seqs, self.cache, self.cfg.limit_prefill_chunk)
                logits = forward_flat(self, meta)
            nxt, logprob_records = self.sample(logits, seqs)

        # 等 GPU 真正算完再打时间戳; 否则测到的是 kernel 入队时间
        torch.cuda.synchronize()
        now = time.perf_counter()

        new_tokens = ([1] * len(seqs) 
                      if graph_out is not None 
                      else meta.new_token.detach().cpu().tolist()
                    )
        next_tokens = nxt.detach().cpu().tolist()
        for b, s in enumerate(seqs):
            s.num_cached += new_tokens[b]
            if s.num_cached < len(s.tokens):      # prefill 还没走完, 这一步不产 token
                continue
            k = next_tokens[b]
            budget = s.sp.max_new_tokens
            hit_eos = (not s.sp.ignore_eos) and k in self.eos_ids

            #判断是否完成或者非正常情况
            #这些非正常情况都走drop_finished
            if hit_eos:
                s.finished = True
                s.finish_reason = "stop"
            elif len(s.output_ids) >= budget :
                s.finished = True
                s.finish_reason = "length"
            elif len(s.tokens) >= self.cfg.context:
                s.finished = True
                s.finish_reason = "length"
            #未完成
            else:
                s.tokens.append(k)
                s.output_ids.append(k)
                if s.count_seen_tokens is not None:
                    s.count_seen_tokens[k] += 1
                if s.seen_tokens is not None:
                    s.seen_tokens[k] = True
                text = s.detokenizer.push(k)
                s.stop_checker.check(s, text)

                s.times.append(now)
                s.tokens_logprobs.append(logprob_records[b])


        #因为hash登记要用num_cached所以要等num_cached登记完了才能登记hash
        self.cache.hash_register(seqs, starts)

        return self.scheduler.drop_finished()

    def try_graph_step(self, seqs):
        """全 decode 且在图覆盖范围内时，返回 (logits, new_block, new_offset)，否则 None"""
        #判断是否为纯decode
        if not seqs or not all(s.num_pending == 1 for s in seqs):
            return None
        B = len(seqs)
        max_len = max(len(s.tokens) for s in seqs)
        Len = max(1 << ((max_len - 1).bit_length()), self.cfg.graph_min_len)

        runner = self.graph_runners.get((B, Len))
        #没有对应batch大小的图
        if runner is None:
            return None

        #判断最大的长度超过图的限制没有
        lens = torch.tensor([len(s.tokens) for s in seqs], device='cpu')#一次H2D+cpu分配

        #纯decode只取最后一个token
        tokens = torch.tensor([s.tokens[-1] for s in seqs], device='cpu')#一次H2D+cpu分配
        pos = torch.tensor([s.num_cached for s in seqs], device='cpu')#一次H2D+cpu分配
        #返回cpu张量的原因是tables本身是python list，如果传回cuda张量，那么一共会有一次H2D的
        #传输+一次gpu内存分配+一个临时张量+一次D2D，cpu张量只会又一次H2D+一次cpu分配
        tables = self.cache.tables_cpu_rows([s.seq_id for s in seqs])  # 返回 CPU 长张量

        logits, new_block, new_offset = runner.replay(tokens, pos, lens, tables)
        return logits, new_block, new_offset

    def sample(self, logits, seqs):
        """logits: [B, vocab] → [B]"""
        out = torch.empty(len(seqs), dtype=torch.long, device=logits.device)
        logprob_records = [None] * len(seqs)
        probs = None
        for i, s in enumerate(seqs):
            lg = logits[i:i+1].float()
            p = s.sp

            #重复token惩罚
            if p.frequency_penalty:
                lg[0, :] -= p.count_seen_tokens[None, :] * p.frequency_penalty
            if p.presence_penalty:
                lg[0, p.seen_tokens] -= p.presence_penalty
            if p.repetition_penalty != 1.0:          # 看该序列自己的历史
                seen = s.seen_tokens
                lg[0, seen] = torch.where(lg[0, seen] > 0, lg[0, seen] / p.repetition_penalty, 
                                         lg[0, seen] * p.repetition_penalty)#向量化版的“if-else”
                #lg中为True的值取第二个参数的值，为False取最后一个参数的值

            if p.temperature <= 0:
                out[i] = lg.argmax(-1)
                probs = lg.softmax(-1)
            else:
                lg = lg / p.temperature
                if p.top_k > 0:                          # ← 逐行算, 不能整批共用一个 k
                    kth = lg.topk(min(p.top_k, lg.size(-1)), -1).values[:, -1:]
                    lg = lg.masked_fill(lg < kth, float("-inf"))
                probs = lg.softmax(-1)#[1, vacab_size]
                if p.top_p < 1.0:                        # nucleus, 逐行
                    st, idx = probs.sort(-1, descending=True)#st是概率排序列表，idx是原下标索引也就是token_id
                    st = st.masked_fill(st.cumsum(-1) - st > p.top_p, 0.0)#st.cumsum(-1) - st的意思事不包含现在这一步的累加
                    #keepdim=True 保证 (B, 1) 能和 (B, V) 广播。
                    #沿最后一维，把 经过处理过后的概率按 idx 的位置散列进去
                    probs = torch.zeros_like(probs).scatter(-1, idx, st / st.sum(-1, keepdim=True))

                out[i] = torch.multinomial(probs, 1, generator=s.sp.generator)


            if p.logprobs is not None:
                logp = probs.log_softmax(-1) #[1, vacab_size]
                token_id = int(out[i])
                record = {
                    "token_id": token_id,
                    "logprob": logp[0, token_id].item(),
                }
                if p.logprobs > 0:
                    #values是log概率，ids是下标索引也就是token_id
                    values, ids = logp.topk(p.logprobs, dim=-1)
                    values = values.flatten().cpu().tolist()
                    ids = ids.flatten().cpu().tolist()
                    record["top"] = [
                        (token, value)
                        for token, value in zip(ids[0], values[0])
                    ]
                logprob_records[i] = record
        return out, logprob_records

    def parse_tool_calls(self, text):
        calls = []
        #用空字符串替换掉所有的 <tool_call>...</tool_call> 块
        remaining = TOOL_CALL_RE.sub("", text)
        #找到所有被包裹的 JSON 字符串，并将其反序列化为 Python 字典
        for m in TOOL_CALL_RE.finditer(text):
            try:
                obj = json.loads(m.group(1)) #只有 m.group(1) 里装的才是纯粹的 JSON 字符串
                calls.append({
                    "id": "call_" + uuid.uuid4().hex[:8],
                    "type": "function",
                    "function": {"name": obj["name"],
                                "arguments": json.dumps(obj.get("arguments", {}), ensure_ascii=False)},#ensure_ascii=False 保证中文不会被转义。
                })
            except (json.JSONDecodeError, KeyError):
                return None, text        # 解析失败 → 当普通文本返回
        return calls, remaining

