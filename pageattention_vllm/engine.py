import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from torchao.quantization import quantize_, Int4WeightOnlyConfig
from torchao.quantization.quantize_.workflows.int4.int4_packing_format import Int4PackingFormat
from transformers import TorchAoConfig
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
    max_new_tokens: int = 4096
    limit_prefill_chunk: int = 64
    context: int = 32*1024 #默认32k
    enable_thinking: bool = True  # Qwen3 思考模式; 关掉后模板会补一个空思考块
    flat_for_add: bool = False

class MiniVLLM:
    def __init__(self, cfg):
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

    @torch.no_grad()
    def step(self):
        seqs = self.scheduler.schedule()
        if not seqs:
            return False
        
        meta = build_step_meta(seqs,self.cache,self.cfg.limit_prefill_chunk)
        logits = forward_flat(self,meta)
        nxt = self.sample(logits[meta.last_idx], meta.seqs)
        for b, s in enumerate(seqs):
            s.num_cached += int(meta.new_token[b])
            if s.num_cached < len(s.tokens):
                continue
            t = int(nxt[b])
            if t in self.eos_ids or len(s.output_ids) >= self.cfg.max_new_tokens or len(s.tokens) >= self.cfg.context:
                s.finished = True
            else:
                s.tokens.append(t)
                s.output_ids.append(t)
        self.scheduler.drop_finished()
        return True

    def run_until_done(self):
        while self.scheduler.running or self.scheduler.waiting:
            #t0 = time.perf_counter()
            self.step()
            #torch.cuda.synchronize()
            #print(time.perf_counter()-t0)

    def generate(self, prompts, max_new_tokens=None):
        """用来跑一轮对话测试的玩具"""
        if max_new_tokens:
            old, self.cfg.max_new_tokens = self.cfg.max_new_tokens, max_new_tokens
        seqs = []
        for p in prompts:
            # 必须套 chat template，裸文本对 Qwen3 等于喂给了一个没见过的格式
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=True,
                add_generation_prompt=True,
                enable_thinking=self.cfg.enable_thinking, return_dict=False)
            s = Sequence(tokens=list(ids))
            seqs.append(s); self.scheduler.add(s)
        self.run_until_done()
        if max_new_tokens:
            self.cfg.max_new_tokens = old
        return [self.tokenizer.decode(s.output_ids, skip_special_tokens=True) for s in seqs]
    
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