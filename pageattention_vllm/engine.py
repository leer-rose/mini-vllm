import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sequence import Sequence
from paged_cache import PagedKVCache
from meta import build_step_meta
from forward_flat import forward_flat
from scheduler import Scheduler
from dataclasses import dataclass

@dataclass
class MiniConfig:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: object = torch.bfloat16
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    block_size: int = 16
    num_blocks: int = 512
    max_seq: int = 8
    max_new_tokens: int = 128

class MiniVLLM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, torch_dtype=cfg.dtype, low_cpu_mem_usage=True).to(cfg.device).eval()
        c = self.model.config
        self.num_qheads, self.num_kvheads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = c.hidden_size // self.num_qheads
        self.cache = PagedKVCache(len(self.model.model.layers), self.num_kvheads, self.head_dim,
                                  cfg.num_blocks, cfg.block_size, cfg.dtype, cfg.device)
        self.scheduler = Scheduler(self.cache, cfg.max_seq)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}

    @torch.no_grad()
    def step(self):
        seqs = self.scheduler.schedule()
        if not seqs:
            return False
        meta = build_step_meta(seqs,self.cache)
        logits = forward_flat(self,meta)
        nxt = self.sample(logits[meta.last_idx])
        for b, s in enumerate(seqs):
            s.num_cached = len(s.tokens)
            t = int(nxt[b])
            if t in self.eos_ids or len(s.output_ids) >= self.cfg.max_new_tokens:
                s.finished = True
            else:
                s.tokens.append(t)
                s.output_ids.append(t)
        self.scheduler.drop_finished()
        return True

    def run_until_done(self):
        while self.scheduler.running or self.scheduler.waiting:
            self.step()

    def generate(self, prompts, max_new_tokens=None):
        if max_new_tokens:
            old, self.cfg.max_new_tokens = self.cfg.max_new_tokens, max_new_tokens
        seqs = []
        for p in prompts:
            s = Sequence(tokens=list(self.tokenizer(p)["input_ids"]))
            seqs.append(s); self.scheduler.add(s)
        self.run_until_done()
        if max_new_tokens:
            self.cfg.max_new_tokens = old
        return [self.tokenizer.decode(s.output_ids, skip_special_tokens=True) for s in seqs]
    
    def sample(self, logits, temperature=0.7, top_k=30):
        """logits: [B, vocab] → [B];  greedy时走argmax方便对拍"""
        if temperature <= 0:
            return logits.argmax(-1)
        logits = logits.float() / temperature
        kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
        return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)#squeeze会删掉指定维度为1的值