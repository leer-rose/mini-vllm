import torch
from dataclasses import dataclass

@dataclass
class StepMeta:
    seqs: list                     # 本步的Sequence对象, 按running顺序
    flat_tokens: torch.Tensor      # [ΣT]
    pos: torch.Tensor              # [ΣT]  RoPE位置
    seq_of_tok: torch.Tensor       # [ΣT]
    cu_seqlens: torch.Tensor       # [B+1]
    new_block: torch.Tensor        # [ΣT]  写cache用(每token的物理块号/偏移)
    new_offset: torch.Tensor
    read_block: torch.Tensor       # [B, max_L] 读cache用(全层共用)
    read_offset: torch.Tensor
    key_mask: torch.Tensor         # [B, max_L]
    last_idx: torch.Tensor         # [B]
    new_token: torch.Tensor

def build_step_meta(seqs, cache, limit_prefill_chunk):
    #seqs:[B]
    device = cache.device
    limit_pre_num = limit_prefill_chunk * cache.block_size
    B = len(seqs)
    new_token = torch.tensor([min(limit_pre_num, s.num_pending) for s in seqs], device=device)#new_token:[B]
    seq_of_tok = torch.repeat_interleave(torch.arange(B, device=device), new_token)
    cu_seqlens = torch.zeros(B+1, dtype=torch.long, device=device)
    cu_seqlens[1:] = torch.cumsum(new_token, 0)#cu_seqlens:[B+1],记录每个seq的区间
    flat_tokens = torch.tensor(
            sum(((s.tokens[s.num_cached:] if s.num_pending<=limit_pre_num
               else s.tokens[s.num_cached:s.num_cached+limit_pre_num]) for s in seqs),[]),
               dtype=torch.long,device=device)#若不进行prefill_chunk则取全
    pos = torch.cat([torch.arange(s.num_cached,min(len(s.tokens),s.num_cached+limit_pre_num),device=device) for s in seqs])#pos:[ΣT]每个token在各自seq里的位置
    cache_ids = [s.seq_id for s in seqs]
    tables = cache.padded_tables(cache_ids)
    new_block, new_offset = cache.write_lookup(cache_ids, seq_of_tok, pos, tables = tables)
    total = torch.tensor([min(len(s.tokens),s.num_cached+limit_pre_num) for s in seqs], device=device)
    read_block, read_offset, key_mask = cache.read_idx(cache_ids, total, tables = tables)
    return StepMeta(seqs, flat_tokens, pos, seq_of_tok, cu_seqlens,new_block, 
                    new_offset, read_block, read_offset, key_mask, cu_seqlens[1:]-1, new_token)