#kvcache的类模块
import torch
class PagedKVCache:
    def __init__(self,num_layers,num_kv_heads,head_dim,num_blocks,block_size,dtpye,device):
        self.num_layers = num_layers
        self.num_kvh = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.device = device
        shape = (num_layers,num_blocks,num_kv_heads,block_size,head_dim)
        self.k_pool = torch.zeros(shape,dtype=dtpye,device=device)
        self.v_pool = torch.zeros_like(self.k_pool)
        self.free_blocks = list(range(num_blocks))
        self.tables = {}

    def add_seq(self, seq_id):
        assert seq_id not in self.tables,"该序列id已存在"
        self.tables[seq_id] = []

    def free_seq(self, seq_id):
        """页表删除, 物理块回池. 多轮对话的会话close时也走这里"""
        self.free_blocks.extend(self.tables.pop(seq_id))
    
    @property
    def num_free_blocks(self):
        return len(self.free_blocks)

    def ensure_pages(self, seq_id, end_pos):
        """保证逻辑位置 [0, end_pos) 都有物理页可写. 返回本次新分配的块数"""
        table = self.tables[seq_id]
        new = (end_pos + self.block_size - 1) // self.block_size - len(table)
        for _ in range(new):
            assert self.free_blocks,"内存块没有了"
            table.append(self.free_blocks.pop())
        return new
    
    # ---------- 页表查询 ----------
    def padded_tables(self,cache_ids):
        """给出要查询的seqid,返回经过填充的[B,max_L]页表张量"""
        max_num_block = max(len(self.tables[s])for s in cache_ids)
        tables = torch.zeros(len(cache_ids),max_num_block,dtype=torch.long,device=self.device)
        for b, s in enumerate(cache_ids):
            tables[b, :len(self.tables[s])] = torch.tensor(self.tables[s], device=self.device)
        return tables

    def write_lookup(self, cache_ids, seqid_of_tok, pos):
        """写路径: 每个新token的(物理块号, 块内偏移), 各 [ΣT]"""
        tables = self.padded_tables(cache_ids)#tables:[B,max_cache],第二维是每个batch对应的逻辑对物理页表
        block = tables[seqid_of_tok, pos // self.block_size]#block:[ΣT],里面是每个token对应的物理块
        return block, pos % self.block_size#返回的是一个元组列表，分别对应物理块及偏移量

    def read_idx(self, cache_ids, total_lens):
        """读路径: 每条序列整个KV的(块号,偏移)索引. 每步算一次, 所有层共用
        total_lens: [B] = num_cached + num_pending (含本步新token, 因为先写后读)"""
        tables = self.padded_tables(cache_ids)#tables:[B,max_nb]
        B, max_L = len(cache_ids), int(total_lens.max())
        pos = torch.arange(max_L,device=self.device)
        pos_c = torch.minimum(pos[None, :].expand(B, max_L),(total_lens - 1)[:, None])#pos_c:[B,max_L]minimum是逐元素对比取小，expand是扩展复制为[B,max_L]
        rows = torch.arange(B, device = self.device)[:, None]#rows:[B,1]
        block = tables[rows, pos_c // self.block_size]#block:[B,max_L] rows广播为[B,max_L]
        offset = pos_c % self.block_size#offset:[B,max_L]
        mask = pos[None, :] < total_lens[:, None]#mask:[B,max_L]bool
        return block, offset, mask
    
# ---------- 写cache: scatter ----------
    def write(self, layer, k, v, block, offset):
        """k,v: [ΣT, H_kv, D]; blk,off: [ΣT]
        一次索引操作写完本层所有序列的所有新token"""
        self.k_pool[layer, block, :, offset, :] = k  # → [ΣT, H_kv, D]
        self.v_pool[layer, block, :, offset, :] = v

# ---------- 读cache: gather ----------
    def read(self, layer, block, offset):
        """blk,off: [B, max_L] → 稠密 K,V: [B, H_kv, max_L, D]"""
        k = self.k_pool[layer, block, :, offset, :]  # [B, max_L, H_kv, D]
        v = self.v_pool[layer, block, :, offset, :]
        return k.transpose(1, 2), v.transpose(1, 2)