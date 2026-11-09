#kvcache的类模块
import torch
from collections import OrderedDict
class PagedKVCache:
    def __init__(self,num_layers,num_kv_heads,head_dim,num_blocks,block_size,dtype,device):
        self.num_layers = num_layers
        self.num_kvh = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.total_block_num = num_blocks
        self.device = device
        shape = (num_layers,num_blocks,num_kv_heads,block_size,head_dim)
        self.k_pool = torch.zeros(shape,dtype=dtype,device=device)
        self.v_pool = torch.zeros_like(self.k_pool)
        self.free_blocks = list(range(num_blocks))
        self.tables = {}
        self.evictable = OrderedDict() #里面的block一定是rc==0的且有hash的
        self.hash_to_block = {} #满块才给予hash登记
        self.block_to_hash = {}
        self.rc = [0] * num_blocks #用来记录每个块的引用次数
        self.qmax = {torch.int8: 127.0, torch.float8_e4m3fn: 448.0}.get(dtype)
        if self.qmax:
            shp = (num_layers, num_blocks, num_kv_heads, block_size)   # 比 KV 少最后一维
            self.k_scale = torch.ones(shp, dtype=torch.float32, device=device)
            self.v_scale = torch.ones_like(self.k_scale)
    @property
    def num_free_blocks(self):
        return len(self.free_blocks)

    @property
    def num_evict_blocks(self):
        return len(self.evictable)
    
    def add_seq(self, seq_id):
        assert seq_id not in self.tables,"该序列id已存在"
        self.tables[seq_id] = []

    def free_seq(self, seq_id):
        """页表删除, 物理块回池. 多轮对话的会话close时也走这里"""
        for block in self.tables.pop(seq_id):
            self.release(block)

    def alloc(self):
        if self.free_blocks:return self.free_blocks.pop()
        if self.evictable:
            block, _ = self.evictable.popitem(last=False)#LRU;popitem弹出并删除一个键值对,参数决定是从头开始弹
            key = self.block_to_hash.pop(block, None)#即将要撤hash，这里将数据从字典清除
            if key is not None:
                self.hash_to_block.pop(key, None)
            return block
        raise RuntimeError("块耗尽")

    def release(self, block):
        self.rc[block] -= 1
        if self.rc[block] == 0:
            if block in self.block_to_hash:                        # rc==0 且有复用价值
                self.evictable[block] = None
            else:                                       # rc==0 但没缓存价值也就是非满块无hash登记的
                self.free_blocks.append(block)

    def reset(self):
        """benchmark 用: 清回初始状态, 让每轮的起点一致"""
        self.free_blocks = list(range(self.total_block_num))
        self.rc = [0] * self.total_block_num
        self.tables.clear()
        self.evictable.clear()
        self.hash_to_block.clear()
        self.block_to_hash.clear()
    
    def block_key(self, prev_key, tokens):
        #tokens转为tuple是因为list不可hash，prev_key是上一个块的key，下一个块的键的生成依赖
        #上一个块就可以保证相同内容不同位置的键不一样，hash()求的是(prev_key, tuple(tokens))这个元组的键
        return hash((prev_key, tuple(tokens)))     # 第一块 prev_key = None

    def ensure_pages(self, seq_id, end_pos):
        """保证逻辑位置 [0, end_pos) 都有物理页可写. 返回本次新分配的块数"""
        table = self.tables[seq_id]
        new = (end_pos + self.block_size - 1) // self.block_size - len(table)
        for _ in range(new):
            block = self.alloc()
            table.append(block)
            self.rc[block] = 1 #这时还不知道是不是满块，所以不进行hash登记
        return new

    def maybe_cow(self, seq_id, pos):
        table = self.tables[seq_id]
        block_idx = pos // self.block_size
        block = table[block_idx]
        if self.rc[block] > 1:
            new = self.alloc()
            self.k_pool[:, new] = self.k_pool[:, block]
            self.v_pool[:, new] = self.v_pool[:, block]
            self.rc[block] -= 1
            self.rc[new] = 1
            table[block_idx] = new
 
    def try_prefix_match(self, tokens):
        """此函数不进行元数据的修改只是返回匹配的数据"""
        key, blocks, matched_num = None, [], 0
        for i in range(0, len(tokens) - len(tokens) % self.block_size, self.block_size):
            key = self.block_key(key, tokens[i:i+self.block_size])
            block = self.hash_to_block.get(key)
            if block == None:break
            blocks.append(block)
            matched_num += self.block_size
        return blocks, matched_num

    def sure_prefix_match(self, blocks):
        """此函数必须搭配try_prefix_match()使用，是用来处理元数据的"""
        for block in blocks:
            #因为这里的block一定是有hash才能被match的，所以直接通过判0可以直接判断是否在evictable里
            if self.rc[block] == 0:
                self.evictable.pop(block, None)
            self.rc[block] += 1
    
    # ---------- 页表查询 ----------
    def padded_tables(self,cache_ids):
        """给出要查询的seqid,返回经过填充的[B,max_table_num]页表张量"""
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
        tables = self.padded_tables(cache_ids)#tables:[B,max_table_num]
        B, max_L = len(cache_ids), int(total_lens.max())
        pos = torch.arange(max_L,device=self.device)#[max_L]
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
        kq, ks = self.quant(k)
        vq, vs = self.quant(v)
        self.k_pool[layer, block, :, offset, :] = kq.to(self.k_pool.dtype)  # → [ΣT, H_kv, D]
        self.v_pool[layer, block, :, offset, :] = vq.to(self.v_pool.dtype)
        self.k_scale[layer, block, :, offset] = ks # [ΣT, H]，和 KV 索引用同一套 block/offset
        self.v_scale[layer, block, :, offset] = vs

    def quant(self, x):
        """x: [ΣT, H_kv, D]"""
        amax = x.abs().amax(-1, keepdim=True)
        #amax就是把指定维度的最大值求出来，多个维度可以直接压平,clamp_min是为了下一步防除零
        scale = (amax.float() / self.qmax).clamp_min(1e-8) # [ΣT, H, 1]
        quant = (x / scale).round().clamp(-self.qmax, self.qmax).to(self.k_pool.dtype)
        #round把小数变成最接近的整数,在0.5的地方就是取到最近的偶数
        return quant, scale.squeeze(-1) # [ΣT,H,D], [ΣT,H]

    def hash_register(self, meta):
        seq = meta.seqs[0]
        for real_block, offset, seqid, pos in zip(meta.new_block, meta.new_offset, meta.seq_of_tok, meta.pos):
            if offset == self.block_size - 1:
                #每个序列的token都是挨在一起的，具有局部性，换序列的时候再遍历
                if seq.seq_id != seqid:
                    for s in meta.seqs:
                        if s.seq_id == seqid:
                            seq = s
                            break
                prev_key = seq.block_keys[-1] if seq.block_keys else None
                key = self.block_key(prev_key, seq.tokens[pos - self.block_size + 1:pos + 1])
                seq.block_keys.append(key)
                self.block_to_hash[real_block] = key
                self.hash_to_block[key] = real_block

# ---------- 读cache: gather ----------
    def read(self, layer, block, offset):
        """blk,off: [B, max_L] → 稠密 K,V: [B, H_kv, max_L, D]"""
        k = self.k_pool[layer, block, :, offset, :].transpose(1, 2)  # [B, max_L, H_kv, D]
        v = self.v_pool[layer, block, :, offset, :].transpose(1, 2)
        if self.qmax:
            ks = self.k_scale[layer, block, :, offset].transpose(1, 2)
            vs = self.v_scale[layer, block, :, offset].transpose(1, 2)
            k = k * ks[..., None].to(torch.bfloat16)# [B,max_L,H,1] 广播到 [B,max_L,H,D]
            v = v * vs[..., None].to(torch.bfloat16)
        return k, v