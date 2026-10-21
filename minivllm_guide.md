# Mini-vLLM 实现指南：PagedAttention + Continuous Batching + 多轮对话

基于你已有的 `batch_decode.py`（手写前向 + 矩形 KV cache）往上改。
目标架构就是你画的那张图，本文把它拆成 6 个模块，**自底向上做，每个模块做完都有独立的测试可以跑绿再进下一个**。

---

## 0. 你的架构图 → 模块映射

```
调度器              → scheduler.py     (M4)
摊平层              → meta.py          (M2)
页分配 ensure_pages → paged_cache.py   (M1, 由调度器调用)
页表查询 blk_ids    → paged_cache.py   (M1, 由摊平层调用)
前向 + RoPE(pos)    → forward_flat.py  (M3)
分页KV cache 写/读  → paged_cache.py   (M1)
采样                → engine.py        (M4, 直接搬你现有的 sample_next)
账本推进            → engine.py step() (M4)
```

**注意**：图里"页分配/页表查询"画在中间，但**代码要从 M1（cache）开始写**——因为 M2 摊平层和 M3 前向都围绕它定义的数据布局（blk/off）展开，它也是唯一能不依赖模型就单独测试的模块。

先建立 5 个核心认知，后面所有设计都从这来：

1. **统一 prefill 和 decode**：一条序列一步要处理的"新 token 数" T_new，prefill 时 >1，decode 时 =1。
   两者走**同一条代码路径**（摊平 → 前向 → 采样），不再像你现在 `batch_decode.py` 里 prefill/decode 两个分支各写一遍。
2. **摊平消灭 padding**：现在的矩形 cache `[B, max_len]` 被迫 left-padding + pad mask + alive mask 一堆补丁。
   摊平成 `[ΣT]` 后没有 padding，pad 相关的代码全部删掉。
3. **PagedAttention = 两级地址映射**：逻辑位置 p →（页表[p // block_size] 号物理块, 第 p % block_size 个槽）。
   写是 scatter（按 blk/off 索引写进块池），读是 gather（按 blk/off 拼回稠密张量）。
4. **先写后读**：新 token 的 K/V 要先 scatter 进块池、再 gather 出来做 attention——因为因果注意力里新 token 要看到自己（以及同序列里比它早的新 token）。
5. **pos 是多轮对话的唯一真相来源**：cache 里只存 K/V 不存位置；RoPE 位置由 `pos = 序列内全局下标` 决定。
   第二轮对话只要 pos 接着上一次涨，旧 KV 就仍然正确——这就是"会话 = 常驻 Sequence，只 prefill 增量"能成立的原因。

---

## 1. 实现顺序总表

| 顺序 | 模块 | 依赖 | 验收标准（测绿才算完） | 预估行数 |
|---|---|---|---|---|
| M0 | 数据结构 config + Sequence | 无 | — | 30 |
| M1 | PagedKVCache 页池+页表 | M0 | scatter→gather roundtrip 与稠密 cache 逐元素相等 | ~80 |
| M2 | 摊平层 build_step_meta | M1 | 手工构造两条序列，核对 flat/pos/cu/页索引每个值 | ~50 |
| M3 | forward_flat 前向 | M1,M2 | **与 HF generate greedy 逐 token 全等**（先 B=1，再 B=4） | ~90 |
| M4 | Scheduler + Engine | M1~M3 | 长短 prompt 陆续完成互不阻塞；生成中途塞进新序列能正常跑 | ~100 |
| M5 | Session 多轮对话 | M4 | "我叫小明" → "我叫什么" 能答对；第二轮不重新 prefill 旧上下文 | ~50 |

为什么是这个顺序：cache 定义数据布局 → 摊平层只做索引算术 → 前向是"把你 `batch_decode.py` 的层循环搬到 flat 坐标系" → 调度器纯簿记 → 多轮对话几乎是免费的（调度器眼里第二轮 prompt 就是一条"中途加入的序列"）。

建议文件布局（也可以全塞一个文件里，按注释分节）：

```
paged_cache.py  meta.py  forward_flat.py  scheduler.py  engine.py  session.py
test_cache.py   test_meta.py  test_forward.py  test_scheduler.py  demo_chat.py
```

---

## 2. M0：基础数据结构

```python
# sequence.py
import itertools
from dataclasses import dataclass, field

_seq_counter = itertools.count()

@dataclass
class Sequence:
    tokens: list                        # 完整逻辑token流: prompt + 已生成
    num_cached: int = 0                 # 账本: 前 num_cached 个token已写入KV cache
    output_ids: list = field(default_factory=list)
    finished: bool = False
    keep_cache: bool = False            # 会话序列=True: 回合结束只离开running, 页表保留到close()
    seq_id: int = field(default_factory=lambda: next(_seq_counter))

    @property
    def num_pending(self) -> int:       # 本步要进模型的新token数
        return len(self.tokens) - self.num_cached
```

**解释**：整个系统只有一个账本——`num_cached`。
- `len(tokens) - num_cached = num_pending`：还没进 cache 的部分，就是本步的 T_new；
- 每步 forward 结束后 `num_cached = len(tokens)`，然后采样的新 token append 进 `tokens`（它此时还没进 cache，天然成为下一步的 decode token）。

你草稿里 `write_pos` 放在 cache 里、`Sequence` 又一份状态，两处容易漂移——**账本只留这一份**，cache 只管"页"，不记"写到哪了"。

```python
# config 参数（给个数量级感受）
block_size = 16      # 每物理块放几个token（vLLM 默认16）
num_blocks = 512     # 块池大小；对Qwen2.5-0.5B显存 ≈ 512*24层*2(KV)*2头*16*64*2B ≈ 96MB
max_seqs    = 8      # 同时在跑的序列上限
```

---

## 3. M1：PagedKVCache —— 整个项目的心脏

### 3.1 数据布局

```
k_pool/v_pool: [num_layers, num_blocks, H_kv, block_size, head_dim]
tables: seq_id -> [块号, 块号, ...]   按逻辑顺序排列的物理块号（页表）

逻辑位置 p（序列内第p个token）→ 物理位置（tables[p//bs] 号块, p%bs 号槽）
```

用虚拟内存类比：序列只看到连续的逻辑 token 流，物理块散落在池子任何位置。
例：block_size=4，序列 S 长 9，页表 `[7, 2, 5]`：

```
token 0..3 → 块7 槽0..3
token 4..7 → 块2 槽0..3
token 8    → 块5 槽0
```

这样设计带来的能力：**序列长度按需增长（1 块 = 16 token 粒度）、不同长度序列共存零浪费、结束即还块**——对比你现在的 `[B, max_len]` 矩形预分配（12K token/条 × B 条，无论实际多短）。

K/V 分池、layer 放 dim0（而不是你草稿的 `[num_blocks, L, 2, H, bs, D]` 一坨）：写/读的索引式更干净，且真实 vLLM 就是按层分的池，将来换 paged kernel 时接口对得上。

### 3.2 完整代码

```python
# paged_cache.py
import torch

class PagedKVCache:
    def __init__(self, num_layers, num_kv_heads, head_dim, num_blocks, block_size, dtype, device):
        self.L, self.H, self.D, self.bs = num_layers, num_kv_heads, head_dim, block_size
        self.device = device
        shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        self.k_pool = torch.zeros(shape, dtype=dtype, device=device)   # 注意: 你草稿漏了dtype/device,默认float32+CPU
        self.v_pool = torch.zeros_like(self.k_pool)
        self.free_blocks = list(range(num_blocks))   # 空闲物理块
        self.tables = {}                             # seq_id -> [物理块号...]（页表）

    # ---------- 序列生命周期 ----------
    def add_seq(self, seq_id):
        assert seq_id not in self.tables
        self.tables[seq_id] = []

    def free_seq(self, seq_id):
        """页表删除, 物理块回池. 多轮对话的会话close时也走这里"""
        self.free_blocks.extend(self.tables.pop(seq_id))

    def num_free(self):
        return len(self.free_blocks)

    # ---------- 页分配 ----------
    def ensure_pages(self, seq_id, end_pos):
        """保证逻辑位置 [0, end_pos) 都有物理页可写. 返回本次新分配的块数"""
        table = self.tables[seq_id]
        new = (end_pos + self.bs - 1) // self.bs - len(table)   # ceil除法: 缺几块补几块
        for _ in range(new):
            assert self.free_blocks, "块耗尽: v1直接失败, 进阶版在这里做抢占"
            table.append(self.free_blocks.pop())
        return new

    # ---------- 页表查询 ----------
    def _padded_tables(self, cache_ids):
        """各序列页表pad成 [B, max_nb] LongTensor, 才能用张量索引(你草稿里 dict[tensor] 是行不通的)"""
        max_nb = max(len(self.tables[s]) for s in cache_ids)
        tbl = torch.zeros(len(cache_ids), max_nb, dtype=torch.long, device=self.device)
        for b, s in enumerate(cache_ids):
            tbl[b, :len(self.tables[s])] = torch.tensor(self.tables[s], device=self.device)
        return tbl

    def write_lookup(self, cache_ids, seq_of_tok, pos):
        """写路径: 每个新token的(物理块号, 块内偏移), 各 [ΣT]"""
        tbl = self._padded_tables(cache_ids)              # [B, max_nb]
        blk = tbl[seq_of_tok, pos // self.bs]             # [ΣT]  逻辑位置→物理块
        return blk, pos % self.bs

    def read_idx(self, cache_ids, total_lens):
        """读路径: 每条序列整个KV的(块号,偏移)索引. 每步算一次, 所有层共用
        total_lens: [B] = num_cached + num_pending (含本步新token, 因为先写后读)"""
        tbl = self._padded_tables(cache_ids)              # [B, max_nb]
        B, max_L = len(cache_ids), int(total_lens.max())
        pos = torch.arange(max_L, device=self.device)
        pos_c = torch.minimum(pos[None, :].expand(B, max_L),
                              (total_lens - 1)[:, None])  # 越界位置clamp到末位, 靠mask丢弃
        rows = torch.arange(B, device=self.device)[:, None]
        blk = tbl[rows, pos_c // self.bs]                 # [B, max_L]
        off = pos_c % self.bs
        mask = pos[None, :] < total_lens[:, None]         # [B, max_L] 有效key掩码
        return blk, off, mask

    # ---------- 写cache: scatter ----------
    def write(self, layer, k, v, blk, off):
        """k,v: [ΣT, H_kv, D]; blk,off: [ΣT]
        一次索引操作写完本层所有序列的所有新token"""
        self.k_pool[layer, blk, :, off, :] = k            # → [ΣT, H_kv, D]
        self.v_pool[layer, blk, :, off, :] = v

    # ---------- 读cache: gather ----------
    def read(self, layer, blk, off):
        """blk,off: [B, max_L] → 稠密 K,V: [B, H_kv, max_L, D]"""
        k = self.k_pool[layer, blk, :, off, :]            # [B, max_L, H_kv, D]
        v = self.v_pool[layer, blk, :, off, :]
        return k.transpose(1, 2), v.transpose(1, 2)
```

### 3.3 逐点解释

- **ensure_pages 的 deficit 思想**：`需要块数 ceil(end_pos/bs) − 已有块数 len(table)`，缺几块补几块。你草稿里 `need - write_pos//bs` 把"token 数"和"块数"混在一起了，而且 `write_pos` 是 token 计数还要再除 bs——用 `len(table)` 做已有块数就天然没错位。
- **write 是 scatter**：`k_pool[layer, blk, :, off, :] = k`，高级索引里两个张量下标 `blk`/`off` 与 k 的前导维一一对应，每对 (blk,off) 唯一，无冲突写。这一行替代了整个"按 batch 循环写 cache"。
- **read_idx 每步一次、全层共用**：位置索引只和序列长度有关，和层无关——在 M2 里算好传给 M3 的层循环，24 层复用同一份索引。
- **clamp + mask 的配合**：`pos_c = min(pos, total_len-1)` 保证索引永远落在合法页内（不会读到 pad 出来的 0 号块），越界槽位最后由 `key_mask` 在 softmax 前屏蔽。

### 3.4 单元测试（先跑绿这个，再往下走）

```python
# test_cache.py
import torch
from paged_cache import PagedKVCache

def test_roundtrip():
    torch.manual_seed(0)
    L, Hkv, D, bs, NB = 2, 2, 8, 4, 6
    cache = PagedKVCache(L, Hkv, D, NB, bs, torch.float32, "cpu")
    lens = {0: 5, 1: 3}                       # 两条序列, 长度故意跨块(5>4)
    for sid, n in lens.items():
        cache.add_seq(sid); cache.ensure_pages(sid, n)
    toks = [(sid, p) for sid, n in lens.items() for p in range(n)]
    seq_of_tok = torch.tensor([t[0] for t in toks])
    pos        = torch.tensor([t[1] for t in toks])
    blk, off = cache.write_lookup(list(lens), seq_of_tok, pos)
    k, v = torch.randn(len(toks), Hkv, D), torch.randn(len(toks), Hkv, D)
    for li in range(L):
        cache.write(li, k, v, blk, off)       # scatter

    total = torch.tensor(list(lens.values()))
    rb, ro, mask = cache.read_idx(list(lens), total)
    assert mask.all()                          # 本测试没有越界槽
    for li in range(L):
        K, V = cache.read(li, rb, ro)          # gather
        for b, n in enumerate(lens.values()):
            for p in range(n):                 # 手工按写入顺序重排, 应逐元素相等
                row = toks.index((b, p))
                assert torch.equal(K[b, :, p, :], k[row])
                assert torch.equal(V[b, :, p, :], v[row])

def test_alloc_free():
    cache = PagedKVCache(1, 1, 4, 4, 4, torch.float32, "cpu")
    cache.add_seq(0); cache.add_seq(1)
    assert cache.ensure_pages(0, 9) == 3       # 9个token需要ceil(9/4)=3块
    assert cache.ensure_pages(0, 9) == 0       # 已够, 不再分配(deficit=0)
    assert cache.ensure_pages(1, 5) == 2
    assert cache.num_free() == 0
    cache.free_seq(0)
    assert cache.num_free() == 3               # 块回池
```

---

## 4. M2：摊平层 build_step_meta

### 4.1 它到底在算什么（一个具体例子）

本步三条序列混合：S0 prefill 5 个新 token，S1 decode 1 个，S2 prefill 3 个（S2 已有 2 个 token 在 cache）：

```
flat_tokens = [s0的5个新token, s1的1个, s2的3个]     ΣT=9
pos         = [ 4  5  6  7  8 | 9 | 2 3 4 ]         各自序列内的全局位置(RoPE用)
seq_of_tok  = [ 0  0  0  0  0 | 1 | 2 2 2 ]
cu_seqlens  = [ 0, 5, 6, 9 ]                        按序列切段
last_idx    = [ 4, 5, 8 ]                           各序列末token→采样取这三行
```

**prefill 和 decode 在同一批里**——这就是 continuous batching 的数据形态。没有任何 padding，没有 pad mask，没有 alive mask。

### 4.2 代码

```python
# meta.py
import torch
from dataclasses import dataclass

@dataclass
class StepMeta:
    seqs: list                     # 本步的Sequence对象, 按running顺序
    flat_tokens: torch.Tensor      # [ΣT]
    pos: torch.Tensor              # [ΣT]  RoPE位置
    seq_of_tok: torch.Tensor       # [ΣT]
    cu_seqlens: torch.Tensor       # [B+1]
    new_blk: torch.Tensor          # [ΣT]  写cache用(每token的物理块号/偏移)
    new_off: torch.Tensor
    read_blk: torch.Tensor         # [B, max_L] 读cache用(全层共用)
    read_off: torch.Tensor
    key_mask: torch.Tensor         # [B, max_L]
    last_idx: torch.Tensor         # [B]

def build_step_meta(seqs, cache):
    dev = cache.device
    B = len(seqs)
    t_new = torch.tensor([s.num_pending for s in seqs], device=dev)

    seq_of_tok = torch.repeat_interleave(torch.arange(B, device=dev), t_new)
    cu = torch.zeros(B + 1, dtype=torch.long, device=dev)
    cu[1:] = torch.cumsum(t_new, 0)
    flat_tokens = torch.tensor(sum((s.tokens[s.num_cached:] for s in seqs), []),
                               dtype=torch.long, device=dev)
    pos = torch.cat([torch.arange(s.num_cached, len(s.tokens), device=dev) for s in seqs])

    cache_ids = [s.seq_id for s in seqs]               # 页分配已由调度器提前做完
    new_blk, new_off = cache.write_lookup(cache_ids, seq_of_tok, pos)
    total = torch.tensor([len(s.tokens) for s in seqs], device=dev)
    read_blk, read_off, key_mask = cache.read_idx(cache_ids, total)
    return StepMeta(seqs, flat_tokens, pos, seq_of_tok, cu,
                    new_blk, new_off, read_blk, read_off, key_mask, cu[1:] - 1)
```

**解释**：这里就是你图里"摊平层"那个框，全是索引算术，没有任何模型权重。注意 `total = len(s.tokens)`（不是 `num_cached`）——因为读路径包含本步新写入的 token（先写后读）。`repeat_interleave`/`cumsum` 的用法和你 `batch_decode.py` 的 `append_prefill` 里那套完全同源，只是从"还原 padding 前的位置"变成了"构造 flat 布局"。

测试：手工构造 2 条 Sequence（一条 num_cached=4/pending=5，一条 num_cached=9/pending=1），逐项 assert 上面例子的每个值。

---

## 5. M3：forward_flat 前向

### 5.1 层内顺序（最容易搞错的一处）

```
q/k/v投影 → RoPE(pos) → ① cache.write(scatter新KV) → ② cache.read(gather全量KV) → SDPA → o_proj → MLP
```

先写后读，gather 出来的 max_L 长度才是 `num_cached + num_pending`，attention 里新 token 才能看到自己和前面的新 token。你草稿把"写 cache"放到 attention 之后/之外，是这个设计里最容易踩的坑。

### 5.2 代码

```python
# forward_flat.py
import torch
import torch.nn.functional as F

def rope_flat(q, k, pos, inv_freq, half):
    """和你 batch_decode.py 的 RoPE 同款, 只是 batch维 换成了 flat维
    q,k: [ΣT, H, D]; pos: [ΣT]"""
    f = pos.float()[:, None] * inv_freq[None, :]          # [ΣT, D/2]
    emb = torch.cat([f, f], -1)                           # [ΣT, D]
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)
    rot = lambda t: torch.cat([-t[..., half:], t[..., :half]], -1)
    return cos[:, None] * q + sin[:, None] * rot(q), \
           cos[:, None] * k + sin[:, None] * rot(k)

@torch.no_grad()
def forward_flat(engine, meta):
    hf = engine.model.model                               # Qwen2ForCausalLM → Qwen2Model
    cache = engine.cache
    nq, nkv, dh = engine.n_heads, engine.n_kvheads, engine.d_head
    inv_freq = hf.rotary_emb.inv_freq.detach().float().to(cache.device)

    x = hf.embed_tokens(meta.flat_tokens)                 # [ΣT, C]  摊平/embed, 无需padding
    rep = nq // nkv                                       # GQA组大小 (Qwen2.5-0.5B: 14/2=7)
    for li, layer in enumerate(hf.layers):
        sa, mlp = layer.self_attn, layer.mlp
        h = layer.input_layernorm(x)
        q = (h @ sa.q_proj.weight.T + sa.q_proj.bias).view(-1, nq,  dh)
        k = (h @ sa.k_proj.weight.T + sa.k_proj.bias).view(-1, nkv, dh)
        v = (h @ sa.v_proj.weight.T + sa.v_proj.bias).view(-1, nkv, dh)
        q, k = rope_flat(q, k, meta.pos, inv_freq, dh // 2)

        cache.write(li, k, v, meta.new_blk, meta.new_off)      # ① 先写
        K, V = cache.read(li, meta.read_blk, meta.read_off)    # ② 后读 [B, nkv, max_L, D]
        K, V = K.repeat_interleave(rep, 1), V.repeat_interleave(rep, 1)   # GQA展开(见5.3)

        attn_out = torch.empty_like(x)
        for b, s in enumerate(meta.seqs):                # v1: 逐序列SDPA, B很小够用(见5.3)
            t0, t1 = int(meta.cu_seqlens[b]), int(meta.cu_seqlens[b + 1])
            q_b = q[t0:t1].transpose(0, 1)[None]         # [1, nq, T_b, dh]
            Lc, Tq = s.num_cached, t1 - t0
            j = torch.arange(K.shape[2], device=x.device)
            # 因果: 第i个新token能看到key j ⟺ j <= Lc + i (decode时Tq=1退化为 j<=Lc)
            causal = j[None, :] <= Lc + torch.arange(Tq, device=x.device)[:, None]
            amask = (meta.key_mask[b] & causal)[None, None]   # [1,1,T_b,max_L] bool
            o = F.scaled_dot_product_attention(q_b, K[b:b+1], V[b:b+1], attn_mask=amask)
            attn_out[t0:t1] = o[0].transpose(0, 1).reshape(t1 - t0, -1) @ sa.o_proj.weight.T
        x = x + attn_out                                 # 残差
        h = layer.post_attention_layernorm(x)
        x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))
    x = hf.norm(x)
    return x @ engine.model.lm_head.weight.T             # [ΣT, vocab]
```

**注意这里消失了的代码**：pad mask、alive mask、`logits[~alive]=-inf` 的补丁、left-padding、`key_pad_masks`——全都不需要了。因果 mask 从"完整 T×T 下三角"变成一条一行公式 `j <= Lc + i`，因为 KV 是"cache 前缀 + 本步新 token"拼接的。

### 5.3 三个说明

- **GQA**：`repeat_interleave` 是照搬你现在的写法，直观但每层多两次拷贝；torch≥2.5 的 SDPA 可以直接 `enable_gqa=True` 省掉。
- **逐序列 SDPA 循环**：v1 用它是为了正确性优先（B≤8 时 24 层 × B 次小 kernel，能跑但不是最快）。跑通后有个 10 行的 fast-path：decode 序列 Tq 全是 1，可以按 `t_new==1` 把它们挑出来**一次** SDPA（q `[B_d, nq, 1, dh]` 对 K `[B_d, nq, max_L, dh]`，mask 只要 key_mask），只剩 prefill 序列走循环。进阶还可以直接换 `flash_attn_with_kvcache(page_table=...)`——它原生吃页表，我们的 `tables` 布局就是按它的接口设计的。
- **`key_mask & causal` 是不是冗余？** 在这个构造下数学上确实冗余：causal 上界 `Lc+(Tq−1)=total_len−1` 永远够不到垃圾列，所以 `causal & key_mask == causal`。但建议保留，理由：① causal 的正确性全押在 `+Lc` 这个 offset 上（带 cache 的 prefill 最经典的 bug 点），两个由不同测试独立验证过的 mask AND 起来是零成本保险；② decode fast-path（§9 第 1 条）没有逐行 causal，key_mask 单独担当，它反正必须存在且正确；③ 语义分工——`&` 读作"真实存在 且 不在未来"，以后加 sliding window、eviction 之类的约束都是往这个 `&` 里添项。顺带，外层 `[None, None]` 是把 `[T_b, max_L]` 抬成 `[1, 1, T_b, max_L]`，显式声明 batch/head 维共享同一张 mask（`[T_b, max_L]` 直接传也能靠尾部广播工作，但显式写死不依赖"恰好"）。

### 5.4 对拍测试（本项目的金标准）

```python
# test_forward.py
cfg = MiniConfig()
eng = MiniVLLM(cfg)

# ① B=1: greedy 必须和 HF generate 逐 token 全等
prompt = "介绍一下长城。"
mine  = eng.generate([prompt], max_new_tokens=32)[0]
enc   = eng.tok(prompt, return_tensors="pt").to(eng.cfg.device)
#    坑: generate()会自动加载模型自带的generation_config.json
#    (Qwen2.5-Instruct: do_sample=True, temperature=0.7, top_k=20, top_p=0.8,
#     repetition_penalty=1.1)。do_sample=False会覆盖采样三件套,
#     但repetition_penalty=1.1依然生效——它给上下文里出现过的token的logits除以1.1
#     之后再argmax; 而你的引擎输出原始logits。规则不对齐, 对拍必挂且死得莫名其妙
#     (症状: 长前缀逐token一致, 恰在上下文token与高票token近平局处分岔)。
#    显式repetition_penalty=1.0才是纯greedy对比。
ref   = eng.model.generate(**enc, max_new_tokens=32, do_sample=False,
                           repetition_penalty=1.0)
ref_s = eng.tok.decode(ref[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
assert mine == ref_s, f"\nmine={mine!r}\n ref={ref_s!r}"

# ② B=4 不同长度: 左padding下HF对拍, 4条都要全等
#    (bf16下若长前缀一致、仅在近平局处偶发分岔属内核噪声; 换fp32对拍应完全相等)
```

greedy 全等一旦成立，你的分页 cache、摊平、前向、账本就**全部同时被验证**了——这是整个项目最重要的一个测试。

顺带两个现象，都是模型行为不是 bug：
- **纯 greedy 会复读**：对拍通过后把 max_new_tokens 放大（如320），两边的输出会一起进入死循环（同一句原样复读）。机制：某段已生成文本会抬高风险里它自己的续写概率，greedy 每步确定性选最高分，就掉进不动点循环，0.5B 小模型尤其严重，且掉不掉循环对舍入噪声都极其敏感（混沌）。Qwen2.5-Instruct 出厂默认 `repetition_penalty=1.1`（+do_sample/temp0.7）就是防这个的"拐杖"；对拍时拆掉拐杖看到的是裸贪心的本性。想要不复读的输出，就在引擎里实现 repetition penalty 或温度采样。
- **bf16 下两边会在某步分岔、之后走向完全不同的文本**：不同 attention 内核舍入不同，在 logits 近平局处翻转 argmax，之后 greedy 轨迹混沌发散——可能一条掉循环另一条暂时没掉，但这不代表谁更对。验收对拍一律用 fp32；bf16 留给性能和体验测试。

---

## 6. M4：Scheduler + Engine

### 6.1 Scheduler

```python
# scheduler.py
from collections import deque

class Scheduler:
    def __init__(self, cache, max_seqs):
        self.cache, self.max_seqs = cache, max_seqs
        self.waiting, self.running = deque(), []

    def add(self, seq):
        self.waiting.append(seq)

    def _try_admit(self):
        """continuous batching 的入口: 谁完成就补谁, running里的序列丝毫不受打扰
        不变量: waiting里永远是裸序列(num_cached=0, 无页表, tokens全部待处理),
        所以need按整条prompt预留; 跑过推理的序列住在running里, 由schedule()的
        ensure_pages增量补页, 永远不会回到这里(抢占入队前也必须先清状态, 见§9第4条)"""
        avail = self.cache.num_free()                  # 关键: 累计扣减, 不能每次都在 num_free() 上比较
        while self.waiting and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            need = (len(seq.tokens) + self.cache.bs - 1) // self.cache.bs
            if need > avail:
                break                                  # 块不够就不放行(预留整条prompt)
            avail -= need                              # ← 把刚答应出去的块从可用量里扣掉
            seq = self.waiting.popleft()
            self.cache.add_seq(seq.seq_id)
            self.running.append(seq)

    def schedule(self):
        self._try_admit()
        for s in self.running:
            self.cache.ensure_pages(s.seq_id, len(s.tokens))   # 按deficit补页(含decode的1格)
        return self.running

    def drop_finished(self):
        """回合结束 != 序列销毁: 普通序列还块出系统; 会话序列(keep_cache)只离开
        running(让run_until_done能停), 页表原地保留等下一轮resume"""
        for s in [s for s in self.running if s.finished]:
            self.running.remove(s)
            if not s.keep_cache:
                self.cache.free_seq(s.seq_id)

    def resume(self, seq):
        """会话第二轮直接回running: 页表还在, 不走_try_admit那条裸序列通道"""
        assert seq.seq_id in self.cache.tables
        seq.finished = False        # ← 必须重置! 上一轮EOS时置的finished还在, 不重置的话
                                    #  本轮step一次后 drop_finished 立刻把它踢出running,
                                    #  run_until_done随即结束 → 第二轮只吐1个token
        self.running.append(seq)
```

### 6.2 Engine：step 就是把你的流程图走一遍

```python
# engine.py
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
    max_seqs: int = 8
    max_new_tokens: int = 128

class MiniVLLM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, torch_dtype=cfg.dtype, low_cpu_mem_usage=True).to(cfg.device).eval()
        c = self.model.config
        self.n_heads, self.n_kvheads = c.num_attention_heads, c.num_key_value_heads
        self.d_head = c.hidden_size // self.n_heads
        self.cache = PagedKVCache(len(self.model.model.layers), self.n_kvheads, self.d_head,
                                  cfg.num_blocks, cfg.block_size, cfg.dtype, cfg.device)
        self.sched = Scheduler(self.cache, cfg.max_seqs)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tok.eos_token_id}

    @torch.no_grad()
    def step(self):
        """你流程图的完整一巡"""
        seqs = self.sched.schedule()                    # 调度器 → 页分配(ensure_pages)
        if not seqs:
            return False
        meta = build_step_meta(seqs, self.cache)        # 摊平 → 页表查询
        logits = forward_flat(self, meta)               # 前向(内部: 写cache→attention读cache)
        nxt = self.sample(logits[meta.last_idx])        # cu_seqlens取末token → 采样(默认greedy)
        for b, s in enumerate(seqs):
            s.num_cached = len(s.tokens)                # 账本推进: 本步pending已全部进cache
            t = int(nxt[b])
            if t in self.eos_ids or len(s.output_ids) >= self.cfg.max_new_tokens:
                s.finished = True                       # 注意: EOS不append进tokens(见M5)
            else:
                s.tokens.append(t)                      # 新token留到下一步decode
                s.output_ids.append(t)
        self.sched.drop_finished()                      # 完成序列出running(普通序列还块; 会话序列保留页表)
        return True

    def run_until_done(self):
        while self.sched.running or self.sched.waiting:
            self.step()

    def generate(self, prompts, max_new_tokens=None):
        if max_new_tokens:
            old, self.cfg.max_new_tokens = self.cfg.max_new_tokens, max_new_tokens
        seqs = []
        for p in prompts:
            s = Sequence(tokens=list(self.tok(p)["input_ids"]))
            seqs.append(s); self.sched.add(s)
        self.run_until_done()
        if max_new_tokens:
            self.cfg.max_new_tokens = old
        return [self.tok.decode(s.output_ids, skip_special_tokens=True) for s in seqs]

    def sample(self, logits, temperature=0.0, top_k=30):
        """logits: [B, vocab] → [B]; 默认temperature=0即greedy(对拍/服务默认)。
        千万别把默认设成0.8: step()里不显式传温度的话, 引擎会变成随机采样,
        对拍永远对不上还很难看出来"""
        if temperature <= 0:
            return logits.argmax(-1)
        logits = logits.float() / temperature
        kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
        return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
```

### 6.3 continuous batching 到底在哪

三个位置，对照你原来的代码看：
1. `drop_finished()` 之后 `running` 出现空位，`_try_admit()` 立刻从 `waiting` 补——**不重跑任何老序列**。你原来的代码每个 `__call__` 重新建 cache、整批从 prefill 开始，批内最短的序列也要陪跑到最后。
2. 新序列进 `running` 后，它的 prefill 和老序列的 decode 在**同一个 step、同一个 flat batch** 里走（M2 的例子就是这种形态）。
3. EOS/长度上限的序列当步离开 running，普通序列的页表随即释放、显存立刻还给池子；会话序列（`keep_cache=True`）页表保留，供下一轮 `resume()` 复用（§7）。

测试要点：
- 4 条长度悬殊的 prompt，各自输出长度应符合各自 EOS 位置（对拍 ② 已覆盖）；
- 生成中途 `eng.sched.add(新seq)`，其余序列的输出和对拍结果依然全等；
- 结束后 `cache.num_free() == num_blocks`（无泄漏）。

### 6.4 三种驱动方式：为什么 Session 只能跑 batch-of-1

引擎真正的原语是 **`scheduler.add(seq)`（非阻塞提交）+ `step()`（推进一步）**。`generate` / `run_until_done` / `Session.chat` 都是**外壳**。区别全在"谁拥有 step 循环"：

```python
# ① 静态多batch(离线): 一次提交B条, 一起admit一起decode —— generate([...]) 已经是这个
eng.generate(["你好", "介绍一下长城。", "1+1=?"])          # 第一个step的flat批: t=[1,3,4]

# ② continuous batching(在线): 自己拥有step循环, 想什么时候塞就什么时候塞
eng.scheduler.add(seq_a); eng.scheduler.add(seq_b)
while eng.scheduler.running or eng.scheduler.waiting:
    if <某条件>: eng.scheduler.add(新的seq)              # 中途注入: 新序列的prefill和别人的decode同批走
    eng.step()
```

**`run_until_done()` 是"提交后跑到一滴不剩"的阻塞式排空**——它是给单条交互用的，代价是调用方在返回前无法再提交任何东西。`Session.chat` 里就是这一句，所以经 Session 走永远只有 batch-of-1。这不是架构限制：把 `run_until_done` 换成"提交 + 循环 `step()` 直到**本条**完成"，就能让多条序列同时在飞。

**Session 和 continuous batching 的冲突点**：Session 把"一次对话"和"一个阻塞的跑完循环"绑在了一起。要同时服务多个会话（真正的 chat server），得把循环从 Session 里拿出来：

- **改成 generator/async**：`chat()` 不再自己跑完，而是 `add_request(delta)` 之后 **yield 每个 token**；一个统一的 driver 循环里反复 `step()`，把每步产出的 token 路由回对应的 Session。这样 8 个会话的序列在同一批里推进，谁也不用等谁。
- **实际 vLLM 就是这个形状**：`AsyncLLMEngine.add_request()`（非阻塞）+ 后台引擎循环持续 `step()` + 每个 request 一个 output streamer。你的 `keep_cache` 会话序列恰好能直接挂在这套上——每轮 `resume()` 回 running。

**验证 continuous batching 该看什么**（我实测过的现象）：
- 注入那一步的 flat 批里**同时有 t=1（decode）和 t>1（prefill）**——这是 continuous batching 的定义性特征；
- 老序列的 `num_cached` 只增不减、从不回 0（没被重跑）；
- 三条混批 47 步 vs 三条顺序 123 步（约 2.6×）；
- 结束后 `cache.num_free() == num_blocks`。
- 注意：想看到"短序列先完成、腾出页给新序列"，得让序列真的**命中 EOS**（纯 greedy 的 0.5B 常一路复读到 max_new_tokens 不吐 EOS），或给每条序列配独立的 token 预算。当前 `max_new_tokens` 是全局的，加个 per-sequence 上限就能清楚观察"完成即释放、等待者补位"。

---

## 7. M5：多轮对话 Session

**思想**：一个会话 = 一条常驻 Sequence。第一轮正常 prefill；第二轮把新模板 token 追加进 `tokens`，`num_pending` 变成增量长度，调度器看来它就是"一条来了一条长 prefill 的序列"——旧 KV 一格都不用重算，RoPE 位置由 `pos` 自动接续。

```python
# session.py
from sequence import Sequence

class Session:
    """Qwen2模板是追加式的: 每条消息渲染成 <|im_start|>role\\ncontent<|im_end|>\\n"""
    TURN_TPL = "<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"

    def __init__(self, engine, system_prompt=None):
        self.engine, self.msgs = engine, []
        self.seq = None
        if system_prompt:
            self.msgs.append({"role": "system", "content": system_prompt})

    def chat(self, user_text) -> str:
        if self.seq is None:                      # 第一轮: 整条prompt走正常admission
            msgs = self.msgs + [{"role": "user", "content": user_text}]
            # 注意: transformers 5.x 下 tokenize=True 默认返回 BatchEncoding(dict样式),
            # list(ids) 取到的是键名['input_ids','attention_mask']而非token, 会一路
            # 传到 meta.py 的 torch.tensor 报 "too many dimensions 'str'"。
            # 用 return_dict=False 拿纯list[int], 或显式取 ["input_ids"]
            ids = self.engine.tok.apply_chat_template(msgs, tokenize=True,
                                                      add_generation_prompt=True,
                                                      return_dict=False)
            self.seq = Sequence(tokens=list(ids), keep_cache=True)
            self.engine.sched.add(self.seq)
        else:                                     # 第二轮起: 页表还留着, 只prefill增量
            delta = self.TURN_TPL.format(content=user_text)
            ids = self.engine.tok(delta, add_special_tokens=False)["input_ids"]
            self.seq.tokens.extend(ids)           # num_cached不动 → num_pending=增量
            self.engine.sched.resume(self.seq)    # 直接回running; 千万别走add()(那是裸序列通道)
        self.engine.run_until_done()
        answer = self.engine.tok.decode(self.seq.output_ids, skip_special_tokens=True)
        self.seq.output_ids.clear()               # 下一轮的输出从空开始
        self.msgs += [{"role": "user", "content": user_text},
                      {"role": "assistant", "content": answer}]
        return answer

    def close(self):
        """会话结束才真正还块; 活着的会话一直占着自己的页(这正是'上下文还在cache里'的含义)"""
        if self.seq is not None and self.seq.seq_id in self.engine.cache.tables:
            self.engine.cache.free_seq(self.seq.seq_id)
```

两个必须知道的细节：
- **`resume()` 里必须 `seq.finished = False`**（第二轮只吐 1 个 token 的元凶）：上一轮结束时 `finished` 被置成 True，且它不在 `tokens`/`num_cached` 这些会被自然复位的账本里。`resume` 不重置的话，本轮第一个 `step()` 跑完，`drop_finished()` 发现 `finished` 仍是 True，立刻把序列踢出 running，`run_until_done` 随即结束——于是第二轮恰好只产出 1 个 token（prefill 那一步采出的那个）。凡是"把完成过的序列重新放回 running"的入口（resume、抢占回队等），都要顺手清掉 `finished`。
- **EOS 不 append 进 tokens**（M4 里就是这么写的）：这样第二轮的增量字符串以 `<|im_end|>\n` 开头，和模板重渲染的结果严格一致，不需要 retokenize 整段历史（重渲染会有 BPE 边界漂移风险）。这里为了简洁直接手拼 Qwen 模板串；通用做法是渲染前后模板做 diff。
- **空闲会话占着块**：会话多了会挤占新请求。进阶方案是 LRU 释放+重 prefill，vLLM 的正经解法是 prefix cache + 写时复制（见 §9）。
- **回合结束 ≠ 序列销毁**（M5 最容易写错的地方）：会话序列 EOS 后由 `drop_finished` 移出 running 但**页表保留**（`keep_cache=True`），第二轮必须走 `sched.resume()` 直接回 running。绝不能走 `add()`——`_try_admit` 面前必须是裸序列（num_cached=0、无页表），带状态的序列走那条通道会新建空页表，旧上下文直接丢失，第二轮 attention 读到的是回收块里的垃圾：不崩，只是胡说。
- **准入预留和增量补页是两个公式**：`_try_admit` 的 `ceil(整条长/bs)` 只对裸序列正确；已分配页的序列补页统一在 `ensure_pages` 里做 `ceil(总长/bs) − len(table)`——注意不是 `ceil(pending/bs)`，因为 pending 接着已有块的空槽写，不从新页 0 号槽开始（反例：bs=16、已 cache 1 个 token 占 1 块、总长 16，`ceil(15/16)=1` 多算一块，正确增量是 `ceil(16/16)−1=0`）。

测试：`s = Session(eng); s.chat("我叫小明, 记住我的名字"); s.chat("我叫什么名字?")` 第二轮回答要含"小明"；再断言第二轮开始时 `s.seq.num_cached == 第一轮结束时的 len(tokens)`（即旧上下文没重算）。

---

## 8. 你现有 pageattention_model.py 草稿的坑（重写时对照修）

1. **`blocks` 没给 dtype/device**：默认 float32 + CPU。K/V 池要 `dtype=bf16, device=cuda`，显存直接差 4 倍再乘个 PCIe。
2. **dict 不能用张量当键/下标**：`self.block_table[batch_ids]`、`self.write_pos[batch_ids]` 都会炸。页表必须先 pad 成 `[B, max_nb]` 张量再 gather（见 `_padded_tables`），或者干脆按本文设计把账本挪到 Sequence。
3. **`ensure_pages` 的 deficit 算式混了单位**：`(end_pos//bs + 1) - (write_pos//bs)` 里 write_pos 是 token 数、没做 ceil，边界差一块。正确式：`ceil(end_pos/bs) - len(table)`。
4. **页表是增长列表，不是按下标的数组**：`block_table[...][write_pos] = new_blocks` 想按位置赋值，但列表还没那么长。用 `append`。
5. **`append_prefill_increment` 里 `pos`/`bidx` 未定义，且粒度错了**：写 cache 需要**每个 token** 一对 (blk, off)，即 `[ΣT]`；草稿按 `[B]` 算。这正是摊平层（M2）存在的意义——先把每 token 的 pos 和 seq 归属算出来。
6. **`append_prefill_and_write()` 缺 self 缺函数体却被 `add_batch` 调用**；`page_table_lookup` 缺 self。
7. **`alloc_block` 空池 pop 会 IndexError**：块耗尽要有策略（v1 assert，进阶做抢占）。
8. **设计层面**：cache 里不要存 `write_pos` 账本——账本只在 `Sequence.num_cached` 一处（§2）。

---

## 9. 进阶路线（跑通 M5 之后再做，按性价比排序）

1. **decode fast-path**：Tq==1 的序列合一次 SDPA（§5.3），改动小、decode 吞吐立涨。
   把 attention 那次调用按 `T_new==1` 重新分组——decode 序列拼成一批一次算完，prefill 序列仍走逐序列循环，其余代码一行不改：

   ```python
   t_new  = meta.cu_seqlens[1:] - meta.cu_seqlens[:-1]     # [B] 各序列本步新token数
   is_dec = (t_new == 1)                                    # [B] bool
   attn_out = torch.empty_like(x)

   # ---- fast path: 所有decode序列合成一次SDPA ----
   if is_dec.any():                                         # 注意: B>1时不能用 if is_dec:
       q_rows = meta.cu_seqlens[:-1][is_dec]                # [B_d] 每条decode序列唯一那行q的flat索引
       q_dec  = q[q_rows].unsqueeze(2)                      # [B_d, nq, 1, dh]
       K_d, V_d = K[is_dec], V[is_dec]                      # [B_d, nq, max_L, dh] (read已返回批量)
       m_d    = meta.key_mask[is_dec][:, None, None]        # [B_d,1,1,max_L] 只要存在性mask
       o = F.scaled_dot_product_attention(q_dec, K_d, V_d, attn_mask=m_d)
       attn_out[q_rows] = o[:, :, 0].reshape(-1, num_qhead*head_dim) @ self_att.o_proj.weight.T

   # ---- slow path: prefill序列(T_new>1)保持原循环 ----
   for b in (~is_dec).nonzero().flatten().tolist():
       ...原来的逐序列代码...
   ```

   两个照着这篇写一定会踩的坑：
   - **`q_dec` 用 `unsqueeze(2)`，别抄 slow path 的 `transpose(0,1)[:, :, None]`**。slow path 里 `q[t0:t1]` 是 `[T_b, nq, dh]`（dim0 是长度），要 `transpose(0,1)` 换成 `[nq, T_b, dh]` 再补 batch 维；而 fast path 里 `q[q_rows]` 已经是 `[B_d, nq, dh]`（dim0 就是 batch），只需在第 2 位插一个长度 1 的轴 → `unsqueeze(2)`。抄错会得到 `[nq, B_d, 1, dh]`，SDPA 广播出 `[nq, nq, 1, dh]`，写回时 value `[nq, 896]` 对不上目标 `[B_d, 896]`，报 `shape mismatch ... cannot be broadcast`。
   - **哨兵用 `is_dec.any()`，不能写 `if is_dec:`**。B=1 时 `is_dec` 是单元素张量，`if` 侥幸能过；B>1 时多元素张量进布尔上下文直接 `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`——而这恰恰是 fast-path 最该发挥的 B 大了之后。
2. **换 flash-attn paged kernel**：`flash_attn_with_kvcache(q, k_cache, v_cache, page_table=tables, cache_seqlens=total, ...)` 原生接受页表，直接替掉 gather+SDPA；`flash_attn_varlen_func` 则吃 `cu_seqlens`——你的 flat 布局和页表就是按这两个接口设计的，属于 drop-in 升级。
   **安装现实**（pip install flash-attn 报 `CUDA_HOME is not set` 时看这里）：flash-attn 在新 Python/torch/CUDA 组合下多半没有现成 wheel，pip 会退回源码编译；**运行 torch 只需要驱动（wheel 自带 CUDA runtime），编译扩展必须另装 CUDA toolkit（nvcc + 头文件），并 `export CUDA_HOME=/usr/local/cuda-xx`**。而且 Python 版本、torch/CUDA 版本、GPU 架构三者都要和官方轮子对上（如 py3.12 × cu128 × sm120 Blackwell）。好消息：SDPA 本身就内置 FlashAttention 后端（`attn_mask=None` 时走 flash kernel；decode 的 q_len=1 恰好没有因果约束，单序列时可直接去掉 mask），小项目先用 SDPA + `enable_gqa=True` 就够了。
3. **chunked prefill**：长 prompt 切成 ≤ 每步 token 预算的片，分多步 prefill，避免一条 4K 的 prompt 卡住整个 step 的尾延迟（prefill 期间其他序列的 decode 照常和它同批推进）。**注意：只改 meta 是不够的——engine.step 必须一起改**，否则会静默跳过 prompt 中段。三处：
   - **meta**：`new_token = min(chunk, s.num_pending)`，并且 `flat_tokens`/`pos`/`total` 全部只覆盖 `[num_cached, num_cached+new_token)` 这一段。把 `new_token` 放进 StepMeta 让 engine 能读到。（易错：切片别写成 `num_cached+chunk+1`，会和 `pos` 长度差 1，报 `tensor a (16) must match tensor b (17)`。）
   - **engine.step 的账本**：`s.num_cached += int(meta.new_token[b])`，**绝不能写 `s.num_cached = len(s.tokens)`**——那会一步跳过整个 prompt，剩下的 token 永远不写进 cache、也不参与 attention，模型拿着残缺上下文回答且不报错。
   - **engine.step 的采样**：只有"本片是最后一片"（`s.num_cached == len(s.tokens)`）才 `sample`/`append`/判 `finished`；中间片的 `last_idx` 落在 prompt 中段，采出来的是无意义的 token，append 进去会污染序列。中间片直接 `continue`。

   ```python
   for b, s in enumerate(seqs):
       s.num_cached += int(meta.new_token[b])
       if s.num_cached < len(s.tokens):      # 中间片: 不采样、不append、不判完成
           continue
       t = int(self.sample(logits[meta.last_idx[b:b+1]])[0])
       if t in self.eos_ids or len(s.output_ids) >= self.cfg.max_new_tokens:
           s.finished = True
       else:
           s.tokens.append(t); s.output_ids.append(t)
   ```

   关于 `chunk_limit` 放哪：**per-sequence 的 chunk 大小放 cfg/meta 就够**，调度器不必知道（本架构每步都返回全部 running，decode 会自动和正在分块 prefill 的序列同批交错；页分配 `ensure_pages(len(tokens))` 一次预留全 prompt 也依然正确）。真正只有调度器能做的是**全局每步 token 预算**（`max_num_batched_tokens`）——per-sequence 上限在"多条序列同时 prefill"时挡不住步内 token 膨胀；以及若要 chunked prefill 省显存（大 prompt 只先占几页就开工），得让 `_try_admit` 别按整条 prompt 预留。这两条是优化，不是正确性必需。
4. **抢占 + watermark**：`num_free` 低于水位线时，把 running 中最新的序列踢回 waiting（`num_cached=0`，块全还池），轮到它时整体重 prefill。先做"重算式抢占"就够，写时复制式换出可以先不做。注意踢回前必须**清状态**——`num_cached=0`、`finished=False`、`free_seq` 还块，保住"waiting 里没有活跃页表"的不变量（注意此时 tokens 已含部分生成结果，所以不变量是"全部待处理"，不是"tokens==prompt"）。
   **实现抢占时几乎必踩的四个坑**（都是实测过的）：
   - **只凑够水位线、却不覆盖 running 的增长需求**：把水位线当作"腾出 danger 个块"的目标，可 `_try_admit` + `ensure_pages` 下一步就把它们花光，正在 decode 的序列再要新块时仍然 `assert` 崩。抢占必须按**本步实际缺口**来算：`缺口 = Σ running 本步要新分配的块 − num_free`，而不是"低于水位就踢"。**且缺口必须每踢掉一条就重算**——踢掉一条序列会同时改变等式两边（它的需求退出 `Σ`，它的块加回 `num_free`），尤其当踢掉的是正在 chunked prefill 的长序列时，缺口可能从很大直接归零。实测（3 条 decode + 1 条 chunked-prefill 长序列、初始空闲 1 块）：缺口只算一次会踢 3 条（含 2 条无辜 decode），每踢一次重算只踢 1 条。
   - **腾出的块不能又被准入花光**：`preempt` 之后直接 `try_admit`，try_admit 只看 `num_free`，会把刚腾出来、本该留给 running 增长的块答应给新序列——又回到刚才那个崩。正确顺序是：①按缺口踢到 `缺口 ≤ num_free`；②**立即为 running `ensure_pages` 分配页**（让 `num_free` 如实下降到"已扣除 running 所需"）；③**再**用剩下的块做准入，**且准入时立刻 `ensure_pages`**。第③步的"立刻分配"很容易漏：`ensure_pages` 只写在 `try_admit` 之后的循环里（或之前）都不行——新准入的序列本步页表是空的，`padded_tables` 会把它整行填 0，于是 `write_lookup`/`read_idx` 把它的 token 全映射到 **0 号块**，静默覆写别人的 KV / 读到垃圾，比崩更难查。
   - **preempt 要能安全终止**：`while 缺口 > num_free: preempt()` 必须配"至少留一条 running（`if len(running) <= 1: return False`）"和"挑不到人就 `break`"，否则缺口永远补不上时会一路踢到 running 空、`pop()` 抛 `IndexError`，或死循环。牺牲者取 running **最新**（计算丢弃最少）+ 被抢占者 `waiting.appendleft`（队首）→ 严格 FCFS：最老的序列永远不会被抢，必然跑完，系统收敛。
   - **livelock / 饥饿**：`preempt` 从 running 末尾弹（最新）、`waiting.append`（队尾）放回，于是被抢占者很快又被 admit、又落回 running 末尾、又被当成"最新"优先踢——同一批序列无限轮转，每条每轮只前进 1 个 token。规避：牺牲者按"本步缺口 + 优先级"选，被抢占者 `waiting.appendleft`（队首，优先重跑），并保证"刚 admit 的序列本步不再被抢占"。
   - **排队者优先于 running**：抢占只在 `waiting` 非空时触发，等于让新来的挤掉正在跑的；而更常见、更危险的情形是**没有排队者、running 自己把块吃光**——这个分支不会被抢占覆盖，照样崩。触发条件要和 `waiting` 解耦。
   - **缺口如何兜底**：若池子连"单条最长序列跑到完成"都装不下，抢占救不了（可抢占的对象里没有能腾出足够块的人）。要么在 admit 时拒绝装不下的序列，要么保证池子 ≥ 单条序列上限 + 余量。
   还有两个系统性细节：**`keep_cache` 会话序列不参与抢占**（它不在 running，无法回收，会长期占块）；**若哪天真的抢占了会话序列，`resume()` 的 `assert seq_id in tables` 会失败**（页表已被 `free_seq` 删掉），会话彻底报废——所以策略上要么排除会话序列，要么给它单独的重建路径。
5. **prefix cache（自动前缀缓存）+ 写时复制**——两个不同层次的东西，别混为一谈：
   - **prefix sharing（前缀共享）**是目标/行为：多条序列的公共前缀的 KV 只存一份物理块、大家共用。
   - **prefix cache（自动前缀缓存）**是跨请求**发现并复用**共享前缀的机制：给"已填满的块"按内容算哈希（哈希要把前缀链串起来：`key = hash(prev_key, tuple(块内token))`），存 `hash→block` 表；新序列准入时从头逐块查哈希，命中就 `ref_count++` 并直接挂进自己的页表，未命中的后缀才真 prefill。**命中长度要计入 `num_cached`**，这样 prefill 只算后缀。配 **引用计数 + LRU 逐出**（`ref_count==0` 的已注册块可被回收复用），这顺带解决了"空闲会话占块"的问题。
   - **写时复制（COW）只在"共享的块还要被写"时才需要**。关键：**块一旦填满，内容就永远不变**，所以跨请求前缀共享只涉及*满块*，它们只读——**引用计数就够了，不需要 COW**。只有当你共享*最后一个未满的块*时才要 COW：典型场景是同一个请求内 fork / 并行采样（n>1、beam search），两条序列共享同一个部分块、之后内容分叉。所以 vLLM 的 automatic prefix caching 本质上只需要哈希表+引用计数，COW 是 fork/采样场景的事。
   - 两个集成坑：① `num_free_blocks` 的口径要改成"真正空闲 + 可逐出的已缓存块"，否则抢占会误判块不够；② 前缀命中后准入序列一进来就 `num_cached>0`、页表非空，打破了 `_try_admit` "waiting 里是裸序列"的不变量——准入逻辑要改成"只补后缀的块"，且 `resume`/页表重建别把命中的前缀抹掉。
6. **采样进阶：per-sequence 采样参数**：现在的 `sample(logits, temperature, top_k)` 是"整批一套参数"，但 continuous batching 把**不同请求的 logits 拼在同一批**里，每个请求该有自己的采样设置（`temperature/top_k/top_p/repetition_penalty/max_new_tokens/seed/stop`）——这就是 per-sequence 采样参数：`logits[meta.last_idx]` 是一个 `[B, vocab]` 矩阵，要**按行**用各自请求的参数采样（例如请求 A 要 greedy、请求 B 要 `temp=0.7,top_p=0.9`，必须能在同一步里共存）。做法：`Sequence` 挂一个 `SamplingParams`；`sample` 改成遍历 B 行、每行读自己的参数（B 很小，Python 循环足够，先求正确）；`top_k`/`top_p` 要逐行算（不能像现在这样整批共用一个 `k`）；`repetition/presence/frequency penalty` 天然是 per-sequence 的——它依赖该序列自己的 token 历史，`torch.bincount(该行 tokens)` 后对该行 logits 做惩罚。真要向量化时按"参数相同的行分组、组内批量算"（vLLM 就是这么做的）。再往后还有 presence penalty 与 logprobs 返回（`log_softmax` 取选中 token + top-n 候选的概率）。

## 建议的开工动作

今天就写 `paged_cache.py` + `test_cache.py`，跑绿 `test_roundtrip` 和 `test_alloc_free`（不依赖模型，几分钟就能验证页表/散写/聚读这套核心机制）。然后按 M2 → M3 推进，M3 的 greedy 对拍全等是整个项目的里程碑。
