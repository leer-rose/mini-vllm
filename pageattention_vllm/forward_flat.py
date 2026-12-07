import torch
import torch.nn.functional as F
from paged_attention_decode_kernal import page_attention_decode
from paged_attention_prefill_kernal import page_attention_prefill

class DecodeGraphRunner:
    def __init__(self, engine, batch_size, max_len, pool):
        cache = engine.cache
        dev = cache.device
        self.B, self.max_L = batch_size, max_len
        self.max_blocks = -(-max_len // cache.block_size) + 1

        #进行地址占位，里面的值无所谓，在后面每次replay时会改，但是只能用copy_之类的，不能直接赋值改变引用
        self.tokens = torch.zeros(self.B, dtype=torch.long, device=dev)
        self.pos = torch.zeros(self.B, dtype=torch.long, device=dev)
        self.lens = torch.ones(self.B, dtype=torch.long, device=dev)
        self.tables = torch.zeros(self.B, self.max_blocks, dtype=torch.long, device=dev)

        # 1) 预热：触发 kernel 加载 / autotune（必须在捕获之前）
        s = torch.cuda.Stream()
        #GPU 的多流是并发的，如果不加同步，两个流可能同时读写同一块内存，导致数据还没准备好就被读取，结果错误且难以调试
        s.wait_stream(torch.cuda.current_stream())
        #torch.inference_mode()是no_grad的增强版
        #在 inference_mode 下创建的张量会被标记为“推理张量”，在 inference_mode 外对“推理张量”进行原地修改会报错
        with torch.cuda.stream(s), torch.inference_mode():
            #在 side stream 上先跑几步，触发 CUDA 的惰性初始化，避免捕获失败。
            for _ in range(3):
                forward_decode(engine, self.tokens, self.pos, self.tables,
                               self.lens, self.max_L)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # 2) 捕获
        self.graph = torch.cuda.CUDAGraph()
        #此时，PyTorch 不会真的执行计算，而是记录下所有 CUDA 内核的启动顺序、依赖关系和使用的内存地址，构建成一个图
        with torch.inference_mode():
            with torch.cuda.graph(self.graph, pool=pool):
                self.logits, self.new_block, self.new_offset = forward_decode(
                    engine, self.tokens, self.pos, self.tables,
                    self.lens, self.max_L,
                )

    def replay(self, tokens, pos, lens, tables):
        """只有 copy_ 是 host 侧动作，全部发生在 replay 之前。"""
        self.tokens.copy_(tokens)
        self.pos.copy_(pos)
        self.lens.copy_(lens)
        self.tables[:, :tables.shape[1]].copy_(tables)
        self.graph.replay()
        return self.logits, self.new_block, self.new_offset

def rope_flat(q, k, sin, cos, rot):
    """q,k: [ΣT, H, D]; pos: [ΣT]
    将sin, cos, rot这些计算搬到layer循环外面去"""
    
    return cos[:, None] * q + sin[:, None] * rot(q), \
           cos[:, None] * k + sin[:, None] * rot(k)

def forward_flat(engine, meta):
    hf = engine.model.model
    cache = engine.cache
    num_qhead, num_kvhead, head_dim = engine.num_qheads, engine.num_kvheads, engine.head_dim
    inv_freq = engine.inv_freq

    x = hf.embed_tokens(meta.flat_tokens)#flat_tokens就是pending token

    #计算rope要的sin, cos, rot
    f = meta.pos.float()[:, None] * inv_freq[None, :]#[ΣT, D/2]
    emb = torch.cat([f, f], -1)#[ΣT, D]
    cos, sin = emb.cos().to(engine.cfg.dtype), emb.sin().to(engine.cfg.dtype)
    rot = lambda t: torch.cat([-t[..., head_dim//2:], t[..., :head_dim//2]],-1)

    for i, layer in enumerate(hf.layers):
        self_att, mlp = layer.self_attn, layer.mlp
        h = layer.input_layernorm(x)
        q = self_att.q_proj(h).reshape(-1, num_qhead, head_dim)#q:[ΣT,num_qhead,head_dim]
        k = self_att.k_proj(h).reshape(-1, num_kvhead, head_dim)
        v = self_att.v_proj(h).reshape(-1, num_kvhead, head_dim)
        # Qwen3 在 RoPE 之前对每个 head 的 head_dim 做 RMSNorm; 模块自带训练好的 weight[head_dim]
        q = self_att.q_norm(q)
        k = self_att.k_norm(k)
        q, k = rope_flat(q, k, sin, cos, rot)

        cache.write(i, k, v, meta.new_block, meta.new_offset)
        o = page_attention_prefill(q, engine.cache.k_pool[i], engine.cache.v_pool[i],engine.cache.k_scale[i],
                                    engine.cache.v_scale[i], meta.cu_seqlens, meta.tables, meta.total_lens, meta.max_q_len)\
                            .reshape(x.shape[0], engine.num_qheads * engine.head_dim).to(engine.cfg.dtype)
        attn_out = self_att.o_proj(o)#[ΣT,hidden_dim]
        x = x + attn_out
        h = layer.post_attention_layernorm(x)
        x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))
    last_x = hf.norm(x[meta.last_idx])#最终的层归一化 [B]
    return engine.model.lm_head(last_x)#只返回每个序列最后的token的logits

def forward_decode(engine, tokens, pos, tables, total_lens, max_L):
    """全 decode 专用。形状全部固定，无 host 分支，可被 CUDA Graph 捕获。
    tokens: [B] pos: [B] tables: [B, max_blocks] total_lens: [B]
    返回 logits[B, V], new_block[B], new_offset[B]
    """
    cache = engine.cache
    hf = engine.model.model
    B = tokens.shape[0]
    device = tokens.device
    bs = cache.block_size

    rows = torch.arange(B, device=device)
    new_block = tables[rows, pos // bs]
    new_offset = pos % bs

    x = hf.embed_tokens(tokens)                      # [B, hidden]

    # RoPE 的 cos/sin 依赖 pos，用现有的 rope_flat
    f = pos.float()[:, None] * engine.inv_freq[None, :]
    emb = torch.cat([f, f], -1)
    cos = emb.cos().to(engine.cfg.dtype)
    sin = emb.sin().to(engine.cfg.dtype)
    rot = lambda t: torch.cat([-t[..., engine.head_dim // 2:], t[..., :engine.head_dim // 2]], -1)

    for i, layer in enumerate(hf.layers):
        attn, mlp = layer.self_attn, layer.mlp
        h = layer.input_layernorm(x)
        q = attn.q_proj(h).reshape(B, engine.num_qheads, engine.head_dim)
        k = attn.k_proj(h).reshape(B, engine.num_kvheads, engine.head_dim)
        v = attn.v_proj(h).reshape(B, engine.num_kvheads, engine.head_dim)
        q = attn.q_norm(q)
        k = attn.k_norm(k)
        q, k = rope_flat(q, k, sin, cos, rot)        # [B, H, D]

        cache.write(i, k, v, new_block, new_offset)
        o = page_attention_decode(q, engine.cache.k_pool[i], engine.cache.v_pool[i],
                                   engine.cache.k_scale[i], engine.cache.v_scale[i], tables, total_lens)\
                            .reshape(B, engine.num_qheads * engine.head_dim).to(engine.cfg.dtype)

        x = x + attn.o_proj(o)
        h = layer.post_attention_layernorm(x)
        x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))

    logits = engine.model.lm_head(hf.norm(x))
    return logits, new_block, new_offset
        