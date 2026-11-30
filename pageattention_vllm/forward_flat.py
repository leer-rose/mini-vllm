import torch
import torch.nn.functional as F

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

    t_new  = meta.cu_seqlens[1:] - meta.cu_seqlens[:-1] #[B]
    is_dec = (t_new == 1)
    prefill = (~is_dec)
    pre_idx = (~is_dec).nonzero().flatten().cpu().tolist()

    #为纯decode时直接跳过
    if pre_idx: 
        limit_prefill_size = engine.cfg.limit_prefill_chunk * engine.cfg.block_size
        max_T = t_new.max()#这批prefill的最大长度
        Lmax = meta.read_block.shape[1]#这批序列的最大长度
        B_prefill = prefill.sum().item() #转换为python int
        q_prefill = torch.zeros((B_prefill, num_qhead, max_T, head_dim), dtype=engine.cfg.dtype, device = engine.cfg.device)
        amask = torch.zeros(B_prefill, 1, max_T, Lmax,
                        dtype=torch.bool, device=cache.device)
        cu = meta.cu_seqlens.cpu().tolist()
        #防止cpu与gpu进行同步，但是现在参与运算的都还是gpu上的张量所以就先注释掉
        # pre_indices = prefill.nonzero(as_tuple=True)[0].cpu().tolist()
        prefill_token_idx = torch.zeros(B_prefill, max_T, dtype=torch.long, device=engine.cfg.device)
        prefill_valid_idx = torch.zeros(B_prefill, max_T, dtype=torch.bool, device=engine.cfg.device)
        for i, b in enumerate((prefill).nonzero().flatten().tolist()):
            t0, t1 = cu[b], cu[b + 1]
            prefill_token_idx[i, :(t1-t0)] = torch.arange(start=t0, end=t1, device=prefill_token_idx.device)
            prefill_valid_idx[i, :(t1-t0)] = True
            num_prefill_tokens = meta.seqs[b].num_pending if meta.seqs[b].num_pending <= limit_prefill_size else limit_prefill_size
            causal = torch.arange(Lmax, device=engine.cfg.device)[None, :] <= (
                    meta.seqs[b].num_cached + torch.arange(num_prefill_tokens, device=engine.cfg.device)[:, None])
            amask[i, 0, :(t1-t0)] = meta.key_mask[b][None, :] & causal#这里的数学结果等价于causal
            # padding query 最后会丢弃，避免整行全 masked 产生无意义结果
            amask[i, 0, (t1-t0):] = True
    o = torch.empty(x.shape[0], num_qhead*head_dim,dtype=engine.cfg.dtype, device=engine.cfg.device)

    #decode的准备
    has_decode = True if is_dec.any() else None
    decode_mask = meta.key_mask[is_dec]
    decode_all_valid = bool(decode_mask.all())   # 每个 step 一次
    q_rows = meta.cu_seqlens[:-1][is_dec]# 每条decode序列在flat里那唯一一行q的索引
    m_d    = None if decode_all_valid else decode_mask[:, None, None]            # [B_d,1,1,max_L] 只要存在性mask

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
        K, V = cache.read(i, meta.read_block, meta.read_offset)#k:[B,H_kv,max_L,D]
        K, V = K.to(q.dtype), V.to(q.dtype)#:[B,H,max_L,D]

        # ---- fast path: 所有decode序列合成一次SDPA ----
        if has_decode:
            q_dec = q[q_rows].unsqueeze(2)             # [B_dec, nq, 1, dh]
            K_d, V_d = K[is_dec], V[is_dec]                          # [B_d, nq, max_L, dh] 本来就是批量的
            decode_o = F.scaled_dot_product_attention(q_dec, K_d, V_d, attn_mask=m_d, enable_gqa=True)   # 一次调用
            o[q_rows] = decode_o[:, :, 0].reshape(-1, num_qhead*head_dim)

        #为纯decode时直接跳过
        #numel() 只是读取 tensor 的形状，不需要把 GPU 上的值同步回 CPU。
        if pre_idx: 
            q_prefill = q[prefill_token_idx].permute(0, 2, 1, 3)#q_prefill: [B, Hq, Tmax, D]
            padding_o = F.scaled_dot_product_attention(q_prefill,K[prefill],
                            V[prefill],attn_mask=amask,enable_gqa=True,)
            # SDPA 输出 [B, Hq, T, D]；先转成 [B, T, Hq*D] 才能进 o_proj
            padding_o = padding_o.transpose(1, 2).reshape(B_prefill, max_T, num_qhead * head_dim)
            flat_idx = prefill_token_idx[prefill_valid_idx]#mask 和 x 同 shape 时，结果完全展平成一维，True 的个数就是长度
            o[flat_idx] = padding_o[prefill_valid_idx]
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

    # read 索引全部在 device 上算，不再走 padded_tables / read_idx
    key_pos = torch.arange(max_L,device=device)#[max_L]
    pos_c = torch.minimum(key_pos[None, :].expand(B, max_L),(total_lens - 1)[:, None])
    read_block = tables[rows[:, None], pos_c // bs]#block:[B,max_L] rows广播为[B,max_L]
    read_offset = pos_c % bs#offset:[B,max_L]
    mask = key_pos[None, :] < total_lens[:, None]#mask:[B,max_L]bool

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
        K, V = cache.read(i, read_block, read_offset)
        K, V = K.to(q.dtype), V.to(q.dtype)

        # 关键：始终传 mask，不做 bool(all()) 的 host 判断
        o = F.scaled_dot_product_attention(
            q.unsqueeze(2), K, V,
            attn_mask=mask[:, None, None],
            enable_gqa=True,
        )[:, :, 0].reshape(B, engine.num_qheads * engine.head_dim)

        x = x + attn.o_proj(o)
        h = layer.post_attention_layernorm(x)
        x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))

    logits = engine.model.lm_head(hf.norm(x))
    return logits, new_block, new_offset
        