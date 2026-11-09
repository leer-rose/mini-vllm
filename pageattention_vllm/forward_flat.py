import torch
import torch.nn.functional as F

def rope_flat(q, k, sin, cos, rot):
    """q,k: [ΣT, H, D]; pos: [ΣT]
    将sin, cos, rot这些计算搬到layer循环外面去"""
    
    return cos[:, None] * q + sin[:, None] * rot(q), \
           cos[:, None] * k + sin[:, None] * rot(k)

@torch.no_grad()
def forward_flat(engine,meta):
    hf = engine.model.model
    cache = engine.cache
    num_qhead, num_kvhead, head_dim = engine.num_qheads, engine.num_kvheads, engine.head_dim
    inv_freq = hf.rotary_emb.inv_freq.detach().float().to(cache.device)

    x = hf.embed_tokens(meta.flat_tokens)#flat_tokens就是pending token

    #计算rope要的sin, cos, rot
    f = meta.pos.float()[:, None] * inv_freq[None, :]#[ΣT, D/2]
    emb = torch.cat([f, f], -1)#[ΣT, D]
    cos, sin = emb.cos().to(engine.cfg.dtype), emb.sin().to(engine.cfg.dtype)
    rot = lambda t: torch.cat([-t[..., head_dim//2:], t[..., :head_dim//2]],-1)

    attn_out = torch.empty_like(x)#[ΣT,hidden_dim]
    t_new  = meta.cu_seqlens[1:] - meta.cu_seqlens[:-1] #[B]
    is_dec = (t_new == 1)
    prefill = (~is_dec)
    pre_idx = (~is_dec).nonzero().flatten()

    #为纯decode时直接跳过
    if pre_idx.numel() > 0: 
        limit_prefill_size = engine.cfg.limit_prefill_chunk * engine.cfg.block_size
        max_T = t_new.max()#这批prefill的最大长度
        Lmax = meta.read_block.shape[1]#这批序列的最大长度
        B_prefill = prefill.sum().item() #转换为python int
        q_prefill = torch.zeros((B_prefill, num_qhead, max_T, head_dim), dtype=engine.cfg.dtype, device = engine.cfg.device)
        amask = torch.zeros(B_prefill, 1, max_T, Lmax,
                        dtype=torch.bool, device=cache.device)
    o = torch.zeros(x.shape[0], num_qhead*head_dim,dtype=engine.cfg.dtype, device=engine.cfg.device)

    #decode的准备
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
        if is_dec.any():
            q_dec = q[q_rows].unsqueeze(2)             # [B_dec, nq, 1, dh]
            K_d, V_d = K[is_dec], V[is_dec]                          # [B_d, nq, max_L, dh] 本来就是批量的
            decode_o = F.scaled_dot_product_attention(q_dec, K_d, V_d, attn_mask=m_d, enable_gqa=True)   # 一次调用
            o[q_rows] = decode_o[:, :, 0].reshape(-1, num_qhead*head_dim)

        #为纯decode时直接跳过
        #numel() 只是读取 tensor 的形状，不需要把 GPU 上的值同步回 CPU。
        if pre_idx.numel() > 0: 
            for i, b in enumerate((prefill).nonzero().flatten().tolist()):
                t0, t1 = int(meta.cu_seqlens[b]), int(meta.cu_seqlens[b + 1])
                q_prefill[i, :, :(t1-t0), :] = q[t0:t1, :, :].transpose(0, 1)#q_prefill: [B, Hq, Tmax, D]
                num_frefill_tokens = meta.seqs[b].num_pending if meta.seqs[b].num_pending <= limit_prefill_size else limit_prefill_size
                causal = torch.arange(Lmax, device=q.device)[None, :] <= (
                        meta.seqs[b].num_cached + torch.arange(num_frefill_tokens, device=q.device)[:, None])
                amask[i, 0, :(t1-t0)] = meta.key_mask[b][None, :] & causal#这里的数学结果等价于causal
                # padding query 最后会丢弃，避免整行全 masked 产生无意义结果
                amask[i, 0, (t1-t0):] = True
            padding_o = F.scaled_dot_product_attention(q_prefill,K[prefill],
                            V[prefill],attn_mask=amask,enable_gqa=True,)
            # SDPA 输出 [B, Hq, T, D]；先转成 [B, T, Hq*D] 才能进 o_proj
            padding_o = padding_o.transpose(1, 2).reshape(B_prefill, max_T, num_qhead * head_dim)
            for i, b in enumerate((prefill).nonzero().flatten().tolist()):
                t0, t1 = int(meta.cu_seqlens[b]), int(meta.cu_seqlens[b + 1])
                o[t0:t1] = padding_o[i, :t1-t0]
        attn_out = self_att.o_proj(o)
        x = x + attn_out
        h = layer.post_attention_layernorm(x)
        x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))
    x = hf.norm(x)#最终的层归一化
    cache.hash_register(meta)
    return engine.model.lm_head(x)
        