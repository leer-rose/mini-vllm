import torch
import torch.nn.functional as F

def rope_flat(q, k, pos, inv_freq, half):
    """q,k: [ΣT, H, D]; pos: [ΣT]"""
    f = pos.float()[:, None] * inv_freq[None, :]#[ΣT, D/2]
    emb = torch.cat([f, f], -1)#[ΣT, D]
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)
    rot = lambda t: torch.cat([-t[..., half:], t[..., :half]],-1)
    return cos[:, None] * q + sin[:, None] * rot(q), \
           cos[:, None] * k + sin[:, None] * rot(k)

@torch.no_grad()
def forward_flat(engine,meta):
    hf = engine.model.model
    cache = engine.cache
    num_qhead, num_kvhead, head_dim = engine.num_qheads, engine.num_kvheads, engine.head_dim
    inv_freq = hf.rotary_emb.inv_freq.detach().float().to(cache.device)

    x = hf.embed_tokens(meta.flat_tokens)#flat_tokens就是pending token
    for i, layer in enumerate(hf.layers):
        self_att, mlp = layer.self_attn, layer.mlp
        h = layer.input_layernorm(x)
        q = self_att.q_proj(h).reshape(-1, num_qhead, head_dim)#q:[ΣT,num_qhead,head_dim]
        k = self_att.k_proj(h).reshape(-1, num_kvhead, head_dim)
        v = self_att.v_proj(h).reshape(-1, num_kvhead, head_dim)
        # Qwen3 在 RoPE 之前对每个 head 的 head_dim 做 RMSNorm; 模块自带训练好的 weight[head_dim]
        q = self_att.q_norm(q)
        k = self_att.k_norm(k)
        q, k = rope_flat(q, k, meta.pos, inv_freq, head_dim // 2)

        cache.write(i, k, v, meta.new_block, meta.new_offset)
        K, V = cache.read(i, meta.read_block, meta.read_offset)#k:[B,H_kv,max_L,D]
        K, V = K.to(q.dtype), V.to(q.dtype)#:[B,H,max_L,D]

        attn_out = torch.empty_like(x)#[ΣT,hidden_dim]

        t_new  = meta.cu_seqlens[1:] - meta.cu_seqlens[:-1] #[B]
        is_dec = (t_new == 1)
        # ---- fast path: 所有decode序列合成一次SDPA ----
        if is_dec.any():
            q_rows = meta.cu_seqlens[:-1][is_dec]# 每条decode序列在flat里那唯一一行q的索引
            q_dec = q[q_rows].unsqueeze(2)             # [B_dec, nq, 1, dh]
            K_d, V_d = K[is_dec], V[is_dec]                          # [B_d, nq, max_L, dh] 本来就是批量的
            m_d    = meta.key_mask[is_dec][:, None, None]            # [B_d,1,1,max_L] 只要存在性mask
            o = F.scaled_dot_product_attention(q_dec, K_d, V_d, attn_mask=m_d, enable_gqa=True)   # 一次调用
            attn_out[q_rows] = self_att.o_proj(o[:, :, 0].reshape(-1, num_qhead*head_dim))

        for b in (~is_dec).nonzero().flatten().tolist():
            s = meta.seqs[b]
            t0, t1 = int(meta.cu_seqlens[b]), int(meta.cu_seqlens[b + 1])
            q_batch = q[t0: t1].transpose(0, 1)[None]#q_batch:[1, num_qhead, onebatch_len, head_dim]
            n_cache, Lq = s.num_cached, t1 - t0
            max_L_range = torch.arange(K.shape[2], device=x.device)
            causal = max_L_range[None, :] <= n_cache + torch.arange(Lq, device=x.device)[:, None]#该批次的因果屏蔽
            #amask在这里数学上和causal的结果一样，这样写的原因是key_mask是pad屏蔽，而causal是因果屏蔽，只是这里causal刚好包含了key_mask的结果
            amask = (meta.key_mask[b] & causal)[None, None] #amask:[1,1,onebatch_len,max_L]
            o = F.scaled_dot_product_attention(q_batch, K[b:b+1], V[b:b+1], attn_mask=amask, enable_gqa=True)#算attention
            attn_out[t0:t1] = self_att.o_proj(o[0].transpose(0, 1).reshape(t1 - t0, -1))
        x = x + attn_out
        h = layer.post_attention_layernorm(x)
        x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))
    x = hf.norm(x)#最终的层归一化
    cache.hash_register(meta)
    return engine.model.lm_head(x)
