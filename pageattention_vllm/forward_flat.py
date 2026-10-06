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
    rep = num_qhead // num_kvhead
    for i, layer in enumerate(hf.layers):
        self_att, mlp = layer.self_attn, layer.mlp
        h = layer.input_layernorm(x)
        q = (h @ self_att.q_proj.weight.T + self_att.q_proj.bias).view(-1, num_qhead, head_dim)#q:[ΣT,num_qhead,head_dim]
        k = (h @ self_att.k_proj.weight.T + self_att.k_proj.bias).view(-1, num_kvhead, head_dim)
        v = (h @ self_att.v_proj.weight.T + self_att.v_proj.bias).view(-1, num_kvhead, head_dim)
        q, k = rope_flat(q, k, meta.pos, inv_freq, head_dim // 2)

        cache.write(i, k, v, meta.new_block, meta.new_offset)
        K, V = cache.read(i, meta.read_block, meta.read_offset)#k:[B,H_kv,max_L,D]
        K, V = K.repeat_interleave(rep, 1), V.repeat_interleave(rep, 1)#:[B,H,max_L,D]

        attn_out = torch.empty_like(x)
        for b, s in enumerate(meta.seqs):
            t0, t1 = int(meta.cu_seqlens[b]), int(meta.cu_seqlens[b + 1])
            q_batch = q[t0: t1].transpose(0, 1)[None]#q_batch:[1, num_qhead, onebatch_len, head_dim]
            n_cache, Lq = s.num_cached, t1 - t0
            max_L_range = torch.arange(K.shape[2], device=x.device)
            causal = max_L_range[None, :] <= n_cache + torch.arange(Lq, device=x.device)[:, None]#该批次的因果屏蔽
            #amask在这里数学上和causal的结果一样，这样写的原因是key_mask是pad屏蔽，而causal是因果屏蔽，只是这里causal刚好包含了key_mask的结果
            amask = (meta.key_mask[b] & causal)[None, None] #amask:[1,1,onebatch_len,max_L]
            o = F.scaled_dot_product_attention(q_batch, K[b:b+1], V[b:b+1], attn_mask=amask)
            attn_out[t0:t1] = o[0].transpose(0, 1).reshape(t1 - t0, -1) @ self_att.o_proj.weight.T
        x = x + attn_out
        h = layer.post_attention_layernorm(x)
        x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))
    x = hf.norm(x)#最终的层归一化
    return x @ engine.model.lm_head.weight.T
