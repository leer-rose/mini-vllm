import triton
import triton.language as tl #Triton 内核的专属标准库
import torch
import torch.nn.functional as F
import math
from paged_attention_decode_kernal import page_attention_decode

@triton.jit
def paged_attention_prefill_kernel(
    q_ptr,             # Q:  [ΣT, Hq, D]
    k_cache_ptr,       # K:  [物理页数, Hkv, BLOCK_N, D]
    v_cache_ptr,       # V:  [物理页数, Hkv, BLOCK_N, D]
    k_scale_ptr,       # Ks: [物理页数, Hkv, BLOCK_N]
    v_scale_ptr,       # Vs: [物理页数, Hkv, BLOCK_N]
    page_table_ptr,    # 页表: [B, MAX_NUM_PAGES]
    seq_lens_ptr,      # 每条序列已有的 KV token 数: [B]
    output_ptr,        # 输出: [B, Hq, D]
    cu_seqlens_ptr,      # [B+1],q的索引
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    MAX_NUM_PAGES,  #这次传进来的page_table里面block长度的最大值
    BLOCK_N: tl.constexpr,  #tile_block_size，单次处理的len维长度
    BLOCK_M: tl.constexpr,  #单次处理的q维度长度
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
):
    """动态的是 q_begin/q_end/q_len，固定的是 [BLOCK_M, BLOCK_N, HEAD_DIM] 这些 tile；
        所有动态长度都转化成运行时地址、循环边界和 mask。"""
    pid_m = tl.program_id(axis=0)
    q_head = tl.program_id(axis=1) #标量，当前q头
    batch = tl.program_id(axis=2) #标量，当前序列
    
    #GQA
    group_size = NUM_Q_HEADS // NUM_KV_HEADS #num_q_heads/num_kv_heads
    kv_head = q_head // group_size #num_kv_heads

    seq_len = tl.load(seq_lens_ptr + batch) #标量，当前序列总长
    q_start = tl.load(cu_seqlens_ptr + batch)
    q_end = tl.load(cu_seqlens_ptr + batch + 1) #区间
    q_len = q_end - q_start #new_token_len
    past_len = seq_len - q_len


    start_m = pid_m * BLOCK_M
    # 短序列多启动的 tile 直接退出
    if start_m >= q_len:
        return


    dim_offsets = tl.arange(0, HEAD_DIM) #[head_dim]
    n_offsets = tl.arange(0, BLOCK_N) #[block_size]
    m_offsets = tl.arange(0, BLOCK_M)

    
    m_i = tl.full([BLOCK_M], float("-inf"),dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M],dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32) #[head_dim]

    kv_end = tl.minimum(seq_len, past_len + start_m + BLOCK_M)
    mask_m = (m_offsets + q_start + start_m) < q_end #[BLOCK_M]
    q_ptrs = q_ptr + ((m_offsets + q_start + start_m)[:, None] * \
                        NUM_Q_HEADS + q_head) * HEAD_DIM + dim_offsets #[BLOCK_M, HEAD_DIM]
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32) #[BLOCK_M, HEAD_DIM]

    start_n = 0
    while start_n < kv_end:
        logical_page = start_n // BLOCK_N #标量，表示当前批次的逻辑页
        physical_page = tl.load(page_table_ptr + batch * MAX_NUM_PAGES + logical_page) #标量，表示当前的物理页


        token_positions = start_n + n_offsets  #[block_size]
        mask_n = token_positions < seq_len  #[BLOCK_N]
        causal = (m_offsets + past_len + start_m)[:, None] >= start_n + n_offsets[None, :] #[BLOCK_M,BLOCK_N]

        k_base = (physical_page * (NUM_KV_HEADS * BLOCK_N * HEAD_DIM)#这是跳转到该页
                    + kv_head * BLOCK_N * HEAD_DIM) #这是跳转到该头
        scale_base = (physical_page * NUM_KV_HEADS * BLOCK_N + kv_head * BLOCK_N)

        cache_offsets = n_offsets[:, None] * HEAD_DIM + dim_offsets[None, :] #[block_size, head_dim]

        k = tl.load(k_cache_ptr + k_base + cache_offsets, mask=mask_n[:, None], other =0.0)
        v = tl.load(v_cache_ptr + k_base + cache_offsets, mask=mask_n[:, None], other =0.0)
        ks = tl.load(k_scale_ptr + scale_base + n_offsets, mask=mask_n, other=0.0)
        vs = tl.load(v_scale_ptr + scale_base + n_offsets, mask=mask_n, other=0.0)
        k = k * ks[:, None].to(tl.float32)
        v = v * vs[:, None].to(tl.float32)


        scores = tl.dot(q, tl.trans(k)) * SCALE #[BLOCK_M, BLOCK_N]
        scores = tl.where(causal, scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1)) #[BLOCK_M]
        alpha = tl.exp(m_i - m_new) #[BLOCK_M]

        p = tl.exp(scores - m_new[:, None]) #[BLOCK_M, BLOCK_N]

        l_i = l_i * alpha + tl.sum(p, axis=1) #[BLOCK_M]
        acc = acc * alpha[:, None] + tl.dot(p , v) #[BLOCK_M, HEAD_DIM]
        m_i = m_new

        start_n += BLOCK_N
    output_ptrs = output_ptr + ((m_offsets + q_start + start_m)[:, None] * NUM_Q_HEADS + q_head) * HEAD_DIM\
                + dim_offsets[None, :] #[BLOCK_M, HEAD_DIM]
    tl.store(output_ptrs, acc / l_i[:, None], mask=mask_m[:,None])


def page_attention_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cu_seqlens: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_q_len,
) -> torch.Tensor:
    BLOCK_M = 128
    split_page_num = 32 #512
    total_new_token_len, num_q_heads, head_dim = q.shape
    _, num_kv_heads, page_size, cache_head_dim = k_cache.shape
    batch_size = page_table.shape[0]
    max_page_num = page_table.shape[1]

    assert q.is_cuda and k_cache.is_cuda and v_cache.is_cuda
    assert head_dim == cache_head_dim
    assert num_q_heads % num_kv_heads == 0
    assert k_cache.shape == v_cache.shape
    assert q.is_contiguous() and k_cache.is_contiguous()#判断这个 tensor 的底层内存布局是否与它的逻辑形状“按行优先连续排列”一致
    assert v_cache.is_contiguous() and page_table.is_contiguous()

    assert head_dim & (head_dim - 1) == 0, "demo 要求 head_dim 是 2 的幂"
    assert page_size & (page_size - 1) == 0, "demo 要求 page_size 是 2 的幂"

    output = torch.empty(
        total_new_token_len, num_q_heads, head_dim,
        dtype=torch.float32,
        device=q.device,
    )#[ΣT,num_qhead,head_dim]

    if max_q_len == 1:
        return page_attention_decode(q, k_cache, v_cache, k_scale, v_cache, page_table, seq_lens)
    elif batch_size <= 2 and max_page_num >= 8 * split_page_num:
        split_count = -(-max_page_num // split_page_num)
        BLOCK_S = 4
        # B: batch size，Hq: Q 头数，S: split 数量，D: head_dim
        partial_m = torch.empty((batch_size, num_q_heads, max_q_len, split_count), device=q.device, dtype=torch.float32)
        partial_l = torch.empty_like(partial_m)
        partial_acc = torch.empty((batch_size, num_q_heads, max_q_len, split_count, head_dim), device=q.device, dtype=torch.float32)
        grid1 = (
                batch_size,
                num_q_heads,
                split_count,
            )
        partial_kernel[grid1](
            q,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            page_table,
            partial_m,
            partial_l,
            partial_acc,
            seq_lens,
            cu_seqlens,
            split_count,
            max_q_len,
            num_q_heads,
            num_kv_heads,
            max_page_num,
            BLOCK_N=page_size,
            BLOCK_M=BLOCK_M,
            HEAD_DIM=head_dim,
            SCALE=1.0 / math.sqrt(head_dim),
            tokens_per_split = split_page_num * page_size
        )
        grid2 = (batch_size, num_q_heads)
        merge_kernel[grid2](
            partial_m,
            partial_l,
            partial_acc,
            cu_seqlens,
            output,
            split_count,
            max_q_len,
            NUM_Q_HEADS=num_q_heads,
            BLOCK_M=BLOCK_M,
            HEAD_DIM=head_dim,
            BLOCK_S=BLOCK_S,
        )
    else:
        grid = (triton.cdiv(max_q_len, BLOCK_M),
                num_q_heads,
                batch_size,)
        paged_attention_prefill_kernel[grid](
                    q,
                    k_cache,
                    v_cache,
                    k_scale,
                    v_scale,
                    page_table,
                    seq_lens,
                    output,
                    cu_seqlens,
                    NUM_Q_HEADS=num_q_heads,
                    NUM_KV_HEADS=num_kv_heads,
                    MAX_NUM_PAGES=max_page_num,
                    BLOCK_N=page_size,
                    BLOCK_M=BLOCK_M,
                    HEAD_DIM=head_dim,
                    SCALE=1.0 / math.sqrt(head_dim),
                    num_warps=4,
        )
    return output #[ΣT,num_qhead,head_dim]

@triton.jit
def partial_kernel(
    q_ptr,             # Q:  [ΣT, Hq, D]
    k_cache_ptr,       # K:  [物理页数, Hkv, BLOCK_N, D]
    v_cache_ptr,       # V:  [物理页数, Hkv, BLOCK_N, D]
    k_scale_ptr,       # Ks: [物理页数, Hkv, BLOCK_N]
    v_scale_ptr,       # Vs: [物理页数, Hkv, BLOCK_N]
    page_table_ptr,    # 页表: [B, MAX_NUM_PAGES]
    partial_m_ptr,     #[batch_size, num_q_heads, max_q_len, split_count]
    partial_l_ptr,         #[batch_size, num_q_heads, max_q_len, split_count]
    partial_acc_ptr,       #[batch_size, num_q_heads, max_q_len, split_count, head_dim]
    seq_lens_ptr,      # 每条序列已有的 KV token 数: [B]
    cu_seqlens_ptr,      # [B+1],q的索引
    split_count,
    max_q_len,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    MAX_NUM_PAGES,  #这次传进来的page_table里面block长度的最大值
    BLOCK_N: tl.constexpr,  #tile_block_size，单次处理的len维长度
    BLOCK_M: tl.constexpr,  #单次处理的q维度长度
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    tokens_per_split: tl.constexpr
):
    batch = tl.program_id(axis=0)
    q_head = tl.program_id(axis=1)
    split_id = tl.program_id(axis=2)


    group_size = NUM_Q_HEADS // NUM_KV_HEADS #num_q_heads/num_kv_heads
    kv_head = q_head // group_size #num_kv_heads
    seq_len = tl.load(seq_lens_ptr + batch) #标量，当前序列总长

    q_start = tl.load(cu_seqlens_ptr + batch)
    q_end = tl.load(cu_seqlens_ptr + batch + 1) #区间
    q_len = q_end - q_start #new_token_len
    past_len = seq_len - q_len
    
    split_start = split_id * tokens_per_split
    split_end = min(split_start + tokens_per_split, seq_len)

    dim_offsets = tl.arange(0, HEAD_DIM) #[head_dim]
    n_offsets = tl.arange(0, BLOCK_N) #[block_size]
    m_offsets = tl.arange(0, BLOCK_M)

    start_m = 0
    while start_m < q_len:
        m_i = tl.full([BLOCK_M], float("-inf"),dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M],dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32) #[head_dim

        mask_m = (m_offsets + q_start + start_m) < q_end #[BLOCK_M]

        kv_end = tl.minimum(split_end, past_len + start_m + BLOCK_M)
        q_ptrs = q_ptr + ((m_offsets + q_start + start_m)[:, None] * \
                            NUM_Q_HEADS + q_head) * HEAD_DIM + dim_offsets #[BLOCK_M, HEAD_DIM]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32) #[BLOCK_M, HEAD_DIM]

        start_n = split_start
        while start_n < kv_end:
            logical_page = start_n // BLOCK_N

            physical_page = tl.load(
                page_table_ptr
                + batch * MAX_NUM_PAGES
                + logical_page
            )

            token_positions = start_n + n_offsets  #[block_size]
            mask_n = token_positions < seq_len  #[BLOCK_N]
            causal = (m_offsets + past_len + start_m)[:, None] >= start_n + n_offsets[None, :] #[BLOCK_M,BLOCK_N]
    
            k_base = (physical_page * (NUM_KV_HEADS * BLOCK_N * HEAD_DIM)#这是跳转到该页
                        + kv_head * BLOCK_N * HEAD_DIM) #这是跳转到该头
            scale_base = (physical_page * NUM_KV_HEADS * BLOCK_N + kv_head * BLOCK_N)
    
            cache_offsets = n_offsets[:, None] * HEAD_DIM + dim_offsets[None, :] #[block_size, head_dim]
    
            k = tl.load(k_cache_ptr + k_base + cache_offsets, mask=mask_n[:, None], other =0.0)
            v = tl.load(v_cache_ptr + k_base + cache_offsets, mask=mask_n[:, None], other =0.0)
            ks = tl.load(k_scale_ptr + scale_base + n_offsets, mask=mask_n, other=0.0)
            vs = tl.load(v_scale_ptr + scale_base + n_offsets, mask=mask_n, other=0.0)
            k = k * ks[:, None].to(tl.float32)
            v = v * vs[:, None].to(tl.float32)
    
    
            scores = tl.dot(q, tl.trans(k)) * SCALE #[BLOCK_M, BLOCK_N]
            scores = tl.where(causal, scores, float("-inf"))
    
            m_new = tl.maximum(m_i, tl.max(scores, axis=1)) #[BLOCK_M]
            m_new = tl.where(m_new == float("-inf"), 0.0, m_new)

            alpha = tl.exp(m_i - m_new) #[BLOCK_M]
    
            p = tl.exp(scores - m_new[:, None]) #[BLOCK_M, BLOCK_N]
    
            l_i = l_i * alpha + tl.sum(p, axis=1) #[BLOCK_M]
            acc = acc * alpha[:, None] + tl.dot(p , v) #[BLOCK_M, HEAD_DIM]
            m_i = m_new

            start_n += BLOCK_N

        partial_m_ptrs = partial_m_ptr + ((batch * NUM_Q_HEADS + q_head) * max_q_len + start_m + m_offsets) * split_count + split_id
        partial_l_ptrs = partial_l_ptr + ((batch * NUM_Q_HEADS + q_head) * max_q_len + start_m + m_offsets) * split_count + split_id
        partial_acc_ptrs = partial_acc_ptr + (((batch * NUM_Q_HEADS + q_head) * max_q_len + start_m + m_offsets[:, None])\
                            * split_count + split_id) * HEAD_DIM + dim_offsets[None, :]
        tl.store(partial_m_ptrs, m_i, mask=mask_m)
        tl.store(partial_l_ptrs, l_i, mask=mask_m)
        tl.store(partial_acc_ptrs, acc, mask=mask_m[:, None])
        start_m += BLOCK_M

@triton.jit
def merge_kernel(
    partial_m_ptr,     #[batch_size, num_q_heads, max_q_len, split_count]
    partial_l_ptr,         #[batch_size, num_q_heads, max_q_len, split_count]
    partial_acc_ptr,       #[batch_size, num_q_heads, max_q_len, split_count, head_dim]
    cu_seqlens_ptr,      # [B+1],q的索引
    output_ptr,
    split_count,
    max_q_len,
    NUM_Q_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,  #单次处理的q维度长度
    BLOCK_S: tl.constexpr, #单次处理的split_count数量
    HEAD_DIM: tl.constexpr,
):
    batch = tl.program_id(axis=0)
    q_head = tl.program_id(axis=1)

    q_start = tl.load(cu_seqlens_ptr + batch)
    q_end = tl.load(cu_seqlens_ptr + batch + 1) #区间
    q_len = q_end - q_start #new_token_len
    
    dim_offsets = tl.arange(0, HEAD_DIM) #[head_dim]
    m_offsets = tl.arange(0, BLOCK_M)
    s_offsets = tl.arange(0, BLOCK_S) #[BLOCK_S]

    start_m = 0
    while start_m < q_len:
        mask_m = (m_offsets + q_start + start_m) < q_end #[BLOCK_M]
        global_m = tl.full([BLOCK_M], float("-inf"),dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M],dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32) #[head_dim

        start_s = 0
        while start_s < split_count:
            mask_s = (s_offsets + start_s) < split_count

            partial_m_ptrs = partial_m_ptr + ((batch * NUM_Q_HEADS + q_head) * max_q_len\
                    + start_m + m_offsets[:, None]) * split_count + start_s + s_offsets[None, :]
            partial_l_ptrs = partial_l_ptr + ((batch * NUM_Q_HEADS + q_head) * max_q_len\
                    + start_m + m_offsets[:, None]) * split_count + start_s + s_offsets[None, :]
            partial_acc_ptrs = partial_acc_ptr + (((batch * NUM_Q_HEADS + q_head) * max_q_len + start_m + m_offsets[:, None, None])\
                                * split_count + start_s + s_offsets[None, :, None]) * HEAD_DIM + dim_offsets[None, None, :]
            partial_m = tl.load(partial_m_ptrs, mask=mask_m[:, None] * mask_s[None, :], other=float("-inf")) #[BLOCK_M, split_count]
            partial_i = tl.load(partial_l_ptrs, mask=mask_m[:, None] * mask_s[None, :], other=0.0) #[BLOCK_M, split_count]
            partial_acc = tl.load(partial_acc_ptrs, mask=mask_m[:, None, None] * mask_s[None, :, None], other=0.0) #[BLOCK_M, split_count, HEAD_DIM]

            chunk_m = tl.max(partial_m, axis=1) #[BLOCK_M]
            new_m = tl.maximum(global_m, chunk_m) #[BLOCK_M]
            alpha = tl.exp(partial_m - new_m[:, None])#[BLOCK_M, BLOCK_S]
            old_scale = tl.exp(global_m - new_m)
            l_i = l_i * old_scale + tl.sum(partial_i * alpha, axis=1)#[BLOCK_M]
            acc = acc * old_scale[:, None] + tl.sum(partial_acc * alpha[:, :, None], axis=1)#[BLOCK_M, HEAD_DIM]
            global_m = new_m

            start_s += BLOCK_S
        output_ptrs = output_ptr + ((q_start + start_m + m_offsets[:, None]) * NUM_Q_HEADS + q_head) * HEAD_DIM + dim_offsets[None, :]
        tl.store(output_ptrs, acc / l_i[:, None], mask=mask_m[:, None])

        start_m += BLOCK_M

