import triton
import triton.language as tl #Triton 内核的专属标准库
import torch
import torch.nn.functional as F
import math
from pathlib import Path
from torch.utils.cpp_extension import load

# load 的相对路径基于当前工作目录，而不是当前 Python 文件。
_CUDA_KERNEL_DIR = Path(__file__).resolve().parent / "cuda_kernel"

cuda_kernel = load(
    name="paged_attention_decode",      # 模块名，必须与 .cpp 中 PYBIND11_MODULE 定义的一致
    sources=[
        str(_CUDA_KERNEL_DIR / "bind.cpp"),
        str(_CUDA_KERNEL_DIR / "paged_attention_decode_kernel.cu"),
    ],
    extra_cflags=["-O3"],       # 传给 C++ 编译器的额外标志
    extra_cuda_cflags=["-O3"],  # 传给 nvcc 的额外标志
    verbose=True                # 打印详细的编译过程，方便排错
)


@triton.jit
def paged_attention_decode_kernel(
    q_ptr,             # Q:  [B, Hq, D]
    k_cache_ptr,       # K:  [物理页数, Hkv, BLOCK_N, D]
    v_cache_ptr,       # V:  [物理页数, Hkv, BLOCK_N, D]
    k_scale_ptr,
    v_scale_ptr,
    page_table_ptr,    # 页表: [B, MAX_NUM_PAGES]
    seq_lens_ptr,      # 每条序列已有的 KV token 数: [B]
    output_ptr,        # 输出: [B, Hq, D]
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    MAX_NUM_PAGES: tl.constexpr,  #这次传进来的page_table里面block长度的最大值
    BLOCK_N: tl.constexpr,  #tile_block_size
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
):
    """每个program管一个q头，一共batch_size * q_head_num个program
    grid采用扁平化输入，也就是program id只有一维"""
    program_id = tl.program_id(axis=0)
    batch = program_id // NUM_Q_HEADS #标量，当前序列
    q_head = program_id % NUM_Q_HEADS #标量，当前q头

    #GQA
    group_size = NUM_Q_HEADS // NUM_KV_HEADS #num_q_heads/num_kv_heads
    kv_head = q_head // group_size #num_kv_heads

    seq_len = tl.load(seq_lens_ptr + batch) #标量，当前序列长度

    dim_offsets = tl.arange(0, HEAD_DIM) #[head_dim]

    q_ptrs = q_ptr + (batch * NUM_Q_HEADS + q_head) * HEAD_DIM + dim_offsets #[head_dim]
    q = tl.load(q_ptrs).to(tl.float32) #[head_dim]

    # online softmax 的三个状态：
        #   m_i：目前见过的最大 logits，用来避免直接 exp(很大的数)。
        #   l_i：目前所有 exp(logit - m_i) 的和，也就是 softmax 分母。
        #   acc：目前所有 value 的加权和，使用同样的 exp(logit - m_i) 权重。
        # 三者都用 FP32；即使 Q/K/V 是 BF16，也不应让累加停留在 BF16。
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32) #[head_dim]

    start_n = 0
    while start_n < seq_len:
        logical_page = start_n // BLOCK_N #标量，表示当前批次的逻辑页
        physical_page = tl.load(page_table_ptr + batch * MAX_NUM_PAGES + logical_page) #标量，表示当前的物理页

        block_size_offsets = tl.arange(0, BLOCK_N) #[block_size = 16]
        token_positions = start_n + block_size_offsets  #[block_size = 16]
        valid_tokens = token_positions < seq_len  #[block_size = 16]

        k_base = (physical_page * (NUM_KV_HEADS * BLOCK_N * HEAD_DIM)#这是跳转到该页
                   + kv_head * BLOCK_N * HEAD_DIM) #这是跳转到该头
        scale_base = (physical_page * NUM_KV_HEADS * BLOCK_N + kv_head * BLOCK_N)

        cache_offsets = block_size_offsets[:, None] * HEAD_DIM + dim_offsets[None, :] #[block_size, head_dim]

        # K/V 原来是 BF16，加载后立即转成 FP32 做分数和累加。
        #输出的指针张量的形状就是load出来的数据的形状
        k = tl.load(k_cache_ptr + k_base + cache_offsets, mask=valid_tokens[:, None], other =0.0)
        v = tl.load(v_cache_ptr + k_base + cache_offsets, mask=valid_tokens[:, None], other =0.0)
        ks = tl.load(k_scale_ptr + scale_base + block_size_offsets, mask=valid_tokens, other=0.0)
        vs = tl.load(v_scale_ptr + scale_base + block_size_offsets, mask=valid_tokens, other=0.0)
        k = k * ks[:, None].to(tl.float32)
        v = v * vs[:, None].to(tl.float32)

        scores = tl.reshape(tl.dot(q[None, :], tl.trans(k)) * SCALE, (BLOCK_N, )) #将二维变成一维
        scores = tl.where(valid_tokens, scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)

        p = tl.exp(scores - m_new)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

        start_n += BLOCK_N
    result = acc / l_i
    output_ptrs = (output_ptr + (batch * NUM_Q_HEADS + q_head) * HEAD_DIM + dim_offsets)
    tl.store(output_ptrs, result)

def page_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    batch_size, num_q_heads, head_dim = q.shape
    _, num_kv_heads, page_size, cache_head_dim = k_cache.shape

    assert q.is_cuda and k_cache.is_cuda and v_cache.is_cuda
    assert head_dim == cache_head_dim
    assert num_q_heads % num_kv_heads == 0
    assert k_cache.shape == v_cache.shape
    assert page_table.shape[0] == batch_size
    assert seq_lens.shape == (batch_size,)
    assert q.is_contiguous() and k_cache.is_contiguous()#判断这个 tensor 的底层内存布局是否与它的逻辑形状“按行优先连续排列”一致
    assert v_cache.is_contiguous() and page_table.is_contiguous()

    assert head_dim & (head_dim - 1) == 0, "demo 要求 head_dim 是 2 的幂"
    assert page_size & (page_size - 1) == 0, "demo 要求 page_size 是 2 的幂"

    output = torch.empty(
            (batch_size, num_q_heads, head_dim),
            dtype=torch.float32,
            device=q.device,
        )

    #此乃trtion路径
    # grid = (batch_size * num_q_heads,)
    # paged_attention_decode_kernel[grid](
    #         q,
    #         k_cache,
    #         v_cache,
    #         k_scale,
    #         v_scale,
    #         page_table,
    #         seq_lens,
    #         output,
    #         NUM_Q_HEADS=num_q_heads,
    #         NUM_KV_HEADS=num_kv_heads,
    #         MAX_NUM_PAGES=page_table.shape[1],
    #         BLOCK_N=page_size,
    #         HEAD_DIM=head_dim,
    #         SCALE=1.0 / math.sqrt(head_dim),
    #         num_warps=4,
    # )
    #此乃cuda路径
    cuda_kernel.paged_attention_decode_cuda(
        q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        page_table,
        seq_lens,
        output,
        page_size,
    )
    return output