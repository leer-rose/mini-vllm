"""一个从 Triton 向量加法走到 PagedAttention 的可运行教程。

运行：
    .venv/bin/python triton_paged_attention_demo.py

建议按下面的顺序阅读：
    1. vector_add_kernel：program、指针、mask、launch grid。
    2. paged_attention_kernel：页表寻址、GQA、online softmax。
    3. reference_attention：用 PyTorch 算出可信的参考答案。
    4. main：准备乱序物理页，并检查 Triton 的计算结果。

这个文件故意只实现“每条序列生成一个 token”的 decode attention。
它不包含 prefill、INT8 KV、split-KV 和自动调参，方便先看清核心原理。
"""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl #Triton 内核的专属标准库


# ============================================================================
# 第一部分：最小的 Triton kernel——向量加法
# ============================================================================
@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """一个 program 处理 BLOCK_SIZE 个元素。

    注意：这个函数由 GPU 执行，不是普通的 Python 逐元素循环。
    x_ptr、y_ptr、output_ptr 是 GPU 内存地址；地址加上整数偏移后，
    就可以通过 tl.load/tl.store 读写对应的数据。
    """
    # 可以先把 program 理解为一个独立工作的线程块。
    # 在维度 0 上启动了多个 program，program_id 就是当前块的编号。
    pid = tl.program_id(axis=0)

    # 当前 program 负责 [block_start, block_start + BLOCK_SIZE) 这个区间。
    block_start = pid * BLOCK_SIZE

    # tl.arange(0, BLOCK_SIZE) 生成一小段整数向量，例如 [0, 1, ..., 255]。
    # Triton 要求这里的 BLOCK_SIZE 是编译期常量，所以标注为 tl.constexpr。
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 最后一个块可能越过数组末尾。例如数组有 1000 个元素，每块 256 个，
    # 第 4 个块只有 232 个有效元素。mask 防止越界读写。
    mask = offsets < n_elements

    # tl.load 接收一组地址，因此一次加载的是一小段向量，而非一个标量。
    # other=0 表示无效位置在加载时使用 0；这些位置最终不会被写回。
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    # 这里的加法作用于整个小向量，由编译器映射到 GPU 指令。
    output = x + y

    # 只有 mask=True 的地址会真正写入，保护数组末尾之外的内存。
    tl.store(output_ptr + offsets, output, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """在 Python 侧分配输出、计算 grid，然后启动 GPU kernel。"""
    output = torch.empty_like(x)
    n_elements = x.numel()

    # BLOCK_SIZE 是每个 program 处理的元素数，不是整个数组的大小。
    BLOCK_SIZE = 256

    # cdiv 是向上取整除法：1000 个元素需要 ceil(1000 / 256) = 4 个块。
    # grid 是一维时，它对应 kernel 中 tl.program_id(axis=0) 的取值范围。
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    # 这是 Triton 特有的启动语法，不能像普通函数一样直接写 kernel(...)。
    # 位置参数在方括号后面传入；编译期常量可以用关键字参数传入。
    vector_add_kernel[grid](
        x,
        y,
        output,
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output


# ============================================================================
# 第二部分：PagedAttention decode kernel
# ============================================================================
@triton.jit
def paged_attention_kernel(
    q_ptr,             # Q:  [B, Hq, D]
    k_cache_ptr,       # K:  [物理页数, Hkv, BLOCK_N, D]
    v_cache_ptr,       # V:  [物理页数, Hkv, BLOCK_N, D]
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
    """每个 program 计算一条序列的一个 Q 头。

    逻辑关系：
        program -> (batch, q_head)
        一个 Q 头 -> 一个共享的 KV 头
        一个 KV 头 -> 按逻辑顺序遍历若干物理页

    为突出原理，本 demo 假设所有输入都是 contiguous（内存连续），
    且 BLOCK_N、HEAD_DIM 都是 2 的幂。真实工程通常还会传入各维 stride，
    并用 BLOCK_D + mask 支持不是 2 的幂的 head_dim。
    """
    # 启动 grid 时把 B 和 Hq 展平成一维，这里还原出两个逻辑下标。
    # 对二维 grid 也可以写 program_id(0)、program_id(1)，这里顺便展示展平方式。
    program_id = tl.program_id(axis=0)
    batch = program_id // NUM_Q_HEADS #标量，当前序列
    q_head = program_id % NUM_Q_HEADS #标量，当前q头

    # GQA：多个 Q 头共享一个 KV 头。
    # 例如 Hq=4、Hkv=2，则 Q 头 [0,1] 用 KV 头 0，Q 头 [2,3] 用 KV 头 1。
    group_size = NUM_Q_HEADS // NUM_KV_HEADS #num_q_heads/num_kv_heads
    kv_head = q_head // group_size #num_kv_heads

    # 一条序列可能比其他序列短，所以长度必须按 batch 单独加载。
    seq_len = tl.load(seq_lens_ptr + batch) #标量，当前序列长度

    # d_offsets = [0, 1, ..., D-1]，用于一次加载一个 attention head 的向量。
    dim_offsets = tl.arange(0, HEAD_DIM) #[head_dim]

    # 连续 Q 张量 [B, Hq, D] 中，(batch, q_head) 对应的起始地址是：
    #     ((batch * Hq + q_head) * D)
    q_ptrs = q_ptr + (batch * NUM_Q_HEADS + q_head) * HEAD_DIM + dim_offsets #[head_dim]
    q = tl.load(q_ptrs).to(tl.float32) #[head_dim]

    # online softmax 的三个状态：
    #   m_i：目前见过的最大 logits，用来避免直接 exp(很大的数)。
    #   l_i：目前所有 exp(logit - m_i) 的和，也就是 softmax 分母。
    #   acc：目前所有 value 的加权和，使用同样的 exp(logit - m_i) 权重。
    # 三者都用 FP32；即使 Q/K/V 是 BF16，也不应让累加停留在 BF16。
    # 如果不怕exp(大数)溢出的话是可以不用m_i的，只用将l_i和acc一直加就行了
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32) #[head_dim]

    # 每次处理一个逻辑页。本 demo 的“页大小”和“计算 tile 大小”相同，
    # 所以循环一次恰好读一个物理页，更容易看清页表和 attention 的关系。
    start_n = 0
    while start_n < seq_len:
        # 页表的关键：逻辑页号 != 物理页号。
        # 第 0、1、2 个逻辑页可能分别存放在物理页 7、2、11 中。
        logical_page = start_n // BLOCK_N #标量
        physical_page = tl.load(
            page_table_ptr + batch * MAX_NUM_PAGES + logical_page
        ) #标量

        # 一个页内包含 BLOCK_N 个 token 的 K/V。
        # n_offsets 是页内槽位，token 的全局逻辑位置则是 start_n + n_offsets。
        n_offsets = tl.arange(0, BLOCK_N) #[tile_block_size = 16]
        token_positions = start_n + n_offsets  #[tile_block_size = 16]
        valid_tokens = token_positions < seq_len  #[tile_block_size = 16]

        # K cache 的连续布局是 [page, kv_head, slot, d]。
        # 先把 (page, kv_head) 定位到当前页、当前 KV 头的起始地址，
        # 再加上 slot * D + d，形成 [BLOCK_N, HEAD_DIM] 的二维地址块。
        k_base = (
            physical_page * (NUM_KV_HEADS * BLOCK_N * HEAD_DIM)#这是一页的地址增量
            + kv_head * BLOCK_N * HEAD_DIM
        ) #标量，当前k和v的增量地址
        cache_offsets = n_offsets[:, None] * HEAD_DIM + dim_offsets[None, :] #[tile_block_size, head_dim]

        # 最后一页可能没写满，mask=valid_tokens 防止读取页外数据。
        # K/V 原来是 BF16，加载后立即转成 FP32 做分数和累加。
        k = tl.load(
            k_cache_ptr + k_base + cache_offsets,
            mask=valid_tokens[:, None],
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_cache_ptr + k_base + cache_offsets,
            mask=valid_tokens[:, None],
            other=0.0,
        ).to(tl.float32)

        # q 是 [D]，k 是 [N, D]。q[None, :] * k 后沿 D 维求和，
        # 得到 [N]，也就是当前 query 对当前页 N 个 key 的 QK^T。
        # 这里用乘法和 tl.sum 而非 tl.dot，是为了让入门版本更容易阅读。
        scores = tl.sum(q[None, :] * k, axis=1) * SCALE

        # 无效 token 不能参与 softmax。设为 -inf 后，exp(-inf - m) 等于 0。
        scores = tl.where(valid_tokens, scores, float("-inf")) #valid_tokens为真取scores的值，为假取-inf

        # 新块到来后，最大值可能改变，因此要更新 m_i。
        m_new = tl.maximum(m_i, tl.max(scores, axis=0))

        # 旧状态使用的是旧最大值，现在改用 m_new，必须乘 alpha 修正。
        # 第一次循环 m_i=-inf，alpha=0，正好清空初始化为零的旧状态。
        # 也就是保持所有的
        alpha = tl.exp(m_i - m_new)

        # 当前页在新的最大值下的未归一化 softmax 权重。
        # 无效位置的分数仍为 -inf，所以对应权重自然为 0。
        p = tl.exp(scores - m_new)

        # 先修正旧分母和旧累积值，再加入当前页的贡献。
        # tl.sum(p[:, None] * v, axis=0) 等价于当前页的 p @ V，结果是 [D]。
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

        # 进入下一个逻辑页；下一次循环会重新查页表，而不是假设物理页连续。
        start_n += BLOCK_N

    # acc 和 l_i 使用的是同一套未归一化权重，最后相除才得到真正 softmax 的 PV。
    # decode 时 seq_len >= 1，因此至少有一个有效 token，不会除以零。
    result = acc / l_i

    # 输出采用连续布局 [B, Hq, D]。demo 保留 FP32 输出，便于检查数值误差。
    output_ptrs = (
        output_ptr
        + (batch * NUM_Q_HEADS + q_head) * HEAD_DIM
        + dim_offsets
    ) #[head_dim]
    tl.store(output_ptrs, result)


def paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """PagedAttention 的 Python 启动器。

    q:          [B, Hq, D]
    k_cache:    [num_pages, Hkv, page_size, D]
    v_cache:    与 k_cache 形状相同
    page_table: [B, max_num_pages]，每一行是逻辑页到物理页的映射
    seq_lens:   [B]，包含本次 decode 刚写入的那个 token
    """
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

    # tl.arange 需要 2 的幂；真实实现一般用更大的 BLOCK_D 配合 mask。
    assert head_dim & (head_dim - 1) == 0, "demo 要求 head_dim 是 2 的幂"
    assert page_size & (page_size - 1) == 0, "demo 要求 page_size 是 2 的幂"

    output = torch.empty(
        (batch_size, num_q_heads, head_dim),
        dtype=torch.float32,
        device=q.device,
    )

    # 一共启动 B * Hq 个 program，每个负责一个 (batch, q_head)。
    grid = (batch_size * num_q_heads,)
    paged_attention_kernel[grid](
        q,
        k_cache,
        v_cache,
        page_table,
        seq_lens,
        output,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        MAX_NUM_PAGES=page_table.shape[1],
        BLOCK_N=page_size,
        HEAD_DIM=head_dim,
        SCALE=1.0 / math.sqrt(head_dim),
        num_warps=4,
    )
    return output


# ============================================================================
# 第三部分：PyTorch 参考答案
# ============================================================================
def reference_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """故意先把 K/V gather 成连续张量，再调用 PyTorch SDPA。

    这正是 PagedAttention kernel 想替代的高层计算路径：
        页池 -> gather 出稠密 K/V -> scaled_dot_product_attention
    """
    batch_size, num_q_heads, head_dim = q.shape
    _, num_kv_heads, page_size, _ = k_cache.shape
    max_num_pages = page_table.shape[1]
    max_num_tokens = max_num_pages * page_size

    # 为批次中每条序列构造 [0, 1, ..., max_num_tokens-1] 的逻辑位置。
    positions = torch.arange(max_num_tokens, device=q.device)
    logical_pages = positions // page_size
    slots = positions % page_size

    # page_table[:, logical_pages] 对每一行页表查表，得到 [B, max_num_tokens]。
    # 短序列的页表末尾用 -1 填充；这些位置稍后会全部被 attention mask 屏蔽。
    # clamp_min(0) 只是为了让下面的 gather 地址合法，不代表这些位置参与计算。
    physical_pages = page_table[:, logical_pages].clamp_min(0)
    gather_slots = slots.expand(batch_size, -1)

    # 两个高级索引同时给出物理页和页内槽位。
    # gather 后的形状是 [B, T, Hkv, D]，再转成 [B, Hkv, T, D]。
    k = k_cache[physical_pages, :, gather_slots, :].transpose(1, 2)
    v = v_cache[physical_pages, :, gather_slots, :].transpose(1, 2)
    k = k.reshape(batch_size, num_kv_heads, max_num_tokens, head_dim).float()
    v = v.reshape(batch_size, num_kv_heads, max_num_tokens, head_dim).float()

    # 参考答案显式复制 KV 头，方便看清 GQA 的共享关系。
    # Triton kernel 不需要复制，而是通过 kv_head = q_head // group_size 共享。
    group_size = num_q_heads // num_kv_heads
    k = k.repeat_interleave(group_size, dim=1)
    v = v.repeat_interleave(group_size, dim=1)

    # mask 形状 [B, 1, 1, T]，可以广播到所有 Q 头和唯一的 decode query。
    # 每条序列只保留自己真实长度内的 K/V，页表尾部的填充位置全部被屏蔽。
    key_mask = positions[None, None, None, :] < seq_lens[:, None, None, None]

    # decode 只有一个 query，所以在 Q 的长度维补上 1：
    # q [B, Hq, D] -> [B, Hq, 1, D]。
    output = F.scaled_dot_product_attention(
        q.unsqueeze(2).float(),
        k,
        v,
        attn_mask=key_mask,
    )
    return output[:, :, 0]


# ============================================================================
# 第四部分：构造数据并运行
# ============================================================================
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("这个 demo 需要 CUDA GPU；请先在支持 CUDA 的环境运行。")

    device = torch.device("cuda")
    torch.manual_seed(0)

    print("=" * 64)
    print("示例 1：向量加法（故意让 1000 不能被 256 整除，以测试 mask）")
    x = torch.randn(1000, device=device)
    y = torch.randn(1000, device=device)
    actual_add = vector_add(x, y)
    expected_add = x + y
    torch.testing.assert_close(actual_add, expected_add)
    print(f"通过：输入前 4 项 {x[:4].tolist()}")
    print(f"      输出前 4 项 {actual_add[:4].tolist()}")

    print("=" * 64)
    print("示例 2：跨物理页的 GQA PagedAttention")

    # 这些长度特意覆盖：
    #   1  -> 只有一个 token；
    #   15 -> 最后一页缺 1 个 token；
    #   16 -> 恰好一个完整页；
    #   17 -> 第二页只有 1 个 token；
    #   33 -> 遍历三页，且最后一页只有 1 个 token。
    lengths = [1, 15, 16, 17, 33]
    batch_size = len(lengths)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    page_size = 16
    num_pages = 32
    max_num_pages = math.ceil(max(lengths) / page_size)

    # Q/K/V 使用 BF16 模拟真实模型；kernel 内的分数、softmax 和累加使用 FP32。
    q = torch.randn(
        batch_size, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        num_pages, num_kv_heads, page_size, head_dim,
        device=device, dtype=torch.bfloat16,
    )
    v_cache = torch.randn_like(k_cache)
    seq_lens = torch.tensor(lengths, device=device, dtype=torch.int32)

    # 页表未使用的格子填 -1，提醒自己它们不是有效物理页。
    page_table = torch.full(
        (batch_size, max_num_pages), -1, device=device, dtype=torch.int32
    )

    # 用随机排列分配物理页，确保逻辑上相邻的页在物理内存中通常不连续。
    # 这比直接填 [0, 1, 2] 更容易发现“忘了查页表”之类的错误。
    shuffled_pages = torch.randperm(num_pages, device=device, dtype=torch.int32)
    next_page = 0
    for batch, length in enumerate(lengths):
        needed_pages = math.ceil(length / page_size)
        physical_pages = shuffled_pages[next_page:next_page + needed_pages]
        page_table[batch, :needed_pages] = physical_pages
        next_page += needed_pages

    print(f"序列长度: {lengths}")
    print(f"Q/KV 头数: {num_q_heads}/{num_kv_heads}，每个 KV 头服务 2 个 Q 头")
    print(f"页大小: {page_size}，head_dim: {head_dim}")
    print("每条序列的逻辑页 -> 物理页（-1 表示未使用）：")
    print(page_table.cpu().tolist())

    actual = paged_attention(q, k_cache, v_cache, page_table, seq_lens)
    expected = reference_attention(q, k_cache, v_cache, page_table, seq_lens)

    # GPU 是异步执行的。assert_close 在比较时会取得结果，因此也能暴露 kernel 错误。
    # Triton 与 PyTorch 的归约顺序、exp 实现可能略有不同，所以允许很小的浮点误差。
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    max_error = (actual - expected).abs().max().item()
    print(f"通过：输出形状 {tuple(actual.shape)}，最大绝对误差 {max_error:.3e}")
    print("第一个序列、第一个 Q 头的输出前 4 项：")
    print(f"  Triton:  {actual[0, 0, :4].tolist()}")
    print(f"  PyTorch: {expected[0, 0, :4].tolist()}")

    print("=" * 64)
    print("两个示例都通过了。")
    print("下一步建议：把 seq_lens 改成其他边界值，或交换两个逻辑页的物理页号，")
    print("观察结果是否仍与 reference_attention 一致。性能测试请使用 CUDA events。")


if __name__ == "__main__":
    main()
