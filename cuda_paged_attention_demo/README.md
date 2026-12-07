# CUDA PagedAttention 教学 Demo

这个目录是独立的 CUDA C++ 教程，不会修改或接入现有的 `pageattention_vllm/` 推理路径。

目标不是一上来写最快的 kernel，而是完成下面这条闭环：

```text
理解线程组织 -> 写 kernel -> 显式管理显存 -> 编译运行 -> 与 CPU 对拍
```

`paged_attention_demo.cu` 包含两个实际运行在 GPU 上的示例：

1. **向量加法**：学会 `__global__`、grid/block、线程编号、边界检查、显存分配和拷贝。
2. **单 token PagedAttention decode**：学会页表寻址、GQA、shared memory 归约、线程同步和 online softmax。

## 1. 编译和运行

以下命令都从项目根目录执行：

```bash
cd /home/augenster/pytorch_and_model
```

### 使用系统 CUDA Toolkit

如果 `nvcc --version` 能正常输出：

```bash
nvcc -std=c++17 -O2 -arch=native \
  cuda_paged_attention_demo/paged_attention_demo.cu \
  -o /tmp/cuda_paged_attention_demo

/tmp/cuda_paged_attention_demo
```

`-arch=native` 让本机 `nvcc` 为当前 GPU 生成代码，适合这个本地教程。需要把二进制复制到其他 GPU 时，应显式选择对应的架构，而不是沿用这个选项。

### 使用本项目的本地编译器

当前机器原本没有完整 `nvcc`，本 demo 使用现有 `.venv` 中的独立 CUDA 13.5 编译器。它不会替换 PyTorch 的 CUDA 12.8 runtime，也不需要 sudo。

如果在新环境重建：

```bash
.venv/bin/python -m pip install nvidia-cuda-nvcc==13.5.37
```

当前 Python 3.14 环境下的编译命令是：

```bash
.venv/lib/python3.14/site-packages/nvidia/cu13/bin/nvcc \
  -std=c++17 -O2 -arch=native \
  cuda_paged_attention_demo/paged_attention_demo.cu \
  -o /tmp/cuda_paged_attention_demo

/tmp/cuda_paged_attention_demo
```

如果 Python 版本不同，需要相应修改路径中的 `python3.14`。编译产物放在 `/tmp`，不会进入 git 工作树。

本次在 RTX 5070 Laptop 上的运行结果：

```text
向量加法：通过
PagedAttention：通过
最大绝对误差：8.940697e-08
```

误差数值可能随 GPU、编译器版本和浮点归约顺序略有变化，不期待不同平台位级一致。

## 2. 按什么顺序读源码

### 第一步：向量加法

先看 `vector_add_kernel`，再看 `run_vector_add_demo`。

最重要的对应关系：

```cpp
int index = blockIdx.x * blockDim.x + threadIdx.x;
if (index < count) {
    output[index] = x[index] + y[index];
}
```

假设每块 256 个线程：

| blockIdx.x | 负责的 index 区间 |
|---:|---:|
| 0 | 0～255 |
| 1 | 256～511 |
| 2 | 512～767 |
| 3 | 768～1023，但 `index >= 1000` 的线程直接跳过 |

最后一句很重要：**启动了 1024 个线程，不代表数组就有 1024 个有效元素。** 边界检查防止越界读写。

CPU 侧则按这个顺序：

```text
cudaMalloc                 分配 GPU 显存
cudaMemcpy HostToDevice    复制输入
kernel<<<blocks, 256>>>    启动 kernel
cudaGetLastError           检查启动错误
cudaMemcpy DeviceToHost    等待并复制结果
cudaFree                   释放显存
```

`<<<blocks, 256>>>` 不是普通函数调用语法。它表示启动多少个 block，以及每个 block 包含多少个线程。

### 第二步：理解 PagedAttention 的任务映射

本 demo 启动：

```cpp
dim3 grid(kNumQHeads, kBatchSize);  // (4, 5)
dim3 block(kHeadDim);               // 64
```

所以：

- `blockIdx.y`：当前序列，即 batch。
- `blockIdx.x`：当前 Q head。
- `threadIdx.x`：当前线程负责的 head dimension 分量。
- 一个 block 处理一个 `(batch, q_head)`。
- 一个线程最终只写一个输出分量 `output[batch, q_head, d]`。

可以把它理解为：

```text
grid: 4 × 5 = 20 个 block
每个 block: 64 个线程
每个 block 的输出: 一个长度为 64 的 attention head 向量
```

### 第三步：看懂 GQA

本例 `Hq=4`、`Hkv=2`：

```cpp
constexpr int group_size = kNumQHeads / kNumKVHeads;  // 2
const int kv_head = q_head / group_size;
```

对应关系：

| q_head | kv_head |
|---:|---:|
| 0 | 0 |
| 1 | 0 |
| 2 | 1 |
| 3 | 1 |

Q 头 0 和 1 读取同一个 KV 头，但使用各自的 Q 向量，因此输出一般不同。**共享 KV 是修改读取地址，不是把 K/V 复制两遍。**

### 第四步：看懂页表寻址

对逻辑 token 位置 `token`：

```cpp
logical_page  = token / kPageSize;
physical_page = page_table[batch * kMaxPagesPerSequence + logical_page];
slot          = token % kPageSize;
```

例如页大小为 16，`token=17`：

```text
logical_page = 17 / 16 = 1
slot         = 17 % 16 = 1
physical_page = 当前序列页表的第 1 项
```

K/V 都是 `[物理页, KV头, 页内槽位, head_dim]`，连续张量中的元素偏移为：

```text
(((physical_page * Hkv + kv_head) * page_size + slot) * D + d)
```

这里最容易犯两类错误：

1. 把逻辑页号直接当物理页号，忘记查页表。
2. 忘记乘某一维的跨度，导致页、KV 头或槽位的地址混到一起。

### 第五步：看懂 shared memory 点积归约

一个线程只计算：

```cpp
partial[d] = q_value * k_cache[cache_offset];
```

64 个线程得到 64 个乘积，还需要把它们加成一个 score。本 demo 用 shared memory 做树形归约：

```text
64 项 -> 32 项 -> 16 项 -> 8 项 -> 4 项 -> 2 项 -> 1 项
```

例如第一轮，线程 0 计算 `partial[0] += partial[32]`，线程 1 计算 `partial[1] += partial[33]`。

`__syncthreads()` 是 block 内屏障：所有线程都到达后，任何线程才能继续。没有它，一个线程可能读到另一个线程尚未写完的 `partial`。

这里所有线程的 `seq_len` 相同，因此它们执行相同的循环次数并到达相同的同步点。不要在同一线程块内让部分线程提前退出，而其他线程还在等待同步。

### 第六步：看懂 online softmax

普通稳定 softmax 可以先保存全部 score：

```text
m = max(score)
p[t] = exp(score[t] - m)
output = sum(p[t] * V[t]) / sum(p[t])
```

但 kernel 按 token 流式扫描时，不想把全部 score 存下来，所以维护：

```text
m_i：目前见过的最大 score
l_i：当前指数基准下的 softmax 分母
acc：当前指数基准下的 V 加权和
```

新 score 到来时：

```cpp
m_new = max(m_i, score);
alpha = exp(m_i - m_new);
weight = exp(score - m_new);

l_i = l_i * alpha + weight;
acc = acc * alpha + weight * v_value;
m_i = m_new;
```

如果新的最大值更大，旧状态不能直接与 `weight` 相加，必须先用 `alpha` 重缩放。最后才计算 `acc / l_i`。

本 demo 逐 token 更新；现有 Triton 教程逐页更新。两者粒度不同，但维护的是同一个数学状态。

## 3. CUDA 和现有 Triton demo 的对照

| Triton | 本 CUDA demo | 含义 |
|---|---|---|
| `tl.program_id()` | `blockIdx.x/y` | 当前工作块编号 |
| `tl.arange()` | `threadIdx.x` | 块内并行工作的逻辑通道 |
| `tl.load/tl.store` | 指针加下标 | 读写 GPU 内存 |
| `mask=...` | `if`、循环边界 | 防止无效位置参与计算或越界 |
| `tl.sum()` | shared-memory 树形归约 | 把多个线程的结果合成一个值 |
| 编译器管理块内细节 | 显式线程、shared memory、同步 | CUDA 需要更明确地管理执行方式 |
| `kernel[grid](...)` | `kernel<<<grid, block>>>(...)` | 启动 kernel |
| PyTorch 管理张量显存 | `cudaMalloc/cudaFree` | 本 demo 显式展示底层显存生命周期 |

Triton 中的一个 program 可以粗略对应一个 CUDA block，但不能把 `tl.arange` 简单理解成“语言保证了每个元素恰好对应一个硬件线程”。具体映射由编译器决定；本 CUDA demo 则明确指定了 64 个线程。

## 4. 为什么要有 CPU 参考实现

`main()` 不只是打印几个数字。它使用固定随机种子，并构造：

- 序列长度 `1、15、16、17、33`；
- 16 个 token 一页；
- 4 个 Q 头和 2 个 KV 头；
- 随机打乱的物理页；
- 未使用页表项 `-1`。

这些输入分别覆盖单 token、页尾、跨页、尾页、GQA 和 batch 内变长。

CPU 参考路径与 GPU 路径不同：

```text
物理页池 -> gather 成稠密 K/V -> 普通稳定 softmax -> double 累加
```

GPU 则直接读页池并逐 token online softmax。程序检查所有输出的绝对误差，阈值为 `2e-4`，而不是仅凭“kernel 没崩溃”就判断正确。

## 5. 这个 baseline 刻意没有做什么

它是正确性教学版，不是生产实现：

- 输入和缓存都是 FP32，不支持项目中的 INT8 KV 和 scale。
- 固定 `head_dim=64`，也没有处理真实模型的多层 cache。
- 页表使用 `int32`；接入项目前要核对项目实际的 `torch.long` 页表。
- 一个 block 串行扫描整条序列，长上下文时并行度不足。
- 每个 token 都做一次 shared-memory 归约和多次同步，指令与同步开销较大。
- 没有按页组织二维 K tile、warp shuffle、向量化加载、split-KV 或 Tensor Core。
- 不包含 prefill、cache 写入、RoPE、采样、CUDA Graph 和 PyTorch binding。

因此，**不要把当前运行时间直接当成 PagedAttention 的性能结论**。先保留这个正确版本，之后每次只改一项优化，并重新对拍。

## 6. 推荐练习顺序

1. **验证页表理解**：交换某条序列两个逻辑页的物理页号，同时让 CPU gather 使用修改后的页表，确认结果仍一致。
2. **补边界用例**：加入长度 `31、32`，观察页尾循环；修改形状常量时同步检查最大页数。
3. **验证 GQA**：改成 `Hkv=1` 的 MQA，或 `Hkv=Hq` 的 MHA，并同步修改参考实现的形状。
4. **优化归约**：把 shared-memory 归约改成 warp shuffle，先保持逐 token 结构不变，再比较正确性和性能。
5. **按页计算**：一次读取 `[page_size, head_dim]` 的 K/V tile，把多次逐 token 更新改成每页一次 online-softmax 更新。
6. **最后再做 split-KV**：只有 profiling 证明长上下文下 block 数不足或串行扫描成为瓶颈时，再增加分段和归并。

每完成一步，都重新运行 CPU 对拍。先保证“算得对”，再讨论“为什么快”。
