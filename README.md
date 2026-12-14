# Mini-vLLM

一个从零手写的 LLM 推理引擎，用来把 vLLM 的核心机制真正跑通：**PagedAttention、Continuous Batching、Chunked Prefill、前缀缓存、INT8 KV Cache、CUDA Graph 和 OpenAI 兼容 API**。

> A from-scratch inference engine for learning how LLM serving works under the hood.

项目在单张 8 GB 笔记本 GPU（RTX 5070 Laptop）上运行 **Qwen3-4B**：权重用 torchao INT4 量化，KV Cache 用 INT8 分页存储，decode 走手写 CUDA kernel，prefill 走 Triton kernel。

这不是 vLLM 的封装或调用示例。模型权重和 Transformer 层复用 transformers 的 Qwen3 实现；调度器、页表、KV cache、attention kernel、采样和 HTTP 服务都在本仓库内手写，适合用来学习推理引擎的内部结构。

## 特性

- **PagedAttention**：`block_size=16` 的物理块池 + 每条序列的逻辑页表。写 KV 是 scatter，读是 gather，不再需要矩形 cache 的 padding/mask 补丁。
- **Continuous Batching**：请求可以随时加入和退出，默认 `max_seq=4`；按剩余块数准入，显存不足时抢占（preempt）并重新排队。
- **Chunked Prefill**：长 prompt 按 `limit_prefill_chunk * block_size = 1024` token 分片，与 decode 请求同一批推进，避免长 prompt 阻塞短请求。
- **前缀缓存**：以满块为单位做链式哈希（BLAKE2b-128），按租户 scope 隔离，块空闲后按时间淘汰，默认保留 10 分钟。相同的 system prompt、多轮历史可以直接复用 KV。
- **INT8 KV Cache**：K/V 按 `(token, kv_head)` 计算 scale，INT8 存储，attention 内反量化。默认 `num_blocks=1024`，约 16k token 的 KV 容量。
- **INT4 权重**：torchao `Int4WeightOnlyConfig(group_size=32, TILE_PACKED_TO_4D)`，让 4B 模型能放进 8 GB 显存。
- **手写 attention kernel**：
  - decode：CUDA C++（warp shuffle + CUB `BlockReduce` + online softmax），直接读 INT8 分页 cache；
  - prefill：Triton（GQA、causal mask、online softmax；长上下文且 batch 很小时启用 split-KV + merge）。
- **CUDA Graph**：纯 decode 且形状命中时回放预捕获的计算图；按 batch size（1–4）和长度桶（128/256/512/1024/2048）缓存。
- **OpenAI 兼容 API**：`POST /v1/chat/completions`，支持 SSE 流式、stop、temperature/top-p、Qwen `<tool_call>` 工具调用、断连取消和慢客户端背压。
- **多轮会话**：`Session`（离线用法）保留上一轮 KV，下一轮只 prefill 增量；HTTP 路径则通过前缀缓存复用历史。

## 性能快照

在本机 RTX 5070 Laptop（8 GB）上跑 Qwen3-4B，权重 INT4、KV INT8，greedy 采样、`ignore_eos`。混合 trace：

- 8 个请求：prompt 32 token / 输出 4 token
- 16 个请求：prompt 64 token / 输出 8 token
- 8 个请求：prompt 128 token / 输出 16 token

共 32 个请求、288 个输出 token，连续跑 5 轮。TTFT 从提交时刻起算（含排队 + prefill），TPOT 只统计 decode。

| 引擎 | TTFT p50 | TPOT p50 | 吞吐 |
|---|---:|---:|---:|
| Mini-vLLM（continuous batching） | 1458 ms | **16.9 ms** | **~81 tok/s** |
| HF `generate`（静态 batch） | 3302 ms | 115.8 ms | ~29 tok/s |

HF 走 `max_seq=4` 的静态批处理，左 padding、不能中途补位；Mini-vLLM 使用 continuous batching。两者模型、prompt 和输出预算相同。

复现：

```bash
cd pageattention_vllm
python bench_mark.py --mixspecs \
  --specs 8:32:4,16:64:8,8:128:16 \
  --repeats 5 --warmup 3 --out bench.csv
```

注意：这是单张笔记本 GPU 上的一次本地测试，不是严格 benchmark，也不代表数据中心 GPU 上的表现。

## 架构

```text
Client
  │  POST /v1/chat/completions (JSON / SSE)
  ▼
FastAPI (serve.py)
  │  API key → tenant cache scope
  │  chat template → input_ids
  ▼
Scheduler (scheduler.py)
  │  waiting / running，准入、分页、抢占
  ▼
Engine.step (engine.py)
  ├─ build_step_meta：把本步所有新 token 摊平成 [ΣT]，算 pos、页表、写索引
  ├─ forward_flat：embedding + N × Transformer layer + lm_head
  │    ├─ PagedKVCache.write：scatter 写入 INT8 K/V
  │    └─ attention：decode → CUDA kernel，prefill → Triton kernel
  ├─ sample：penalty + top-k / top-p + multinomial
  └─ hash_register：满块登记前缀哈希
  ▼
IncrementalDetokenizer / StopChecker / tool-call parser
  ▼
JSON 或 SSE
```

核心思路是**统一 prefill 和 decode**：每条序列只有一个账本 `num_cached`，本步要处理的新 token 数 `num_pending = len(tokens) - num_cached`。prefill 时大于 1，decode 时等于 1，两者走同一条 `摊平 → 前向 → 采样 → 登记` 路径。

## 目录结构

```text
.
├── README.md
└── pageattention_vllm/
    ├── serve.py                        # FastAPI + OpenAI 兼容接口
    ├── engine.py                       # 模型加载、step、采样、生命周期
    ├── scheduler.py                    # continuous batching / 抢占
    ├── sequence.py                     # Sequence / SamplingParams
    ├── meta.py                         # 摊平层：每步的索引、页表、位置
    ├── paged_cache.py                  # 分页 KV cache、前缀哈希、INT8 量化
    ├── forward_flat.py                 # 手写前向 + CUDA Graph
    ├── paged_attention_decode_kernal.py  # decode attention（CUDA / Triton）
    ├── paged_attention_prefill_kernal.py # prefill attention（Triton）
    ├── cuda_kernel/                    # decode CUDA C++ 扩展
    ├── session.py                      # 多轮会话（保留 KV）
    ├── detokenizer.py                  # 增量 UTF-8 detokenizer
    ├── StopChecker.py                  # stop 字符串 / tool_call 检测
    ├── cache_hashkey.py                # 前缀块哈希与租户 scope
    ├── message.py                      # OpenAI 请求模型
    ├── sse.py                          # SSE chunk 生成
    ├── bench.py                        # 定长 benchmark
    ├── mix_specs_bench.py              # 混合长度 trace benchmark
    ├── bench_mark.py                   # benchmark CLI
    └── .env.example
```

## 快速开始

### 环境

本机测试过的组合：

| 组件 | 版本 |
|---|---|
| Python | 3.14.4 |
| PyTorch | 2.11.0+cu128 |
| transformers | 5.16.1 |
| torchao | 0.18.0 |
| Triton | 3.6.0 |
| GPU | RTX 5070 Laptop, 8 GB |
| CUDA | 12.8 |

需要 NVIDIA GPU；CPU 只能跑通部分逻辑，不能运行本项目的 attention kernel。

### 安装

```bash
git clone https://github.com/leer-rose/mini-vllm.git
cd mini-vllm

python -m venv .venv
source .venv/bin/activate

# 按你的 CUDA 版本选择 PyTorch 轮子
pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch torchvision torchaudio

pip install transformers torchao triton ninja \
  fastapi uvicorn pydantic python-dotenv accelerate
```

decode CUDA 扩展通过 `torch.utils.cpp_extension.load` 在第一次 import 时编译，需要可用的 `nvcc`、`ninja` 和 `CUDA_HOME`：

```bash
export CUDA_HOME=/path/to/cuda-12.8   # 改成你的 CUDA Toolkit 路径
# 本机使用项目 venv 自带的 CUDA 12.8 工具链：
# source .venv/cuda-12.8/activate.sh
```

如果系统没有 CUDA Toolkit，可以安装 pip 版编译器，并把 `CUDA_HOME` 指向它的安装目录：

```bash
pip install nvidia-cuda-nvcc
```

首次启动会编译扩展并加载 4B 模型，耗时明显高于后续启动。

### 配置

```bash
cd pageattention_vllm
cp .env.example .env

# 生成一个随机 secret，填进 .env 的 MINIVLLM_TENANT_SECRET
python -c "import secrets; print(secrets.token_hex(32))"
```

`.env` 里的 `MINIVLLM_TENANT_SECRET` 用来给每个租户派生前缀缓存 scope，必须设置。

指定模型（本地快照或 Hugging Face id）：

```bash
export MINIVLLM_MODEL_ID=Qwen/Qwen3-4B
# 或者写进 .env：
# MINIVLLM_MODEL_ID=/path/to/Qwen3-4B
```

> 代码里的默认值指向作者本机的 Qwen3-4B 快照。换环境时请用 `MINIVLLM_MODEL_ID` 覆盖，或修改 `engine.py` 中的 `MiniConfig.model_id`。

创建 API key 表 `Key_managenment_system.json`（文件名沿用代码里的历史拼写，已被 `.gitignore` 忽略）：

```json
{
  "sk-minivllm-demo-0123456789abcdef0123456789abcdef": "tenant-demo"
}
```

左边是客户端使用的 Bearer token，右边是租户 ID。不同租户的 prefix cache 互相隔离。建议 key 至少 32 个字符。

### 启动

```bash
python serve.py
```

服务监听 `0.0.0.0:8000`。必须保持单 worker（引擎状态在进程内，`uvicorn.run(..., workers=1)`）。

### 调用

非流式：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-minivllm-demo-0123456789abcdef0123456789abcdef" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b",
    "messages": [{"role": "user", "content": "用一句话解释 PagedAttention"}],
    "max_tokens": 128,
    "stream": false
  }'
```

流式：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-minivllm-demo-0123456789abcdef0123456789abcdef" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b",
    "messages": [{"role": "user", "content": "写一个快速排序"}],
    "max_tokens": 256,
    "stream": true
  }'
```

OpenAI Python SDK（需要 `pip install openai`）：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="sk-minivllm-demo-0123456789abcdef0123456789abcdef",
)

stream = client.chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## 实现要点

### 1. 分页 KV Cache

KV 池布局为 `[层数, 物理块数, KV 头数, block_size, head_dim]`。逻辑位置 `p` 映射到：

```text
physical_block = page_table[p // block_size]
slot           = p % block_size
```

每个 token 的每个 KV head 单独算量化 scale，所以 INT8 存储只增加很小的 scale 开销。写入用一次 scatter 覆盖本层所有序列的新 token，读取用 gather 拼回稠密 K/V 后做 attention。

### 2. 前缀缓存

只有**满块**才会登记哈希。键是链式的：

```text
key = BLAKE2b(domain, tenant_scope, parent_key, block_tokens)
```

因此相同内容出现在不同位置、不同租户下不会误命中。命中前缀时 `rc > 0` 的块被复用；块空闲后进入淘汰队列，超过 `max_keep_time` 才真正回到 free list。不同请求共享的是完整块，新 token 永远写到新块，不需要 copy-on-write。

### 3. 调度与抢占

`Scheduler.try_admit()` 用 `free_blocks + evictable_blocks` 判断能否接纳新请求；`schedule()` 先保证 running 序列的页，再尝试接纳 waiting。块不够时从 running 队尾抢占：释放页表、清空 `num_cached`、放回 waiting 队首，之后重新 prefill。已经结束但仍保留缓存的会话序列会优先被回收。

### 4. Attention kernel

decode 的 CUDA kernel 每个 block 处理一个 `(batch, q_head)`；Qwen3-4B 的 4 个 Q head 共享 1 个 KV head（GQA）。点积用 warp shuffle 归约，block 级最大值用 CUB `BlockReduce`，按页维护 online softmax 的 `m_i / l_i / acc`。

prefill 的 Triton kernel 以 `BLOCK_M=128` 为 Q tile，逐物理页扫描 KV；使用 `tl.dot` 和在线 softmax。页表很长且 batch 很小时，会先分片计算 partial max/sum/acc，再用 merge kernel 合并。

> decode CUDA kernel 目前按 Qwen3-4B 的形状编译：`Hq=32`、`Hkv=8`、`head_dim=128`、`page_size=16`。换模型需要同步修改 `cuda_kernel/` 里的模板参数。

### 5. CUDA Graph

纯 decode 且 `(B, 长度桶)` 命中预捕获的图时，`engine.try_graph_step()` 会把 token、pos、seq_lens、页表拷贝到固定地址，然后 `graph.replay()`。图按 batch size 1–4 和长度桶 128/256/512/1024/2048 预先捕获；prefill 和混合批次仍走 eager 路径。

### 6. HTTP 层

- 每个请求渲染 Qwen chat template，`tools` 原样传给模板；
- 流式输出用 `asyncio.Queue(maxsize=256)` 做背压，慢客户端会触发 `queuefull` 并结束该请求；
- 客户端断开时 `stream_sse` 的 `finally` 调用 `engine.cancel()`；
- Qwen 的 `<tool_call>{...}</tool_call>` 会被解析成 OpenAI 风格的 `tool_calls`；
- 输出经过增量 UTF-8 detokenizer，避免中文/emoji 被截断成乱码；
- `stop` 字符串在 `StopChecker` 中检查，并处理跨 token 的匹配窗口。

## 已知限制

- **单 GPU、单进程**：不支持张量并行、多 worker 或跨进程共享 KV cache。
- **decode kernel 与模型形状绑定**：Qwen3-4B 专用；换模型要改 CUDA 模板参数并重新编译。
- **容量固定**：`num_blocks=1024`、`context=16384`；调大后可能 OOM，CUDA Graph 的容量也要同步调整。
- **HTTP API 是子集**：只实现 `/v1/chat/completions`，没有 `/v1/models`、embeddings；HTTP 层只暴露 temperature、top_p、max_tokens、stop、tools 等字段，engine 里的 top_k、penalties、logprobs 尚未透传；`tool_choice` 只接受 `null`/`auto`。
- **鉴权仅适合本地演示**：静态 JSON key 表 + 明文 Bearer token，没有用户管理、限流和审计。
- **前缀缓存不持久化**：进程退出即丢失，也不跨进程共享。
- **benchmark 是本地数据**：只代表这张 8 GB 笔记本 GPU，不能直接外推到其他硬件。

## 安全提示

`.env`、`Key_managenment_system.json` 和默认的 `bench.csv` / `bench_hf.csv` 都在 `.gitignore` 中。不要把它们提交到公开仓库；如果曾经泄露过 secret 或 API key，请立即轮换。

## 参考

- [vLLM](https://github.com/vllm-project/vllm)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Qwen3](https://github.com/QwenLM/Qwen3)
- [torchao](https://github.com/pytorch/ao)