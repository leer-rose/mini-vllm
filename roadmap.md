# Mini-vLLM 项目收尾 + 简历化路线

> 配套文档：[minivllm_guide.md](minivllm_guide.md)（模块设计与实现指南）
> 本文回答两个问题：① 这个项目接下来怎么走才能写进简历；② 做推理优化方向还需要补哪些能力轴。

---

## 一、结论先说

**不要开新项目，把这个做完——但重心从"加功能"转到"测量 + 外化"。**

"我实现了一个 mini-vLLM" 在简历上已经烂大街（nano-vllm、各类教程、无数课程项目）。真正有区分度的只有三样：

1. **数字**：B=16 时吞吐是 HF `generate` 的 X 倍，TTFT 降了 Y%；
2. **一个硬核局部**：亲手写的、能讲清底层机制的东西；
3. **能讲清楚**：为什么快、瓶颈在哪、踩了什么坑。

而现在这个项目已经具备其中 80%：与 HF 逐 token 对拍全等（本身就是很强的可验证声明）、continuous batching / chunked prefill / 分页 KV / 前缀匹配、以及实测出"B=1 每步 30–40ms、GPU 在等 CPU"这类真实结论。再加一个功能，边际价值很低；把这些**变成对外可见的数字和文档**，边际价值极高。

⚠️ **半成品是负分**：简历项目"能跑"是底线。面试官 clone 下来跑不起来，比没有这个项目还糟。

---

## 二、优先级路线

| 优先级 | 做什么 | 交付物 | 怎么验证 |
|---|---|---|---|
| **P0 收尾** | 把在做的功能真正跑通并测过；清掉所有笔误与半接线代码 | 端到端能跑、`git` 干净、有测试 | 一条命令跑通 demo；`pytest` 全绿 |
| **P1 基准 harness**（最高性价比） | 测吞吐 / TTFT / TPOT，与 HF `generate` 批处理、与"无 KV cache 的朴素实现"对比；画加速比曲线 | 一张曲线图 + 一段 roofline 分析 | 数字可复现（脚本 + 固定种子） |
| **P2 API server** | OpenAI 兼容 `/v1/chat/completions` + SSE streaming，多客户端并发 | 可演示的服务系统 | 多个并发客户端同时打，continuous batching 肉眼可见 |
| **P3 一个硬核局部** | 二选一：①换成真正的 paged attention kernel（Triton / `flash_attn_with_kvcache`）varlen kernal；②把 prefix cache + 抢占的收益量化 | 有 before/after 数字的优化 | 优化前后同条件对比 |
| **P4 写出来** | README（带架构流程图）+ 一篇技术博客 | 项目的公开叙事 | 别人能照着复现 |

> **P3 的第三个候选**：接一个混合架构（Qwen3.5-4B 的 Gated DeltaNet），32K 上下文下 KV 能从 2.3 GiB 降到 0.55 GiB。数字最好看，但工作量也最高——24/32 层要新写线性注意力 kernel。账目和改造清单见 [四、附录](#四附录换模型时要算的账qwen35-4b-为例)。

### P0：收尾清单（当前已知）

- meta / engine 侧：`new_token` 已接线、`num_cached += consumed` 已改、中间片跳过采样已改 ✓
- paged_cache 侧待修：`self.block_hash` → `block_to_hash`、`self.tabels` → `self.tables`、`marched_num` → `matched_num`、`hash_register` 缺 `zip()`、`hash_register` 从未被调用
- scheduler 侧待修：`len(seq.num_cached)`（int 无 `len`）、`preempt` 把 `finished` 置 True（会截断输出）、`keep_cache` 会话永久占块
- 缺失功能：把 `hash_register` 接进 `step()`（否则前缀缓存不生效）、`sure_prefix_match` 提到 `ensure_pages` 之前

### P1：benchmark 指标定义

- **TTFT**（Time To First Token）：请求发出 → 第一个 token，主要体现 prefill + 排队延迟；
- **TPOT**（Time Per Output Token）：稳态下每个输出 token 的耗时，约等于 1/单序列速度；
- **吞吐**：tokens/s（全系统），continuous batching 的主要收益指标；
- **曲线**：横轴并发数 / batch size，纵轴吞吐与 TTFT；至少三条线——本引擎、HF `generate` 批量、朴素实现（无 cache）。
- 计时规范：`torch.cuda.synchronize()` 前后夹住、丢掉预热步（详见 guide §6.4）。

### P4：面试 talking points（都是你亲手 debug 出来的）

- 为什么用分页而不是连续分配？块浪费怎么算？
- continuous batching 里新序列怎么进来？老序列会被打扰吗？
- RoPE 位置在多轮对话里怎么接续？
- 因果 mask 在"cache 前缀 + 新 token"上为什么能简化成 `j <= Lc + i`？
- 为什么 bf16 和 HF 会在某步分岔、fp32 就不会？（内核舍入 + 近平局翻转 argmax）
- 为什么对拍要先关掉 `repetition_penalty`？（HF 会偷偷加载 generation_config）
- 抢占为什么会 livelock？`need` 为什么每踢一次要重算？

---

## 三、能力轴：做推理优化，双非本科该补什么

### 先纠正一个前提

"CUDA kernel 更难、优先高学历"——这话部分成立，但**推理优化 ≠ 手写 kernel**。kernel 只是优化对象之一；调度、内存、量化、并发、部署同样是推理优化，而且招聘量更大、更偏系统设计，**本科能赢**。GPU 执行模型与 roofline 必须懂（面试常问），但不必把"手写 CUDA"当差异化主轴。

### 建议的补强顺序

**轴 1：服务化与可观测性（最高优先）**
- OpenAI 兼容 API、SSE streaming、并发、多租户、限流与排队；
- 指标：TTFT / TPOT / 吞吐 / QPS / 队列深度 / 块利用率 → Prometheus + Grafana；
- 部署：Docker、健康检查、优雅退出，K8s 基础。
- 为什么：这是"库 → 公司真的在跑的系统"之间的鸿沟；招聘量最大，纯工程、不看学历，而且直接长在你现有项目上。

**轴 2：量化与显存优化（推理优化，但不写 kernel）**
- INT8 / FP8、GPTQ / AWQ / SmoothQuant 的原理与集成、KV cache 量化、per-channel / per-token 粒度；
- 精度评估方法论（perplexity、任务指标对比）。
- 为什么：优化的另一半靠**数值 + 集成**，不靠手写 kernel；你的对拍/评测经验可以直接复用。

**轴 3：多卡与分布式推理**
- TP / PP / EP 的切分方式、NCCL 通信原语、`torch.distributed`；
- PD 分离（prefill/decode disaggregation）、多副本路由、跨实例 KV 传输。
- 为什么：大厂面试最爱问"怎么部署到 N 卡"；纯 infra，且你现在的抽象（paged cache、调度器）正好是切分点。

**轴 4：系统基本功（抗学历歧视的硬通货）**
- C++（能读能改，推理引擎核心多为 C++）、Linux 性能工具（perf / flamegraph / strace）、并发与内存管理。
- 为什么：可验证、不看学校；笔试面试的通用题都在这里。

**轴 5：开源贡献（最有效的破局手段）**
- vLLM / SGLang / llama.cpp / TGI：从 good-first-issue → 小 bug fix → 文档 → 模块；
- 目标：简历上出现"vLLM contributor"这一行。
- 为什么：**公开、可验证**，直接把学历筛选绕过——这是双非最有效的杠杆之一，比任何自我描述都有力。

**轴 6（可选，看兴趣）：模型侧与长上下文**
- MLA / GQA / MQA、sliding window、MoE 推理、KV 压缩、结构化输出 / grammar constrained decoding。
- 为什么：让你具备"读论文 → 落地"的能力，是推理工程师的基本盘。

### 破简历关的三个现实杠杆

1. **实习**（如果还是在校生）：单点杠杆最高。大厂/中厂 infra 实习 + return offer，能绕过校招学历筛。
2. **开源贡献**：见轴 5，公开可验证。
3. **可量化的项目 + 技术写作**：数字 + 博客是让别人找到你的方式；内推也才有的可推。

### 明确不要做的

- 不要再开一个同轴项目（又一个推理引擎）——重复，不加分；
- 不要因为"kernel 优先高学历"就整个避开推理优化——把优化对象换成调度/内存/量化/并发/部署即可；
- 不要在功能没跑通时就写进简历——半成品是负分。

---

## 四、附录：换模型时要算的账（Qwen3.5-4B 为例）

> 结论先说：**现在不要换**。它的 KV 账非常漂亮，但 24/32 层是线性注意力，接它等于写个新 kernel，会把 P0–P2 整个拖住。留作 P3/P4 的候选。

### 为什么值得单独记一笔

Qwen3.5-4B 是**混合架构**：`layer_types` 里 32 层中有 24 层是 `linear_attention`（Gated DeltaNet），只有 8 层是 softmax 注意力（`full_attention_interval: 4`）。线性注意力层不存 KV，只维护一个**固定大小的递归状态**，所以长上下文下显存优势会持续放大。

### KV / 状态的计算公式

全注意力部分（按每 token）：
```
KV = 2(K,V) × num_kv_heads × head_dim × 元素字节 × 全注意力层数
```

| | Qwen3-4B | Qwen3.5-4B |
|---|---|---|
| 层数 | 36（全注意力） | 32（**8 全注意力 + 24 线性**） |
| num_kv_heads / head_dim | 8 / 128 | 4 / **256** |
| bf16 每 token | 144 KiB | **32 KiB** |
| int8 每 token | 72 KiB | **16 KiB** |

线性注意力部分（每序列一次性，**不随长度增长**）：
```
GDN 状态 = num_value_heads × value_head_dim × key_head_dim × 4B(fp32) × 线性层数
         = 32 × 128 × 128 × 4 × 24 = 48 MiB
卷积状态 = (key_dim + value_dim) × (kernel-1) × 4B × 线性层数
         = (2048 + 4096) × 3 × 4 × 24 ≈ 1.7 MiB
合计 ≈ 50 MiB / 序列
```

实际占用（两边都按 int8 KV）：

| 上下文 | Qwen3-4B | Qwen3.5-4B | 省下 |
|---|---|---|---|
| 8K | 576 MiB | 178 MiB | 398 MiB |
| **32K（当前设置）** | **2304 MiB** | **562 MiB** | **1.7 GiB** |
| 128K | 9216 MiB | 2098 MiB | 7.0 GiB |

注意一个反直觉点：它只有 8 层要存 KV，但 `head_dim=256` 是 Qwen3-4B 的两倍，所以并没有 36/8 那么夸张的倍数——4.5× 是巧合。

### 但权重并没有变少

vocab 从 151936 涨到 **248320**，embedding（tied，只存一份）从 742 MiB 变成 **1.18 GiB**（bf16），正好把线性层省下的权重吃回去：

- 线性层 int4（group 32，0.625 B/参数）≈ 2.0 GiB
- embedding bf16 ≈ 1.18 GiB
- **合计 ≈ 3.2 GiB**，和 Qwen3-4B 的 3217 MiB 基本持平

也就是说：**它省的全是 KV，不是权重。**

### 要接它得改什么（不是配置问题）

1. **Gated DeltaNet**：需要 delta rule 的分块（chunked）形式 + 卷积状态推进。`PagedKVCache` 覆盖不到，这是新 kernel。
2. **`partial_rotary_factor: 0.25`**：head_dim=256，但 RoPE 只旋转前 64 维；现在的 `rope_flat` 转的是整个 head_dim。
3. **`mrope_interleaved` + `mrope_section: [11,11,10]`**：多模态 3D 位置编码，纯文本时退化但仍要按交错布局实现。
4. **`attn_output_gate: true`**：注意力多一个门控投影。
5. **多模态 checkpoint**：`Qwen3_5ForConditionalGeneration` 带一个 24 层 / hidden 1024 的视觉塔，要么只加载 text 部分，要么占显存。
6. **`mtp_num_hidden_layers: 1`**：多一个 MTP 头要跳过。

### 如果以后要做，为什么它是个好选题

- 有 before/after 数字可讲："同 32K 上下文，KV 从 2.3 GiB 降到 0.55 GiB"；
- 有硬核机制可讲：delta rule 的 chunked 训练/推理形式、为什么线性注意力能常数状态；
- 有个反常识的收尾：只有 1/4 的层需要分页，"paged KV" 在这个架构里从主角变成配角。

### 另一个印证

Qwen3.5 的 chat template 明确写了 "strips thinking from prior turns"——就是我们多轮对话里讨论过的那个行为：**删掉历史思考块会让前缀缓存从 `assistant\n` 处作废**，官方选择接受这个代价。所以这不是实现缺陷，是模板语义决定的必然结果。

---

## 五、一句话总结

把这个项目收尾 + 加一个 benchmark + 一个 OpenAI 兼容 server + 一篇 writeup，它就已经是合格的简历项目；能力轴上按"服务化 → 量化 → 多卡 → 系统工程 → 开源贡献"补，用**公开可验证的产出**（数字、代码、PR）而不是学历去竞争。
