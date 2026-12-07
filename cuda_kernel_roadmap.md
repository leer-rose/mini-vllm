# CUDA Kernel 学习与求职路线

> 文档状态：持续调整，不是固定计划。
>
> 默认目标是 DeepSeek 等重视 GPU 底层性能优化的团队，但不把某家公司或某套技术栈当作唯一选择。后续应根据**目标岗位 JD、项目实测结果、可用硬件、学习反馈和实际面试反馈**修改路线；没有收益的主题可以降级、延后或删除。

## 1. 总体方向

主线优先级：

1. **CUDA C++：主方向。** 建立完整的 GPU kernel 设计、实现和性能分析能力。
2. **Triton：算法原型和对照工具。** 用于快速验证页表寻址、online softmax 等逻辑，不把“精通 Triton API”当作最终目标。
3. **PTX：局部攻坚工具。** 先通过 profiling 和 SASS 找到明确问题，再考虑 inline PTX；不以全量手写 PTX 为目标。
4. **国产平台：按需开启的独立分支。** 如果目标岗位明确涉及国产算力，再选择一个平台做真实迁移和调优。PTX 不能直接迁移到国产芯片，不能把它当作国产化路线。
5. **通信与分布式：后续扩展。** 在单机 kernel 基本功扎实后，再学习 NCCL、NVSHMEM、DeepEP 等方向。

核心原则：**正确性优先，性能数据说话；先理解瓶颈，再使用更底层的工具。**

## 2. 当前起点

已有基础：

- 项目已经实现 paged KV cache、页表、GQA，以及 decode/prefill 路径。
- 当前 attention 主要通过 gather KV 后调用 PyTorch SDPA，可作为新 kernel 的正确性参考。
- 项目的 `.venv` 已验证可以编译并运行 Triton kernel。
- 当前机器是 RTX 5070 Laptop；实验结论应区分“算法已经掌握”和“当前硬件能够测出的特性”。

当前项目的主要落点：**单 token decode 的 paged attention**。先把这一条路径做正确、测清楚，再扩展到 prefill、MLA 或其他模型。

## 3. 阶段一：用 Triton 完成算法闭环

目标：快速掌握 paged attention 的算法与边界条件，为 CUDA 版本留下可靠参照，不在此阶段过度追求极限性能。

### 学习内容

- Triton program、stride、pointer arithmetic 和 masked load/store。
- 逻辑 token 到物理页的映射：页号、页内偏移、尾页 mask。
- GQA 中 Q head 到 KV head 的映射。
- FP32 online softmax：running max、denominator、rescale 和加权 V 累积。
- 项目 INT8 KV cache 的读取与反量化。

### 实践任务

- 先完成独立 BF16 decode kernel，再接入项目的量化 KV cache。
- 与现有 `cache.read() + SDPA` 对拍。
- 覆盖乱序物理页、不同序列长度、长度 `15/16/17`、GQA 和 batch 内变长序列。
- 接入后分别验证 eager 与 CUDA Graph 路径。

### 阶段产出与通过条件

- 有独立、可重复运行的正确性测试。
- 能解释跨页访问、online softmax 和 decode mask。
- 有与 SDPA 路径的 CUDA events 性能对照。
- 算法已经清楚后即可进入 CUDA；不为了堆砌 Triton 技巧而停留。

## 4. 阶段二：用 CUDA 重写同一 kernel

目标：形成真正可迁移的 GPU 性能优化基本功。

### 学习内容

- thread、block、warp 的组织方式，以及任务如何映射到序列和 Q head。
- global memory coalescing、向量化加载、对齐和缓存行为。
- shared memory 使用、bank conflict、同步与 warp-level reduction。
- 寄存器压力、occupancy、指令开销和循环展开。
- `cp.async`、流水线，以及适用时的 Tensor Core/mma。
- BF16/FP16/FP32 累加和量化 KV 的数值误差控制。

### 实践任务

- 先写正确、易分析的 CUDA baseline，不一开始就堆复杂优化。
- 与 Triton 版本和 SDPA 路径做数值对拍。
- 每次只引入一项主要优化，并保留前后性能数据。
- 分 batch size、上下文长度和 KV 页布局测试，区分 launch、显存带宽和计算瓶颈。
- 如果单 program 串行扫描长上下文成为瓶颈，再实现 split-KV 和跨段归并。

### 阶段产出与通过条件

- 同一 paged decode attention 至少保留 Triton、CUDA 和参考实现三条路径。
- 有固定测试集、 benchmark 和结果记录，能够复现结论。
- 能解释每项优化为什么有效，以及为什么在另一些输入上可能无效。

## 5. 阶段三：性能分析与 inline PTX

目标：从“会写 kernel”升级到“能用证据定位和解决瓶颈”。

### 学习内容

- Nsight Compute：memory throughput、SM utilization、stall reason、寄存器和 occupancy。
- SASS 与 CUDA 源码的对应关系。
- PTX 的基本指令、谓词、同步和内存语义。
- 仅在需要时使用 inline PTX，并关注不同 GPU 架构的兼容性和维护成本。

### 实践任务

- 先给出 profiling 证据，再选择优化手段。
- 对 CUDA 编译结果不理想的局部热点尝试 inline PTX。
- 保留 CUDA baseline，比较正确性、性能和代码维护成本。
- 如果 PTX 没有稳定收益，就保留分析结论并撤回该优化，不为了“显得底层”而使用它。

### 阶段产出与通过条件

- 至少完成一次“发现问题 → 提出假设 → 修改 → 测量 → 得出结论”的完整分析。
- 能清楚说明 PTX 解决了什么 CUDA C++ 层面无法直接控制的问题。

## 6. 阶段四：向成熟实现和 DeepSeek 相关方向靠近

目标：把个人项目与生产级 kernel 的设计差距弄清楚，而不是只追求“自己写出来”。

建议顺序：

1. **FlashAttention**：重点看 tiling、online softmax、内存层次和流水线。
2. **FlashMLA**：重点看 paged KV、decode、MLA 及其实际工程取舍；这是当前项目向 DeepSeek 公开工作延伸的直接方向。
3. **DeepGEMM**：学习 GEMM、FP8、JIT 和底层指令优化；以源码和硬件支持情况为准。
4. **DeepEP**：在准备扩展通信方向时阅读，不早于单机 kernel 基本功。

实践方式：

- 先选一个局部模块精读、复现或做受控实验，不以通读全部源码作为成果。
- 将自己的实现与成熟实现做同条件对照，分析差距来源。
- 硬件不支持某项数据中心特性时，明确记录限制，不用其他 GPU 的结果冒充本机结果。

参考仓库：

- <https://github.com/Dao-AILab/flash-attention>
- <https://github.com/deepseek-ai/FlashMLA>
- <https://github.com/deepseek-ai/DeepGEMM>
- <https://github.com/deepseek-ai/DeepEP>

## 7. 可选分支 A：国产算力适配

开启条件：目标岗位明确要求国产平台，或已经获得相应硬件和实践机会。

实施方式：

- 一次只选择一个目标平台，学习其编程模型、编译器、性能工具和通信生态。
- 选择一个已经理解透彻的 kernel 做迁移，不同时学习多个新算法和多个新平台。
- 重新分析内存层级、向量化、同步、指令和流水线，不假设 CUDA 参数可以直接照搬。
- 对比可移植部分与必须重写的部分，记录精度、性能和兼容性问题。

该分支与 PTX 学习分开评估：**国产化需要的是目标平台能力，PTX 只保留其中可迁移的硬件分析思想。**

## 8. 可选分支 B：通信与分布式推理

开启条件：单机 kernel 已能独立分析和优化，并且目标岗位需要通信或大规模推理能力。

学习顺序：

- NCCL 与集合通信基础。
- NVLink、PCIe、RDMA 等链路对性能的影响。
- MoE expert parallel、通信与计算重叠。
- DeepEP 的公开设计和代码。

优先做小规模、可测延迟与带宽的实验，不先搭复杂集群。

## 9. 当前执行顺序

近期只做以下几件事，完成后再更新本文档：

1. 完成 Triton paged decode attention 的正确性闭环。
2. 建立固定的 CUDA/Triton/SDPA 对拍和 benchmark 入口。
3. 写出正确的 CUDA baseline。
4. 用 Nsight Compute 找首要瓶颈，逐项优化并记录数据。
5. 只有出现明确指令级瓶颈时才引入 inline PTX。
6. 开始精读 FlashMLA 中与当前项目最相关的模块。

不建议同时进行：全量 PTX 重写、多个国产平台、复杂分布式通信和大规模 prefill 重构。

## 10. 路线调整规则

每完成一个阶段，或目标发生明显变化时，重新检查：

- **岗位变化**：如果目标岗位以 Triton 推理开发为主，提高 Triton 权重；如果明确做国产平台，提前开启对应分支。
- **数据变化**：如果瓶颈不在 kernel，而在调度、通信、量化或内存管理，就把时间转向真实瓶颈。
- **硬件变化**：根据实际可用 GPU 调整 Tensor Core、FP8、TMA 等实验，不为无法验证的特性投入过多时间。
- **反馈变化**：用代码评审、面试和公开技术讨论暴露的问题修订学习顺序。
- **收益变化**：没有可复现收益的底层优化不继续加码；已经掌握的内容不重复刷课。

最终目标不是把路线全部学完，而是形成可验证的能力：**能实现、能对拍、能测量、能解释瓶颈、能根据证据选择 CUDA、Triton、PTX 或目标国产平台。**
