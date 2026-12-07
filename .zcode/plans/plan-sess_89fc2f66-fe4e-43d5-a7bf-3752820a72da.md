## Context

在项目根目录 `/home/augenster/pytorch_and_model/` 下新增独立教学目录 `cuda_paged_attention_demo/`，与 `pageattention_vllm/` 平级。用真正的 CUDA C++ 实现可编译、可运行、可对拍的入门 demo；不修改现有推理代码或 Triton 文件。

## 实施内容

1. 新建：
   - `/home/augenster/pytorch_and_model/cuda_paged_attention_demo/paged_attention_demo.cu`
     - 向量加法：`__global__`、thread/block/grid、边界检查、显存分配与拷贝、异步执行和错误检查。
     - 单 token paged decode attention：沿用现有 Triton demo 的张量布局；一个 block 负责一个 `(序列,Q头)`，演示 GQA、页表寻址、shared-memory 点积归约、`__syncthreads()` 和 FP32 online softmax。
     - CPU 参考实现与数值误差检查。
   - `/home/augenster/pytorch_and_model/cuda_paged_attention_demo/README.md`
     - 中文阅读顺序、编译运行命令、CUDA/Triton 概念对照，以及 baseline 的限制和下一步练习。
2. 第一版使用 FP32，不包含 INT8、prefill、split-KV、Tensor Core 或 CUDA Graph。
3. 本机目前未找到 `nvcc`；优先在现有 `.venv` 内安装匹配 CUDA 12.8 的 NVIDIA 编译器 wheel，不使用 sudo、不修改系统 CUDA 配置。编译产物放临时目录。

## 验证

- 实际编译并运行 `.cu`。
- 向量加法用 1000 个元素验证尾块边界。
- PagedAttention 用长度 `1/15/16/17/33`、页大小 16、`Hq=4/Hkv=2` 和乱序物理页，覆盖单 token、页尾、跨页、GQA 和变长 batch。
- 与 CPU 稳定 softmax 参考结果对拍并报告最大绝对误差；如有失败，先修正再交付。