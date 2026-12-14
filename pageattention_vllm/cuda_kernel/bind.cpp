#include "bind.h"

#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>

namespace py = pybind11;

void check(const torch::Tensor& tensor, torch::ScalarType type, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be on a CUDA device");
    TORCH_CHECK(tensor.scalar_type() == type, name, " has the wrong dtype");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void paged_attention_decode(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor k_scale,
    torch::Tensor v_scale,
    torch::Tensor page_table,
    torch::Tensor seq_lens,
    torch::Tensor output,
    const int block_n
) {
    // 类型必须与项目的真实输入一致：BF16 Q、INT8 KV、FP32 scale、INT64 索引。
    check(q, torch::kBFloat16, "q");
    check(k_cache, torch::kInt8, "k_cache");
    check(v_cache, torch::kInt8, "v_cache");
    check(k_scale, torch::kFloat32, "k_scale");
    check(v_scale, torch::kFloat32, "v_scale");
    check(page_table, torch::kInt64, "page_table");
    check(seq_lens, torch::kInt64, "seq_lens");
    check(output, torch::kFloat32, "output");

    TORCH_CHECK(q.dim() == 3, "q must have shape [B, Hq, D]");
    TORCH_CHECK(
        k_cache.dim() == 4 && v_cache.dim() == 4,
        "K/V cache must have shape [pages, Hkv, page_size, D]"
    );
    TORCH_CHECK(
        k_scale.dim() == 3 && v_scale.dim() == 3,
        "K/V scale must have shape [pages, Hkv, page_size]"
    );
    TORCH_CHECK(block_n == 16, "请将block_n的更改同步到cuda调用层");
    TORCH_CHECK(page_table.dim() == 2 && seq_lens.dim() == 1);
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes());
    TORCH_CHECK(k_scale.sizes() == v_scale.sizes());
    TORCH_CHECK(output.sizes() == q.sizes());

    const int batch_size = q.size(0);
    const int num_q_heads = q.size(1);
    const int head_dim = q.size(2);
    const int num_k_heads = k_cache.size(1);
    const int page_size = k_cache.size(2);
    const int max_page_num = page_table.size(1);

    TORCH_CHECK(k_cache.size(3) == head_dim);
    TORCH_CHECK(num_k_heads > 0 && num_q_heads % num_k_heads == 0);
    TORCH_CHECK(
        head_dim > 0 && head_dim <= 1024 && (head_dim & (head_dim - 1)) == 0,
        "This baseline requires a power-of-two head_dim no larger than 1024"
    );
    TORCH_CHECK(page_table.size(0) == batch_size && seq_lens.size(0) == batch_size);
    TORCH_CHECK(k_scale.size(0) == k_cache.size(0));
    TORCH_CHECK(k_scale.size(1) == num_k_heads && k_scale.size(2) == page_size);

    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(
        q.data_ptr<at::BFloat16>()
    );
    const int8_t* k_cache_ptr = k_cache.data_ptr<int8_t>();
    const int8_t* v_cache_ptr = v_cache.data_ptr<int8_t>();
    const float* k_scale_ptr = k_scale.data_ptr<float>();
    const float* v_scale_ptr = v_scale.data_ptr<float>();
    const int64_t* page_table_ptr = page_table.data_ptr<int64_t>();
    const int64_t* seq_lens_ptr = seq_lens.data_ptr<int64_t>();
    float* output_ptr = output.data_ptr<float>();

    //确保在当前作用域内，所有后续的 CUDA 操作都强制运行在 q 张量所在的 GPU 上，并在作用域结束时自动恢复之前的环境
    const c10::cuda::CUDAGuard device_guard(q.device());

    // kernel 是异步执行的，释放 GIL 让其他 Python 线程可以继续工作。
    py::gil_scoped_release release;
    launch_paged_attention_decode(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        page_table_ptr,
        seq_lens_ptr,
        max_page_num,
        batch_size,
        block_n,
        output_ptr,
        1.0F / std::sqrt(static_cast<float>(head_dim))
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "paged_attention_decode_cuda",
        &paged_attention_decode,
        "Paged attention decode (CUDA)"
    );
}
