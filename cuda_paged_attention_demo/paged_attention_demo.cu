// 一个从向量加法走到 PagedAttention 的 CUDA C++ 教学 demo。
//
// 建议阅读顺序：
//   1. vector_add_kernel + run_vector_add_demo：线程、线程块和显存拷贝。
//   2. paged_attention_decode_kernel：页表寻址、GQA、shared memory 和同步。
//   3. gather_kv + reference_attention：独立的 CPU 参考答案。
//   4. run_paged_attention_demo：构造乱序物理页并检查数值误差。
//
// 本文件只实现单 token decode，使用 FP32，优先展示正确性和 CUDA 基本概念。
// 它不是生产级高性能 kernel，也不包含 INT8、prefill、split-KV 或 Tensor Core。

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

// CUDA API 的返回值必须检查。kernel 启动本身不会返回执行期间的错误，
// 所以启动后还要检查 cudaGetLastError，并在适当位置调用 cudaDeviceSynchronize。
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t status = (call);                                             \
        if (status != cudaSuccess) {                                             \
            std::cerr << "CUDA error at " << __FILE__ << ':' << __LINE__         \
                      << "\n  " << #call << "\n  "                               \
                      << cudaGetErrorString(status) << std::endl;                 \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                       \
    } while (0)

// ============================================================================
// 第一部分：最小 CUDA kernel——向量加法
// ============================================================================

// __global__ 表示：这个函数在 GPU 上执行，由 CPU 通过 <<<grid, block>>> 启动。
// 每个线程都会执行同一份代码，但 blockIdx 和 threadIdx 不同，因此负责不同元素。
__global__ void vector_add_kernel(
    const float* x,
    const float* y,
    float* output,
    int count
) {
    // 一维 grid 中，线程的全局编号 = 块编号 * 每块线程数 + 块内线程编号。
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    // 最后一个 block 可能越过数组末尾。例如 1000 个元素、每块 256 个线程，
    // 第 4 个块只有 232 个有效线程；if 相当于 Triton demo 中的 mask。
    if (index < count) {
        output[index] = x[index] + y[index];
    }
}

void run_vector_add_demo() {
    std::cout << "============================================================\n"
              << "示例 1：向量加法\n";

    constexpr int count = 1000;
    constexpr int threads_per_block = 256;

    std::vector<float> x(count);
    std::vector<float> y(count);
    std::iota(x.begin(), x.end(), 0.0F);
    for (int i = 0; i < count; ++i) {
        y[i] = 2.0F * x[i];
    }

    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_output = nullptr;
    const size_t bytes = count * sizeof(float);

    // CPU 的 std::vector 位于主机内存，kernel 不能直接读取它。
    // 先分配 GPU 显存，再把输入从 host 拷贝到 device。
    CUDA_CHECK(cudaMalloc(&device_x, bytes));
    CUDA_CHECK(cudaMalloc(&device_y, bytes));
    CUDA_CHECK(cudaMalloc(&device_output, bytes));
    CUDA_CHECK(cudaMemcpy(device_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_y, y.data(), bytes, cudaMemcpyHostToDevice));

    // 向上取整：ceil(1000 / 256) = 4 个 block。
    const int blocks = (count + threads_per_block - 1) / threads_per_block;
    vector_add_kernel<<<blocks, threads_per_block>>>(
        device_x, device_y, device_output, count
    );

    // <<<>>> 只是把任务交给 GPU，CPU 不会在这里等待计算结束。
    CUDA_CHECK(cudaGetLastError());

    // DeviceToHost 拷贝会等待相关 GPU 工作完成，再把结果复制回 CPU。
    std::vector<float> actual(count);
    CUDA_CHECK(cudaMemcpy(
        actual.data(), device_output, bytes, cudaMemcpyDeviceToHost
    ));

    for (int i = 0; i < count; ++i) {
        const float expected = x[i] + y[i];
        if (actual[i] != expected) {
            std::cerr << "向量加法失败：index=" << i << ", actual=" << actual[i]
                      << ", expected=" << expected << std::endl;
            std::exit(EXIT_FAILURE);
        }
    }

    std::cout << "grid=" << blocks << " blocks, block=" << threads_per_block
              << " threads\n";
    std::cout << "通过：输出前 4 项为 ";
    for (int i = 0; i < 4; ++i) {
        std::cout << actual[i] << (i == 3 ? '\n' : ' ');
    }

    CUDA_CHECK(cudaFree(device_x));
    CUDA_CHECK(cudaFree(device_y));
    CUDA_CHECK(cudaFree(device_output));
}

// ============================================================================
// 第二部分：PagedAttention decode kernel
// ============================================================================

// 固定形状能让第一版专注于 CUDA，而不是一层层传递配置参数。
// 这些值与现有 Triton 教学 demo 的 attention 示例一致。
constexpr int kBatchSize = 5;
constexpr int kNumQHeads = 4;
constexpr int kNumKVHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kPageSize = 16;
constexpr int kNumPages = 32;
constexpr int kMaxPagesPerSequence = 3;
constexpr std::array<int, kBatchSize> kSequenceLengths = {1, 15, 16, 17, 33};

static_assert(kHeadDim == 64, "本教学 kernel 把 blockDim.x 固定为 64");
static_assert(kNumQHeads % kNumKVHeads == 0, "GQA 要求 Q 头数整除 KV 头数");

// 输入布局（所有张量都是连续的、行优先存储）：
//   q:         [B, Hq, D]
//   k_cache:   [物理页数, Hkv, 页大小, D]
//   v_cache:   与 k_cache 相同
//   page_table:[B, 每条序列的最大逻辑页数]
//   seq_lens:  [B]，包含本次 decode 刚写入的 token
//   output:    [B, Hq, D]
//
// grid 使用二维形状 (Hq, B)，block 使用 64 个线程。
// 一个 block 负责一个 (batch, q_head)，一个线程负责 head_dim 中的一个分量。
__global__ void paged_attention_decode_kernel(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const int* page_table,
    const int* seq_lens,
    float* output,
    float scale
) {
    const int q_head = blockIdx.x;
    const int batch = blockIdx.y;
    const int d = threadIdx.x;

    // GQA：Q 头 [0,1] 共用 KV 头 0，Q 头 [2,3] 共用 KV 头 1。
    // 只改变 KV 的读取地址，不复制 K/V 数据。
    constexpr int group_size = kNumQHeads / kNumKVHeads;
    const int kv_head = q_head / group_size;

    // 同一 block 的所有线程处理同一序列，因此 seq_len 和循环次数完全一致。
    // 这一点很重要：下面的 __syncthreads() 必须被 block 内所有线程执行到。
    const int seq_len = seq_lens[batch];
    const int q_offset = (batch * kNumQHeads + q_head) * kHeadDim + d;
    const float q_value = q[q_offset];

    // online softmax 的三个状态：
    //   m_i：目前见过的最大 logit；
    //   l_i：exp(logit - m_i) 的累计和；
    //   acc：当前线程负责的 V 分量的加权和。
    float m_i = -INFINITY;
    float l_i = 0.0F;
    float acc = 0.0F;

    // shared memory 属于整个 block。这里先把 64 个线程的 q[d]*k[d]
    // 放进数组，再归约为一个 Q·K 点积。
    __shared__ float partial[kHeadDim];
    __shared__ float score_shared;

    // decode 的 query 可以看见 [0, seq_len) 中的全部 token，包括自己。
    // 本教学版逐 token 处理；真实高性能实现通常按 tile/page 并行处理。
    for (int token = 0; token < seq_len; ++token) {
        // PagedAttention 的关键：逻辑页号不是物理页号。
        const int logical_page = token / kPageSize;
        const int physical_page =
            page_table[batch * kMaxPagesPerSequence + logical_page];
        const int slot = token % kPageSize;

        // K/V 的元素地址：
        // (((physical_page * Hkv + kv_head) * page_size + slot) * D + d)
        // 相邻线程的 d 相邻，因此一次 warp 加载的是连续显存地址。
        const int cache_offset =
            ((physical_page * kNumKVHeads + kv_head) * kPageSize + slot)
                * kHeadDim
            + d;

        partial[d] = q_value * k_cache[cache_offset];
        __syncthreads();

        // shared-memory 树形归约：
        // 第 1 轮：0 加 32、1 加 33……得到 32 个部分和；
        // 第 2 轮：0 加 16、1 加 17……直到只剩 partial[0]。
        // 每轮后都要同步，保证下一轮读取的是本轮已经写完的数据。
        for (int stride = kHeadDim / 2; stride > 0; stride /= 2) {
            if (d < stride) {
                partial[d] += partial[d + stride];
            }
            __syncthreads();
        }

        // score 对所有线程都相同。线程 0 写入 shared memory，其他线程读取。
        if (d == 0) {
            score_shared = partial[0] * scale;
        }
        __syncthreads();

        const float score = score_shared;

        // 如果新 score 更大，旧的 l_i 和 acc 用的是旧 m_i，
        // 必须乘 alpha = exp(m_old - m_new)，转换到新的指数基准。
        // 第一次 m_i=-inf，alpha=0，正好清空初始化为零的旧状态。
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float weight = expf(score - m_new);
        const float v_value = v_cache[cache_offset];

        l_i = l_i * alpha + weight;
        acc = acc * alpha + weight * v_value;
        m_i = m_new;

        // 为教学保留这道屏障：确保所有线程用完本 token 的 shared 数据后，
        // 才进入下一 token，复用 partial 和 score_shared。
        __syncthreads();
    }

    // 每个线程只写自己负责的 d，无需再由线程 0 串行写整个向量。
    // decode 的 seq_len >= 1，因此 l_i 不为零。
    output[q_offset] = acc / l_i;
}

// ============================================================================
// 第三部分：CPU 参考答案
// ============================================================================

using HostCache = std::vector<float>;
using DenseCache = std::vector<float>;

// 把物理页池 gather 成 [B, max_tokens, Hkv, D] 的稠密 K/V。
// 未超过 seq_len 的位置才会被读取；其余位置保持为零，并在 attention 中忽略。
void gather_kv(
    const HostCache& physical_cache,
    const std::vector<int>& page_table,
    DenseCache& dense_cache
) {
    constexpr int max_tokens = kMaxPagesPerSequence * kPageSize;
    dense_cache.assign(
        kBatchSize * max_tokens * kNumKVHeads * kHeadDim, 0.0F
    );

    for (int batch = 0; batch < kBatchSize; ++batch) {
        for (int token = 0; token < kSequenceLengths[batch]; ++token) {
            const int logical_page = token / kPageSize;
            const int physical_page =
                page_table[batch * kMaxPagesPerSequence + logical_page];
            const int slot = token % kPageSize;

            for (int kv_head = 0; kv_head < kNumKVHeads; ++kv_head) {
                for (int d = 0; d < kHeadDim; ++d) {
                    const int physical_offset =
                        ((physical_page * kNumKVHeads + kv_head) * kPageSize + slot)
                            * kHeadDim
                        + d;
                    const int dense_offset =
                        ((batch * max_tokens + token) * kNumKVHeads + kv_head)
                            * kHeadDim
                        + d;
                    dense_cache[dense_offset] = physical_cache[physical_offset];
                }
            }
        }
    }
}

// 使用稠密 K/V 和 double 累加计算稳定 softmax，避免把 GPU kernel 的
// online-softmax 写法原样复制到参考实现里。
std::vector<float> reference_attention(
    const std::vector<float>& q,
    const DenseCache& dense_k,
    const DenseCache& dense_v
) {
    constexpr int max_tokens = kMaxPagesPerSequence * kPageSize;
    constexpr int group_size = kNumQHeads / kNumKVHeads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    std::vector<float> output(kBatchSize * kNumQHeads * kHeadDim);

    for (int batch = 0; batch < kBatchSize; ++batch) {
        const int seq_len = kSequenceLengths[batch];
        for (int q_head = 0; q_head < kNumQHeads; ++q_head) {
            const int kv_head = q_head / group_size;
            std::vector<double> scores(seq_len);

            for (int token = 0; token < seq_len; ++token) {
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    const int q_offset =
                        (batch * kNumQHeads + q_head) * kHeadDim + d;
                    const int k_offset =
                        ((batch * max_tokens + token) * kNumKVHeads + kv_head)
                            * kHeadDim
                        + d;
                    dot += static_cast<double>(q[q_offset]) * dense_k[k_offset];
                }
                scores[token] = dot * scale;
            }

            // 先减最大值再 exp，避免大 logit 造成 exp 上溢。
            const double max_score =
                *std::max_element(scores.begin(), scores.end());
            std::array<double, kHeadDim> acc{};
            double denominator = 0.0;

            for (int token = 0; token < seq_len; ++token) {
                const double weight = std::exp(scores[token] - max_score);
                denominator += weight;
                for (int d = 0; d < kHeadDim; ++d) {
                    const int v_offset =
                        ((batch * max_tokens + token) * kNumKVHeads + kv_head)
                            * kHeadDim
                        + d;
                    acc[d] += weight * dense_v[v_offset];
                }
            }

            for (int d = 0; d < kHeadDim; ++d) {
                const int output_offset =
                    (batch * kNumQHeads + q_head) * kHeadDim + d;
                output[output_offset] =
                    static_cast<float>(acc[d] / denominator);
            }
        }
    }
    return output;
}

// ============================================================================
// 第四部分：准备数据、启动 kernel、检查结果
// ============================================================================

void fill_random(std::vector<float>& values, std::mt19937& generator) {
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    for (float& value : values) {
        value = distribution(generator);
    }
}

void run_paged_attention_demo() {
    std::cout << "============================================================\n"
              << "示例 2：跨物理页的 GQA PagedAttention\n";

    std::mt19937 generator(0);
    std::vector<float> q(kBatchSize * kNumQHeads * kHeadDim);
    std::vector<float> k_cache(kNumPages * kNumKVHeads * kPageSize * kHeadDim);
    std::vector<float> v_cache(k_cache.size());
    fill_random(q, generator);
    fill_random(k_cache, generator);
    fill_random(v_cache, generator);

    std::vector<int> seq_lens(kSequenceLengths.begin(), kSequenceLengths.end());

    // 页表未使用的格子填 -1。如果 kernel 错读尾页，-1 会使非法地址问题暴露。
    std::vector<int> page_table(kBatchSize * kMaxPagesPerSequence, -1);
    std::vector<int> shuffled_pages(kNumPages);
    std::iota(shuffled_pages.begin(), shuffled_pages.end(), 0);
    std::shuffle(shuffled_pages.begin(), shuffled_pages.end(), generator);

    int next_page = 0;
    for (int batch = 0; batch < kBatchSize; ++batch) {
        const int needed_pages =
            (kSequenceLengths[batch] + kPageSize - 1) / kPageSize;
        for (int logical_page = 0; logical_page < needed_pages; ++logical_page) {
            page_table[batch * kMaxPagesPerSequence + logical_page] =
                shuffled_pages[next_page++];
        }
    }

    // CPU 先把页池 gather 成稠密 K/V，再用普通 attention 得到可信答案。
    DenseCache dense_k;
    DenseCache dense_v;
    gather_kv(k_cache, page_table, dense_k);
    gather_kv(v_cache, page_table, dense_v);
    const std::vector<float> expected = reference_attention(q, dense_k, dense_v);

    float* device_q = nullptr;
    float* device_k = nullptr;
    float* device_v = nullptr;
    float* device_output = nullptr;
    int* device_page_table = nullptr;
    int* device_seq_lens = nullptr;

    const size_t q_bytes = q.size() * sizeof(float);
    const size_t cache_bytes = k_cache.size() * sizeof(float);
    const size_t output_bytes = expected.size() * sizeof(float);
    const size_t table_bytes = page_table.size() * sizeof(int);
    const size_t lengths_bytes = seq_lens.size() * sizeof(int);

    CUDA_CHECK(cudaMalloc(&device_q, q_bytes));
    CUDA_CHECK(cudaMalloc(&device_k, cache_bytes));
    CUDA_CHECK(cudaMalloc(&device_v, cache_bytes));
    CUDA_CHECK(cudaMalloc(&device_output, output_bytes));
    CUDA_CHECK(cudaMalloc(&device_page_table, table_bytes));
    CUDA_CHECK(cudaMalloc(&device_seq_lens, lengths_bytes));

    CUDA_CHECK(cudaMemcpy(device_q, q.data(), q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_k, k_cache.data(), cache_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_v, v_cache.data(), cache_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_page_table, page_table.data(), table_bytes, cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        device_seq_lens, seq_lens.data(), lengths_bytes, cudaMemcpyHostToDevice
    ));

    // grid.x = Q 头编号，grid.y = batch 编号；每个 block 有 D 个线程。
    const dim3 grid(kNumQHeads, kBatchSize);
    const dim3 block(kHeadDim);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    paged_attention_decode_kernel<<<grid, block>>>(
        device_q,
        device_k,
        device_v,
        device_page_table,
        device_seq_lens,
        device_output,
        scale
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> actual(expected.size());
    CUDA_CHECK(cudaMemcpy(
        actual.data(), device_output, output_bytes, cudaMemcpyDeviceToHost
    ));

    double max_absolute_error = 0.0;
    double max_relative_error = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(
            static_cast<double>(actual[i]) - static_cast<double>(expected[i])
        );
        max_absolute_error = std::max(max_absolute_error, error);
        max_relative_error = std::max(
            max_relative_error,
            error / std::max(1.0, std::abs(static_cast<double>(expected[i])))
        );
    }

    // GPU 使用 FP32、不同归约顺序和逐 token online softmax，不期待位级一致。
    constexpr double tolerance = 2e-4;
    if (max_absolute_error > tolerance || !std::isfinite(max_absolute_error)) {
        std::cerr << "PagedAttention 对拍失败：最大绝对误差="
                  << max_absolute_error << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::cout << "序列长度：1, 15, 16, 17, 33\n"
              << "Q/KV 头数：" << kNumQHeads << '/' << kNumKVHeads
              << "，head_dim=" << kHeadDim << "，页大小=" << kPageSize << '\n'
              << "每条序列的逻辑页 -> 物理页（-1 表示未使用）：\n";
    for (int batch = 0; batch < kBatchSize; ++batch) {
        std::cout << "  ";
        for (int page = 0; page < kMaxPagesPerSequence; ++page) {
            std::cout << page_table[batch * kMaxPagesPerSequence + page] << ' ';
        }
        std::cout << '\n';
    }
    std::cout << std::scientific << std::setprecision(6)
              << "通过：最大绝对误差=" << max_absolute_error
              << "，最大相对误差=" << max_relative_error << '\n';

    std::cout << std::fixed << std::setprecision(6)
              << "第一个序列、第一个 Q 头的输出前 4 项：\n  CUDA: ";
    for (int d = 0; d < 4; ++d) {
        std::cout << actual[d] << ' ';
    }
    std::cout << "\n  CPU:  ";
    for (int d = 0; d < 4; ++d) {
        std::cout << expected[d] << ' ';
    }
    std::cout << '\n';

    CUDA_CHECK(cudaFree(device_q));
    CUDA_CHECK(cudaFree(device_k));
    CUDA_CHECK(cudaFree(device_v));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_page_table));
    CUDA_CHECK(cudaFree(device_seq_lens));
}

int main() {
    int device = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    std::cout << "GPU: " << properties.name << ", compute capability "
              << properties.major << '.' << properties.minor << '\n';

    run_vector_add_demo();
    run_paged_attention_demo();

    std::cout << "============================================================\n"
              << "两个示例都通过了。\n"
              << "下一步：交换两个逻辑页的物理页号，确认输出仍与 CPU 一致。\n";
    return 0;
}
