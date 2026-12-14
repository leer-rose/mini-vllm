#include "bind.h"

#include <c10/cuda/CUDAException.h>//错误管理
#include <c10/cuda/CUDAStream.h>//cuda流管理
#include <cuda_runtime.h>
#include <thrust/sequence.h>
#include <thrust/device_vector.h>
#include <cub/block/block_reduce.cuh>
#include <cfloat> //用于 FLT_MAX
#include <cmath>

//现在这个函数一次性只能处理最多32个数
//这个函数只能在 GPU 设备端（核函数内）运行
//强制内联,让编译器把这段逻辑直接塞进核函数的汇编里
__device__ __forceinline__
float warp_reduce_sum(float val) {
    //完全展开这个循环， 因为这个循环固定只执行 5 次
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        //__shfl_down_sync是将（Lane ID + offset）的线程手里的 val 拿过来，加到自己的 val 上
        //也就是16号会拿16 + 16 = 32号的val来
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template<int THREAD_NUM, int BLOCK_N, int num_q_heads, 
            int num_k_heads, int head_dim, int page_size>
__global__ void paged_attention_decode_kernell(
    const __nv_bfloat16* q,  // [B, Hq, D]
    const int8_t* k_cache,   // [物理页数, Hkv, 页大小, D]
    const int8_t* v_cache,
    const float* k_scale,    // [物理页数, Hkv, 页大小]
    const float* v_scale,
    const int64_t* page_table,
    const int64_t* seq_lens,
    const int max_page_num,
    float* output,           // [B, Hq, D]
    const float scale
) {
    using BlockReduce = cub::BlockReduce<float, THREAD_NUM>;
    const int q_head = blockIdx.x;
    const int batch = blockIdx.y;
    const int dim = threadIdx.x;

    const int group_size = num_q_heads / num_k_heads;
    const int kv_head = q_head / group_size;

    const int seq_len = seq_lens[batch];
    const int q_dim_offset = (batch * num_q_heads + q_head) * head_dim + dim;
    const float q_value = __bfloat162float(q[q_dim_offset]);

    __shared__ float m_i;
    __shared__ float l_i;
    float acc = 0.0F;//每个线程都交一份
    //shared_memory不能直接初始化,交由一个线程做就行
    if (dim == 0) {
        m_i = -INFINITY;
        l_i = 0.0F;
    }
    __syncthreads();

    __shared__ float score_shared[BLOCK_N];
    __shared__ typename BlockReduce::TempStorage temp_storage; // 共享内存临时存储

    for (int token = 0; token < seq_len; token += BLOCK_N) {
        constexpr int warp_num = THREAD_NUM / 32;
        constexpr int dim_per_lane = head_dim / 32;
        const int increment = min(BLOCK_N, seq_len - token);
        const int logical_page = token / page_size;
        const int physical_page = page_table[batch * max_page_num + logical_page];

        //在本地留一个变量来存一个token中4个维度的累加值，最后再一起利用Shuffle进行同步计算
        //在大多数情况下都是BLOCK_N，所以直接用编译期常量来优化循环性能
        for (int i = 0; i < BLOCK_N; ++i){
            if(i >= increment)continue;
            //进入到该warp负责的token
            if (i % warp_num == dim / 32){
                float partial = 0;
                //类似屏蔽的作用，因为后面的内存读取会越界，但是每个循环都要判断一次，这个后面再看有没有更好的替代
                const int scale_offset = (physical_page * num_k_heads + kv_head) * page_size + i;
                #pragma unroll
                //每个lane处理4个dim
                for (int di = 0; di < dim_per_lane; ++di){
                    const int dim_ = di * 32 + dim;
                    const int cache_offset = (scale_offset)* head_dim + dim_;
                    const float k_value = static_cast<float>(k_cache[cache_offset]) * k_scale[scale_offset];
                    partial += q_value * k_value;
                }
                float score = warp_reduce_sum(partial);
                if (dim % 32 == 0){
                    //已经进入指定token，直接写，放心写
                    score_shared[i] = score * scale;
                }
            }
        }
        __syncthreads();


        //无效的token也就是超出的token的score是0，这里屏蔽掉，改成最小不影响softmax
        float val = dim < increment ? score_shared[dim] : -INFINITY;
        float block_max = BlockReduce(temp_storage).Reduce(val, cub::Max());
        __syncthreads();

        __shared__ float weight[BLOCK_N];
        __shared__ float m_new;
        __shared__ float alpha;

        //历史值的矫正交给一个线程就行
        if (dim == 0){
            m_new = fmaxf(m_i, block_max);
            alpha = expf(m_i - m_new);
            l_i *= alpha;
        }
        __syncthreads();

        acc *= alpha;

        //现在的block_n是16，一个warp就行，而且这个函数也只能用一个warp
        if (dim < 32) {
            //依旧屏蔽无效token
            float val;
            if(dim < increment){
                weight[dim] = expf(score_shared[dim] - m_new);
                val = dim;
            }else{
                weight[dim] = 0.0F;
                val = 0.0F;
            }
            float page_sum = warp_reduce_sum(val);

            if (dim == 0) {
                l_i  += page_sum;
                m_i = m_new;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < BLOCK_N; ++i){
            const int scale_offset = (physical_page * num_k_heads + kv_head) * page_size + i;
            const int cache_offset = (scale_offset)* head_dim + dim;
            const float v_value = static_cast<float>(v_cache[cache_offset]) * v_scale[scale_offset];
            acc += weight[i] * v_value;
        }
    }
    output[q_dim_offset] = acc / l_i;
}

void launch_paged_attention_decode(
    const __nv_bfloat16* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const float* k_scale,
    const float* v_scale,
    const int64_t* page_table,
    const int64_t* seq_lens,
    const int max_page_num,
    const int batch_size,
    const int block_n,
    float* output,
    const float scale
) {
    //为了加速这里直接根据模型参数来优化
    constexpr int num_q_head = 32;
    constexpr int num_kv_head = 8;
    constexpr int head_dim = 128;
    constexpr int page_size = 16;
    const dim3 grid(num_q_head, batch_size);
    const dim3 block(head_dim);
    if (block.x < block_n)throw std::runtime_error("每次处理的token数不能比block的线程数小");
    const auto stream = c10::cuda::getCurrentCUDAStream();
    //为了让 kernel 和 PyTorch 的其他操作排在同一条 GPU 执行队列里，保证先后顺序

    //thread_num, block_n, q, kv, head_dim, page_szie
    paged_attention_decode_kernell<128, 16, num_q_head, num_kv_head, head_dim, page_size>
    <<<grid, block, 0, stream.stream()>>>(
        q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        page_table,
        seq_lens,
        max_page_num,
        output,
        scale
    );
    //这个宏通过检查 cudaGetLastError()，能捕获这类启动配置错误，并给出一个贴近源码的早期诊断
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
