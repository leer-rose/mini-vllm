#pragma once

#include <cuda_bf16.h>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

void launch_paged_attention_decode(
    const __nv_bfloat16* q,  // [B, Hq, D]
    const int8_t* k_cache,   // [物理页数, Hkv, 页大小, D]
    const int8_t* v_cache,
    const float* k_scale,    // [物理页数, Hkv, 页大小]
    const float* v_scale,
    const int64_t* page_table,
    const int64_t* seq_lens,
    int max_page_num,
    int batch_size,
    int block_n,
    float* output,           // [B, Hq, D]
    float scale
);

#ifdef __cplusplus
}
#endif
