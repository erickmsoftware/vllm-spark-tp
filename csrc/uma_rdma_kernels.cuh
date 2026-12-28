// SPDX-License-Identifier: Apache-2.0
// Pure CUDA/C++17 zero-copy UMA collective kernels (N = 2, 3, 4).
// Fixed rank order (r = 0..N-1) accumulated in FP32 for 0-ULP batch invariance.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace spark_tp {
namespace uma {

static constexpr int kNumSlots = 8;
static constexpr uint64_t kSlotMask = kNumSlots - 1;
static constexpr int kMaxWorldSize = 4;
static constexpr size_t kSingleCtaThresholdBytes = 16 * 1024;
static constexpr int kBlockThreads = 256;

enum CollectiveOp : uint32_t {
  kOpNone = 0,
  kOpAllReduce = 1,
  kOpAllGather = 2,
  kOpReduceScatter = 3,
};

// 64-byte-aligned control block in cudaHostAllocMapped memory.
struct alignas(64) UmaControlBlock {
  alignas(64) volatile uint64_t gpu_doorbell_seq;
  uint32_t gpu_doorbell_op;
  uint32_t gpu_doorbell_pad;
  uint64_t gpu_doorbell_nbytes;

  alignas(64) volatile uint64_t proxy_done_seq;
  alignas(64) volatile uint64_t gpu_done_seq;
  alignas(64) uint64_t dev_seq;
  alignas(64) uint32_t cta_arrive_cnt;
  alignas(64) uint32_t cta_done_cnt;
  alignas(64) volatile uint64_t cta_go_seq;
};

// Device-side system-scope memory ordering & cache-bypassing loads (Grace + SM121).
__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const volatile uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void st_release_sys_u64(volatile uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const volatile uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void st_release_gpu_u64(volatile uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
  return val;
}

__device__ __forceinline__ uint8_t ld_global_cv_u8(const uint8_t* ptr) {
  uint32_t val;
  asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(val) : "l"(ptr));
  return static_cast<uint8_t>(val);
}

__device__ __forceinline__ uint16_t ld_global_cv_u16(const uint16_t* ptr) {
  uint32_t val;
  asm volatile("ld.global.cv.u16 %0, [%1];" : "=r"(val) : "l"(ptr));
  return static_cast<uint16_t>(val);
}

__device__ __forceinline__ float ld_global_cv_f32(const float* ptr) {
  uint32_t bits = ld_global_cv_u32(reinterpret_cast<const uint32_t*>(ptr));
  return __uint_as_float(bits);
}

template <typename T>
__device__ __forceinline__ float to_f32_cv(const T* ptr);

template <>
__device__ __forceinline__ float to_f32_cv<float>(const float* ptr) {
  return ld_global_cv_f32(ptr);
}

template <>
__device__ __forceinline__ float to_f32_cv<__half>(const __half* ptr) {
  uint16_t bits = ld_global_cv_u16(reinterpret_cast<const uint16_t*>(ptr));
  return __half2float(__ushort_as_half(bits));
}

template <>
__device__ __forceinline__ float to_f32_cv<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  uint16_t bits = ld_global_cv_u16(reinterpret_cast<const uint16_t*>(ptr));
  return __bfloat162float(__ushort_as_bfloat16(bits));
}

template <typename T>
__device__ __forceinline__ float to_f32_local(T v);

template <>
__device__ __forceinline__ float to_f32_local<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ float to_f32_local<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32_local<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

// Helper: coordinated doorbell publish & peer-arrival wait across 1 or more CTAs.
__device__ __forceinline__ uint64_t uma_begin_slot(UmaControlBlock* ctl) {
  __shared__ uint64_t s_seq;
  if (threadIdx.x == 0) {
    s_seq = ld_acquire_gpu_u64(&ctl->dev_seq) + 1;
  }
  __syncthreads();
  return s_seq;
}

__device__ __forceinline__ void uma_publish_and_wait(UmaControlBlock* ctl, uint64_t seq,
                                                     uint32_t op, uint64_t nbytes) {
  __syncthreads();
  // Ensure all send_buf writes by this CTA are globally visible to the CPU/NIC.
  __threadfence_system();
  if (gridDim.x == 1) {
    if (threadIdx.x == 0) {
      ctl->gpu_doorbell_op = op;
      ctl->gpu_doorbell_nbytes = nbytes;
      st_release_sys_u64(&ctl->gpu_doorbell_seq, seq);
      while (ld_acquire_sys_u64(&ctl->proxy_done_seq) < seq) {
      }
    }
    __syncthreads();
    return;
  }
  if (threadIdx.x == 0) {
    uint32_t arrived = atomicAdd(&ctl->cta_arrive_cnt, 1u) + 1u;
    if (arrived == gridDim.x) {
      ctl->cta_arrive_cnt = 0u;
      ctl->gpu_doorbell_op = op;
      ctl->gpu_doorbell_nbytes = nbytes;
      st_release_sys_u64(&ctl->gpu_doorbell_seq, seq);
      while (ld_acquire_sys_u64(&ctl->proxy_done_seq) < seq) {
      }
      st_release_gpu_u64(&ctl->cta_go_seq, seq);
    } else {
      while (ld_acquire_gpu_u64(&ctl->cta_go_seq) < seq) {
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void uma_finish_slot(UmaControlBlock* ctl, uint64_t seq) {
  __syncthreads();
  if (gridDim.x == 1) {
    if (threadIdx.x == 0) {
      st_release_sys_u64(&ctl->gpu_done_seq, seq);
      st_release_gpu_u64(&ctl->dev_seq, seq);
    }
    return;
  }
  if (threadIdx.x == 0) {
    uint32_t done = atomicAdd(&ctl->cta_done_cnt, 1u) + 1u;
    if (done == gridDim.x) {
      ctl->cta_done_cnt = 0u;
      st_release_sys_u64(&ctl->gpu_done_seq, seq);
      st_release_gpu_u64(&ctl->dev_seq, seq);
    }
  }
}

__device__ __forceinline__ void copy_bytes_to_send(uint8_t* dst, const uint8_t* src,
                                                   uint64_t nbytes, uint64_t tid,
                                                   uint64_t stride) {
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) |
                          reinterpret_cast<uintptr_t>(dst)) & 3u) == 0u;
  if (aligned4) {
    uint64_t nwords = nbytes >> 2;
    auto* d32 = reinterpret_cast<uint32_t*>(dst);
    const auto* s32 = reinterpret_cast<const uint32_t*>(src);
    for (uint64_t i = tid; i < nwords; i += stride) {
      d32[i] = s32[i];
    }
    for (uint64_t i = (nwords << 2) + tid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
  } else {
    for (uint64_t i = tid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
  }
}

__device__ __forceinline__ void copy_bytes_cv(uint8_t* dst, const uint8_t* src,
                                              uint64_t nbytes, uint64_t tid,
                                              uint64_t stride) {
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) |
                          reinterpret_cast<uintptr_t>(dst)) & 3u) == 0u;
  if (aligned4) {
    uint64_t nwords = nbytes >> 2;
    auto* d32 = reinterpret_cast<uint32_t*>(dst);
    const auto* s32 = reinterpret_cast<const uint32_t*>(src);
    for (uint64_t i = tid; i < nwords; i += stride) {
      d32[i] = ld_global_cv_u32(s32 + i);
    }
    for (uint64_t i = (nwords << 2) + tid; i < nbytes; i += stride) {
      dst[i] = ld_global_cv_u8(src + i);
    }
  } else {
    for (uint64_t i = tid; i < nbytes; i += stride) {
      dst[i] = ld_global_cv_u8(src + i);
    }
  }
}

template <typename T, int N>
__global__ __launch_bounds__(kBlockThreads) void uma_all_reduce_kernel(
    UmaControlBlock* ctl, uint8_t* send_base, uint8_t* recv_base, size_t slot_bytes,
    int self_rank, const T* __restrict__ input, T* __restrict__ output, uint64_t numel) {
  const uint64_t seq = uma_begin_slot(ctl);
  const uint64_t slot = (seq - 1) & kSlotMask;
  const uint64_t nbytes = numel * sizeof(T);
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

  uint8_t* send_slot = send_base + slot * slot_bytes;
  copy_bytes_to_send(send_slot, reinterpret_cast<const uint8_t*>(input), nbytes, tid, stride);

  uma_publish_and_wait(ctl, seq, kOpAllReduce, nbytes);

  const uint8_t* recv_slot = recv_base + slot * (static_cast<size_t>(N) * slot_bytes);
  // Fixed rank-order (0..N-1) FP32 accumulation guarantees 0-ULP batch invariance.
  for (uint64_t i = tid; i < numel; i += stride) {
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < N; ++r) {
      if (r == self_rank) {
        acc += to_f32_local<T>(input[i]);
      } else {
        const T* peer = reinterpret_cast<const T*>(recv_slot + static_cast<size_t>(r) * slot_bytes);
        acc += to_f32_cv<T>(peer + i);
      }
    }
    output[i] = from_f32<T>(acc);
  }

  uma_finish_slot(ctl, seq);
}

template <int N>
__global__ __launch_bounds__(kBlockThreads) void uma_all_gather_kernel(
    UmaControlBlock* ctl, uint8_t* send_base, uint8_t* recv_base, size_t slot_bytes,
    int self_rank, const uint8_t* __restrict__ input, uint8_t* __restrict__ output,
    uint64_t nbytes) {
  const uint64_t seq = uma_begin_slot(ctl);
  const uint64_t slot = (seq - 1) & kSlotMask;
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

  uint8_t* send_slot = send_base + slot * slot_bytes;
  copy_bytes_to_send(send_slot, input, nbytes, tid, stride);

  uma_publish_and_wait(ctl, seq, kOpAllGather, nbytes);

  const uint8_t* recv_slot = recv_base + slot * (static_cast<size_t>(N) * slot_bytes);
#pragma unroll
  for (int r = 0; r < N; ++r) {
    uint8_t* dst = output + static_cast<size_t>(r) * nbytes;
    if (r == self_rank) {
      for (uint64_t i = tid; i < nbytes; i += stride) {
        dst[i] = input[i];
      }
    } else {
      const uint8_t* peer = recv_slot + static_cast<size_t>(r) * slot_bytes;
      copy_bytes_cv(dst, peer, nbytes, tid, stride);
    }
  }

  uma_finish_slot(ctl, seq);
}

template <typename T, int N>
__global__ __launch_bounds__(kBlockThreads) void uma_reduce_scatter_kernel(
    UmaControlBlock* ctl, uint8_t* send_base, uint8_t* recv_base, size_t slot_bytes,
    int self_rank, const T* __restrict__ input, T* __restrict__ output, uint64_t chunk_numel) {
  const uint64_t seq = uma_begin_slot(ctl);
  const uint64_t slot = (seq - 1) & kSlotMask;
  const uint64_t nbytes = chunk_numel * sizeof(T) * N;
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

  // Send the full input chunk vector (or peer shards in the RDMA path).
  uint8_t* send_slot = send_base + slot * slot_bytes;
  copy_bytes_to_send(send_slot, reinterpret_cast<const uint8_t*>(input), nbytes, tid, stride);

  uma_publish_and_wait(ctl, seq, kOpReduceScatter, nbytes);

  const uint8_t* recv_slot = recv_base + slot * (static_cast<size_t>(N) * slot_bytes);
  const uint64_t self_off = static_cast<uint64_t>(self_rank) * chunk_numel;
  for (uint64_t i = tid; i < chunk_numel; i += stride) {
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < N; ++r) {
      if (r == self_rank) {
        acc += to_f32_local<T>(input[self_off + i]);
      } else {
        const T* peer = reinterpret_cast<const T*>(recv_slot + static_cast<size_t>(r) * slot_bytes);
        acc += to_f32_cv<T>(peer + self_off + i);
      }
    }
    output[i] = from_f32<T>(acc);
  }

  uma_finish_slot(ctl, seq);
}

inline size_t single_cta_threshold_bytes() {
  static const size_t threshold = []() -> size_t {
    const char* raw = std::getenv("VLLM_SPARK_TP_SINGLE_CTA_BYTES");
    if (!raw || !raw[0]) return kSingleCtaThresholdBytes;
    char* end = nullptr;
    unsigned long long val = std::strtoull(raw, &end, 10);
    if (end == raw || val == 0) return kSingleCtaThresholdBytes;
    return static_cast<size_t>(val);
  }();
  return threshold;
}

inline int pick_grid_size(uint64_t nbytes, int max_ctas = 8) {
  if (nbytes <= single_cta_threshold_bytes()) return 1;
  uint64_t est = (nbytes + (32 * 1024 - 1)) / (32 * 1024);
  if (est < 2) est = 2;
  if (est > static_cast<uint64_t>(max_ctas)) est = static_cast<uint64_t>(max_ctas);
  return static_cast<int>(est);
}

}  // namespace uma
}  // namespace spark_tp
