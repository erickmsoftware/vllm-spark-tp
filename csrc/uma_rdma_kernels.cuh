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

__device__ __forceinline__ uint4 ld_global_cv_v4_u32(const uint4* ptr) {
  uint4 val;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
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
  const uintptr_t align = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
  if ((align & 15u) == 0u) {
    const uint64_t nvecs = nbytes >> 4;
    auto* d16 = reinterpret_cast<uint4*>(dst);
    const auto* s16 = reinterpret_cast<const uint4*>(src);
    for (uint64_t i = tid; i < nvecs; i += stride) {
      d16[i] = s16[i];
    }
    const uint64_t off = nvecs << 4;
    const uint64_t rem = nbytes - off;
    const uint64_t nwords = rem >> 2;
    auto* d32 = reinterpret_cast<uint32_t*>(dst + off);
    const auto* s32 = reinterpret_cast<const uint32_t*>(src + off);
    for (uint64_t i = tid; i < nwords; i += stride) {
      d32[i] = s32[i];
    }
    for (uint64_t i = off + (nwords << 2) + tid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
  } else if ((align & 3u) == 0u) {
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
  const uintptr_t align = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
  if ((align & 15u) == 0u) {
    const uint64_t nvecs = nbytes >> 4;
    auto* d16 = reinterpret_cast<uint4*>(dst);
    const auto* s16 = reinterpret_cast<const uint4*>(src);
    for (uint64_t i = tid; i < nvecs; i += stride) {
      d16[i] = ld_global_cv_v4_u32(s16 + i);
    }
    const uint64_t off = nvecs << 4;
    const uint64_t rem = nbytes - off;
    const uint64_t nwords = rem >> 2;
    auto* d32 = reinterpret_cast<uint32_t*>(dst + off);
    const auto* s32 = reinterpret_cast<const uint32_t*>(src + off);
    for (uint64_t i = tid; i < nwords; i += stride) {
      d32[i] = ld_global_cv_u32(s32 + i);
    }
    for (uint64_t i = off + (nwords << 2) + tid; i < nbytes; i += stride) {
      dst[i] = ld_global_cv_u8(src + i);
    }
  } else if ((align & 3u) == 0u) {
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

template <typename T>
struct VecReduceTraits;

template <>
struct VecReduceTraits<__nv_bfloat16> {
  static constexpr uint64_t kVec = 8;

  __device__ __forceinline__ static void acc_u16x2(float& a0, float& a1, uint32_t word) {
    a0 += __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(word & 0xffffu)));
    a1 += __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(word >> 16)));
  }

  __device__ __forceinline__ static void accumulate(float acc[8], uint4 v) {
    acc_u16x2(acc[0], acc[1], v.x);
    acc_u16x2(acc[2], acc[3], v.y);
    acc_u16x2(acc[4], acc[5], v.z);
    acc_u16x2(acc[6], acc[7], v.w);
  }

  __device__ __forceinline__ static uint32_t pack_u16x2(float f0, float f1) {
    uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f0)));
    uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(f1)));
    return lo | (hi << 16);
  }

  __device__ __forceinline__ static uint4 pack(const float acc[8]) {
    uint4 out;
    out.x = pack_u16x2(acc[0], acc[1]);
    out.y = pack_u16x2(acc[2], acc[3]);
    out.z = pack_u16x2(acc[4], acc[5]);
    out.w = pack_u16x2(acc[6], acc[7]);
    return out;
  }
};

template <>
struct VecReduceTraits<__half> {
  static constexpr uint64_t kVec = 8;

  __device__ __forceinline__ static void acc_u16x2(float& a0, float& a1, uint32_t word) {
    a0 += __half2float(__ushort_as_half(static_cast<uint16_t>(word & 0xffffu)));
    a1 += __half2float(__ushort_as_half(static_cast<uint16_t>(word >> 16)));
  }

  __device__ __forceinline__ static void accumulate(float acc[8], uint4 v) {
    acc_u16x2(acc[0], acc[1], v.x);
    acc_u16x2(acc[2], acc[3], v.y);
    acc_u16x2(acc[4], acc[5], v.z);
    acc_u16x2(acc[6], acc[7], v.w);
  }

  __device__ __forceinline__ static uint32_t pack_u16x2(float f0, float f1) {
    uint32_t lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(f0)));
    uint32_t hi = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(f1)));
    return lo | (hi << 16);
  }

  __device__ __forceinline__ static uint4 pack(const float acc[8]) {
    uint4 out;
    out.x = pack_u16x2(acc[0], acc[1]);
    out.y = pack_u16x2(acc[2], acc[3]);
    out.z = pack_u16x2(acc[4], acc[5]);
    out.w = pack_u16x2(acc[6], acc[7]);
    return out;
  }
};

template <>
struct VecReduceTraits<float> {
  static constexpr uint64_t kVec = 4;

  __device__ __forceinline__ static void accumulate(float acc[4], uint4 v) {
    acc[0] += __uint_as_float(v.x);
    acc[1] += __uint_as_float(v.y);
    acc[2] += __uint_as_float(v.z);
    acc[3] += __uint_as_float(v.w);
  }

  __device__ __forceinline__ static uint4 pack(const float acc[4]) {
    uint4 out;
    out.x = __float_as_uint(acc[0]);
    out.y = __float_as_uint(acc[1]);
    out.z = __float_as_uint(acc[2]);
    out.w = __float_as_uint(acc[3]);
    return out;
  }
};

template <typename T, int N>
__device__ __forceinline__ void reduce_vec128_step(
    const T* input_base, const uint8_t* recv_slot, size_t slot_bytes,
    uint64_t peer_elem_off, int self_rank, T* output, uint64_t vec_idx) {
  using Traits = VecReduceTraits<T>;
  constexpr int kVec = static_cast<int>(Traits::kVec);
  float acc[kVec];
#pragma unroll
  for (int j = 0; j < kVec; ++j) acc[j] = 0.0f;
  const uint4* in_v = reinterpret_cast<const uint4*>(input_base);
  uint4* out_v = reinterpret_cast<uint4*>(output);
  // Fixed rank order (0..N-1) guarantees 0-ULP bit identity with the scalar path.
#pragma unroll
  for (int r = 0; r < N; ++r) {
    uint4 val;
    if (r == self_rank) {
      val = in_v[vec_idx];
    } else {
      const T* peer = reinterpret_cast<const T*>(recv_slot + static_cast<size_t>(r) * slot_bytes) +
                      peer_elem_off;
      val = ld_global_cv_v4_u32(reinterpret_cast<const uint4*>(peer) + vec_idx);
    }
    Traits::accumulate(acc, val);
  }
  out_v[vec_idx] = Traits::pack(acc);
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
  constexpr uint64_t kVec = VecReduceTraits<T>::kVec;
  const bool vec16 = ((reinterpret_cast<uintptr_t>(input) |
                       reinterpret_cast<uintptr_t>(output) |
                       static_cast<uintptr_t>(slot_bytes)) & 15u) == 0u;
  uint64_t tail_start = 0;
  if (vec16) {
    const uint64_t nvecs = numel / kVec;
    for (uint64_t vi = tid; vi < nvecs; vi += stride) {
      reduce_vec128_step<T, N>(input, recv_slot, slot_bytes, 0, self_rank, output, vi);
    }
    tail_start = nvecs * kVec;
  }
  // Fixed rank-order (0..N-1) FP32 accumulation guarantees 0-ULP batch invariance.
  for (uint64_t i = tail_start + tid; i < numel; i += stride) {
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
  constexpr uint64_t kVec = VecReduceTraits<T>::kVec;
  const bool vec16 = ((reinterpret_cast<uintptr_t>(input + self_off) |
                       reinterpret_cast<uintptr_t>(output) |
                       static_cast<uintptr_t>(slot_bytes) |
                       static_cast<uintptr_t>(self_off * sizeof(T))) & 15u) == 0u;
  uint64_t tail_start = 0;
  if (vec16) {
    const uint64_t nvecs = chunk_numel / kVec;
    for (uint64_t vi = tid; vi < nvecs; vi += stride) {
      reduce_vec128_step<T, N>(input + self_off, recv_slot, slot_bytes, self_off, self_rank,
                               output, vi);
    }
    tail_start = nvecs * kVec;
  }
  for (uint64_t i = tail_start + tid; i < chunk_numel; i += stride) {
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

inline int configured_max_ctas(int default_max = 8) {
  static const int max_ctas = [default_max]() -> int {
    const char* raw = std::getenv("VLLM_SPARK_TP_MAX_CTAS");
    if (!raw || !raw[0]) return default_max;
    char* end = nullptr;
    long val = std::strtol(raw, &end, 10);
    if (end == raw || val < 1) return default_max;
    if (val > 64) val = 64;
    return static_cast<int>(val);
  }();
  return max_ctas;
}

inline int pick_grid_size(uint64_t nbytes, int max_ctas = -1) {
  if (nbytes <= single_cta_threshold_bytes()) return 1;
  const int cap = max_ctas > 0 ? max_ctas : configured_max_ctas();
  uint64_t est = (nbytes + (32 * 1024 - 1)) / (32 * 1024);
  if (est < 2) est = 2;
  if (est > static_cast<uint64_t>(cap)) est = static_cast<uint64_t>(cap);
  return static_cast<int>(est);
}

}  // namespace uma
}  // namespace spark_tp
