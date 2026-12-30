// SPDX-License-Identifier: Apache-2.0
// Zero-copy UMA transports for N = 2, 3, 4:
//   - LocalMeshTransport: in-process multi-rank shared mapped-buffer mesh for
//     single-node GB10 kernel, ring-wrap, CUDA Graph, and 0-ULP verification.
//   - RdmaMeshTransport: multi-node libibverbs RC mesh supporting dual-rail N=2,
//     1-hop simultaneous dual-port N=3 switchless triangle, and N=4 full-mesh.
#pragma once

#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ibverbs_abi.h"
#include "uma_rdma_kernels.cuh"

namespace spark_tp {
namespace uma {

inline void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

inline void pin_thread_to_core(int cpu_core) {
  if (cpu_core < 0) return;
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  CPU_SET(cpu_core, &cpuset);
  pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

inline void idle_sleep_50us() {
  struct timespec ts {};
  ts.tv_nsec = 50000;
  nanosleep(&ts, nullptr);
}

inline uint64_t monotonic_ns() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

struct MappedRegion {
  void* host = nullptr;
  void* dev = nullptr;
  size_t bytes = 0;

  MappedRegion() = default;
  explicit MappedRegion(size_t n) : bytes(n) {
    check_cuda(cudaHostAlloc(&host, n, cudaHostAllocMapped), "cudaHostAllocMapped");
    std::memset(host, 0, n);
    check_cuda(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer");
  }
  ~MappedRegion() {
    if (host) cudaFreeHost(host);
  }
  MappedRegion(const MappedRegion&) = delete;
  MappedRegion& operator=(const MappedRegion&) = delete;
};

struct PeerEndpointMeta {
  int rank = 0;
  int peer_rank = 0;
  std::string hca_name;
  int port_num = 1;
  uint32_t qpn = 0;
  uint16_t lid = 0;
  uint32_t rkey = 0;
  uint64_t remote_recv_addr = 0;
  uint8_t gid[16] = {};
  uint32_t psn = 0;
};

// In-process N-rank UMA mesh sharing cudaHostAllocMapped buffers (single-node verification).
class LocalMeshTransport {
 public:
  LocalMeshTransport(int world_size, size_t slot_bytes)
      : world_size_(world_size), slot_bytes_(slot_bytes) {
    if (world_size < 2 || world_size > kMaxWorldSize) {
      throw std::invalid_argument("world_size must be in [2, 4]");
    }
    if (slot_bytes == 0 || (slot_bytes % 64) != 0) {
      throw std::invalid_argument("slot_bytes must be positive and 64-byte aligned");
    }
    ranks_.reserve(world_size_);
    for (int r = 0; r < world_size_; ++r) {
      auto st = std::make_unique<RankState>();
      st->ctl_mem = std::make_unique<MappedRegion>(sizeof(UmaControlBlock));
      st->send_mem = std::make_unique<MappedRegion>(kNumSlots * slot_bytes_);
      st->recv_mem =
          std::make_unique<MappedRegion>(kNumSlots * static_cast<size_t>(world_size_) * slot_bytes_);
      st->ctl_host = static_cast<UmaControlBlock*>(st->ctl_mem->host);
      st->ctl_dev = static_cast<UmaControlBlock*>(st->ctl_mem->dev);
      st->send_host = static_cast<uint8_t*>(st->send_mem->host);
      st->send_dev = static_cast<uint8_t*>(st->send_mem->dev);
      st->recv_host = static_cast<uint8_t*>(st->recv_mem->host);
      st->recv_dev = static_cast<uint8_t*>(st->recv_mem->dev);
      for (int s = 0; s < kNumSlots; ++s) {
        st->slot_arrived[s].store(0, std::memory_order_relaxed);
      }
      ranks_.push_back(std::move(st));
    }
    for (int r = 0; r < world_size_; ++r) {
      ranks_[r]->proxy = std::thread([this, r]() { proxy_loop(r); });
    }
  }

  ~LocalMeshTransport() { destroy(); }

  void destroy() {
    bool expected = false;
    if (!stop_.compare_exchange_strong(expected, true)) return;
    for (auto& st : ranks_) {
      if (st->proxy.joinable()) st->proxy.join();
    }
  }

  int world_size() const { return world_size_; }
  size_t slot_bytes() const { return slot_bytes_; }

  UmaControlBlock* ctl_dev(int rank) const { return ranks_[rank]->ctl_dev; }
  uint8_t* send_dev(int rank) const { return ranks_[rank]->send_dev; }
  uint8_t* recv_dev(int rank) const { return ranks_[rank]->recv_dev; }

 private:
  struct RankState {
    std::unique_ptr<MappedRegion> ctl_mem;
    std::unique_ptr<MappedRegion> send_mem;
    std::unique_ptr<MappedRegion> recv_mem;
    UmaControlBlock* ctl_host = nullptr;
    UmaControlBlock* ctl_dev = nullptr;
    uint8_t* send_host = nullptr;
    uint8_t* send_dev = nullptr;
    uint8_t* recv_host = nullptr;
    uint8_t* recv_dev = nullptr;
    std::atomic<uint32_t> slot_arrived[kNumSlots];
    std::thread proxy;
  };

  void proxy_loop(int self) {
    auto& me = *ranks_[self];
    uint64_t next_seq = 1;
    uint64_t idle_start_ns = monotonic_ns();
    constexpr uint64_t kSpinBudgetNs = 50000000ull;  // 50 ms active spin

    while (!stop_.load(std::memory_order_relaxed)) {
      uint64_t db = __atomic_load_n(&me.ctl_host->gpu_doorbell_seq, __ATOMIC_ACQUIRE);
      if (db >= next_seq) {
        idle_start_ns = monotonic_ns();
        const uint64_t slot = (next_seq - 1) & kSlotMask;
        const uint32_t op = me.ctl_host->gpu_doorbell_op;
        const uint64_t nbytes = me.ctl_host->gpu_doorbell_nbytes;
        const bool rs_sharded =
            (op == kOpReduceScatter) && ((nbytes % static_cast<uint64_t>(world_size_)) == 0u);
        const uint64_t xfer_bytes =
            rs_sharded ? (nbytes / static_cast<uint64_t>(world_size_)) : nbytes;
        const uint8_t* src = me.send_host + slot * slot_bytes_;

        // Push our payload (or only the peer's shard for ReduceScatter), guarding ring wrap.
        for (int p = 0; p < world_size_; ++p) {
          if (p == self) continue;
          auto& peer = *ranks_[p];
          while (!stop_.load(std::memory_order_relaxed)) {
            uint64_t pdone =
                __atomic_load_n(&peer.ctl_host->gpu_done_seq, __ATOMIC_ACQUIRE);
            if (pdone + static_cast<uint64_t>(kNumSlots) > next_seq) break;
          }
          if (stop_.load(std::memory_order_relaxed)) return;
          const uint64_t off = rs_sharded ? (static_cast<uint64_t>(p) * xfer_bytes) : 0u;
          uint8_t* dst = peer.recv_host +
                         slot * (static_cast<size_t>(world_size_) * slot_bytes_) +
                         static_cast<size_t>(self) * slot_bytes_ + off;
          std::memcpy(dst, src + off, xfer_bytes);
          peer.slot_arrived[slot].fetch_add(1u, std::memory_order_release);
        }

        // Wait until all N-1 peers have written their chunk into our recv slot.
        const uint32_t need = static_cast<uint32_t>(world_size_ - 1);
        while (!stop_.load(std::memory_order_relaxed)) {
          if (me.slot_arrived[slot].load(std::memory_order_acquire) >= need) break;
        }
        if (stop_.load(std::memory_order_relaxed)) return;
        me.slot_arrived[slot].fetch_sub(need, std::memory_order_acq_rel);

        __atomic_store_n(&me.ctl_host->proxy_done_seq, next_seq, __ATOMIC_RELEASE);
        ++next_seq;
      } else {
        if (monotonic_ns() - idle_start_ns > kSpinBudgetNs) {
          idle_sleep_50us();
        }
      }
    }
  }

  int world_size_;
  size_t slot_bytes_;
  std::atomic<bool> stop_{false};
  std::vector<std::unique_ptr<RankState>> ranks_;
};

// Real libibverbs full-mesh UMA transport (dual-rail N=2, 1-hop dual-port N=3, N=4).
class RdmaMeshTransport {
 public:
  RdmaMeshTransport(int rank, int world_size, size_t slot_bytes,
                    const std::vector<std::string>& peer_hcas, int gid_index, int cpu_core)
      : rank_(rank),
        world_size_(world_size),
        slot_bytes_(slot_bytes),
        gid_index_(gid_index),
        cpu_core_(cpu_core) {
    auto& lib = ibv::LibIbverbs::instance();
    if (!lib.loaded()) {
      throw std::runtime_error("libibverbs.so.1 unavailable via dlopen()");
    }
    if (world_size < 2 || world_size > kMaxWorldSize) {
      throw std::invalid_argument("world_size must be in [2, 4]");
    }
    if (rank < 0 || rank >= world_size) {
      throw std::invalid_argument("rank out of range");
    }
    if (static_cast<int>(peer_hcas.size()) < world_size - 1) {
      throw std::invalid_argument("peer_hcas must specify one HCA per peer");
    }
    if (slot_bytes == 0 || (slot_bytes % 64) != 0) {
      throw std::invalid_argument("slot_bytes must be positive and 64-byte aligned");
    }

    ctl_mem_ = std::make_unique<MappedRegion>(sizeof(UmaControlBlock));
    send_mem_ = std::make_unique<MappedRegion>(kNumSlots * slot_bytes_);
    recv_mem_ =
        std::make_unique<MappedRegion>(kNumSlots * static_cast<size_t>(world_size_) * slot_bytes_);
    ctl_host_ = static_cast<UmaControlBlock*>(ctl_mem_->host);
    ctl_dev_ = static_cast<UmaControlBlock*>(ctl_mem_->dev);
    send_host_ = static_cast<uint8_t*>(send_mem_->host);
    send_dev_ = static_cast<uint8_t*>(send_mem_->dev);
    recv_host_ = static_cast<uint8_t*>(recv_mem_->host);
    recv_dev_ = static_cast<uint8_t*>(recv_mem_->dev);

    int num_devs = 0;
    ibv::SparkIbvDevice** dev_list = lib.get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) {
      if (dev_list) lib.free_device_list(dev_list);
      throw std::runtime_error("No RDMA HCAs discovered");
    }

    auto open_hca = [&](const std::string& wanted) -> ibv::SparkIbvContext* {
      for (int i = 0; i < num_devs; ++i) {
        const char* nm = lib.get_device_name(dev_list[i]);
        if (nm && wanted == nm) {
          return lib.open_device(dev_list[i]);
        }
      }
      return nullptr;
    };

    try {
      int peer_idx = 0;
      for (int p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        PeerLink link;
        link.peer_rank = p;
        link.hca_name = peer_hcas[peer_idx++];
        link.ctx = open_hca(link.hca_name);
        if (!link.ctx) {
          throw std::runtime_error("Failed to open HCA: " + link.hca_name);
        }
        ibv::SparkIbvPortAttr pattr{};
        if (lib.query_port(link.ctx, 1, &pattr) != 0) {
          throw std::runtime_error("query_port failed on " + link.hca_name);
        }
        link.lid = pattr.lid;
        link.active_mtu = pattr.active_mtu > 0 ? pattr.active_mtu : ibv::kMtu4096;
        if (gid_index_ >= 0 && gid_index_ < pattr.gid_tbl_len) {
          lib.query_gid(link.ctx, 1, gid_index_, link.local_gid);
        }
        link.pd = lib.alloc_pd(link.ctx);
        if (!link.pd) throw std::runtime_error("alloc_pd failed on " + link.hca_name);

        int flags = ibv::kAccessLocalWrite | ibv::kAccessRemoteWrite | ibv::kAccessRelaxedOrdering;
        link.send_mr = lib.reg_mr(link.pd, send_host_, send_mem_->bytes, flags);
        if (!link.send_mr) {
          flags = ibv::kAccessLocalWrite | ibv::kAccessRemoteWrite;
          link.send_mr = lib.reg_mr(link.pd, send_host_, send_mem_->bytes, flags);
          link.relaxed_ordering = false;
        } else {
          link.relaxed_ordering = true;
        }
        if (!link.send_mr) throw std::runtime_error("reg_mr(send) failed on " + link.hca_name);
        link.recv_mr = lib.reg_mr(link.pd, recv_host_, recv_mem_->bytes, flags);
        if (!link.recv_mr) throw std::runtime_error("reg_mr(recv) failed on " + link.hca_name);

        link.cq = lib.create_cq(link.ctx, 128, nullptr, nullptr, 0);
        if (!link.cq) throw std::runtime_error("create_cq failed on " + link.hca_name);

        ibv::SparkIbvQpInitAttr qinit{};
        qinit.send_cq = link.cq;
        qinit.recv_cq = link.cq;
        qinit.qp_type = ibv::kQptRc;
        qinit.cap.max_send_wr = 64;
        qinit.cap.max_recv_wr = 64;
        qinit.cap.max_send_sge = 1;
        qinit.cap.max_recv_sge = 1;
        qinit.cap.max_inline_data = 256;
        link.qp = lib.create_qp(link.pd, &qinit);
        if (!link.qp) throw std::runtime_error("create_qp failed on " + link.hca_name);
        link.max_inline = qinit.cap.max_inline_data;

        ibv::SparkIbvQpAttr attr{};
        attr.qp_state = ibv::kQpsInit;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = ibv::kAccessLocalWrite | ibv::kAccessRemoteWrite;
        int mask = ibv::kQpState | ibv::kQpPkeyIndex | ibv::kQpPort | ibv::kQpAccessFlags;
        if (lib.modify_qp(link.qp, &attr, mask) != 0) {
          throw std::runtime_error("modify_qp(INIT) failed on " + link.hca_name);
        }
        link.psn = static_cast<uint32_t>((rank_ * 10007 + p * 313 + 17) & 0xffffffu);
        links_.push_back(link);
      }
      lib.free_device_list(dev_list);
    } catch (...) {
      lib.free_device_list(dev_list);
      cleanup_rdma();
      throw;
    }
  }

  ~RdmaMeshTransport() { destroy(); }

  std::vector<PeerEndpointMeta> local_metadata() const {
    std::vector<PeerEndpointMeta> out;
    out.reserve(links_.size());
    for (const auto& l : links_) {
      PeerEndpointMeta m;
      m.rank = rank_;
      m.peer_rank = l.peer_rank;
      m.hca_name = l.hca_name;
      m.port_num = 1;
      m.qpn = l.qp->qp_num;
      m.lid = l.lid;
      m.rkey = l.recv_mr->rkey;
      m.remote_recv_addr = reinterpret_cast<uint64_t>(recv_host_);
      std::memcpy(m.gid, l.local_gid, 16);
      m.psn = l.psn;
      out.push_back(m);
    }
    return out;
  }

  void connect(const std::vector<PeerEndpointMeta>& remote_metas) {
    auto& lib = ibv::LibIbverbs::instance();
    for (auto& l : links_) {
      const PeerEndpointMeta* match = nullptr;
      for (const auto& m : remote_metas) {
        if (m.rank == l.peer_rank && m.peer_rank == rank_) {
          match = &m;
          break;
        }
      }
      if (!match) {
        throw std::runtime_error("Missing peer metadata for rank " +
                                 std::to_string(l.peer_rank));
      }
      l.remote_rkey = match->rkey;
      l.remote_recv_addr = match->remote_recv_addr;

      ibv::SparkIbvQpAttr attr{};
      attr.qp_state = ibv::kQpsRtr;
      attr.path_mtu = l.active_mtu;
      attr.dest_qp_num = match->qpn;
      attr.rq_psn = match->psn;
      attr.max_dest_rd_atomic = 1;
      attr.min_rnr_timer = 12;
      attr.ah_attr.port_num = 1;
      attr.ah_attr.dlid = match->lid;
      attr.ah_attr.is_global = 1;
      attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index_ >= 0 ? gid_index_ : 0);
      attr.ah_attr.grh.hop_limit = 64;
      std::memcpy(attr.ah_attr.grh.dgid, match->gid, 16);

      int rtr_mask = ibv::kQpState | ibv::kQpAv | ibv::kQpPathMtu | ibv::kQpDestQpn |
                     ibv::kQpRqPsn | ibv::kQpMaxDestRdAtomic | ibv::kQpMinRnrTimer;
      if (lib.modify_qp(l.qp, &attr, rtr_mask) != 0) {
        throw std::runtime_error("modify_qp(RTR) failed for peer " +
                                 std::to_string(l.peer_rank));
      }

      ibv::SparkIbvQpAttr rts{};
      rts.qp_state = ibv::kQpsRts;
      rts.timeout = 14;
      rts.retry_cnt = 7;
      rts.rnr_retry = 7;
      rts.sq_psn = l.psn;
      rts.max_rd_atomic = 1;
      int rts_mask = ibv::kQpState | ibv::kQpTimeout | ibv::kQpRetryCnt | ibv::kQpRnrRetry |
                     ibv::kQpSqPsn | ibv::kQpMaxQpRdAtomic;
      if (lib.modify_qp(l.qp, &rts, rts_mask) != 0) {
        throw std::runtime_error("modify_qp(RTS) failed for peer " +
                                 std::to_string(l.peer_rank));
      }

      // Pre-post receive WRs to consume RDMA_WRITE_WITH_IMM completions.
      for (int i = 0; i < 32; ++i) {
        post_empty_recv(l);
      }
    }
    connected_ = true;
    proxy_ = std::thread([this]() { proxy_loop(); });
  }

  void destroy() {
    bool expected = false;
    if (!stop_.compare_exchange_strong(expected, true)) return;
    if (proxy_.joinable()) proxy_.join();
    cleanup_rdma();
  }

  int rank() const { return rank_; }
  int world_size() const { return world_size_; }
  size_t slot_bytes() const { return slot_bytes_; }
  UmaControlBlock* ctl_dev() const { return ctl_dev_; }
  uint8_t* send_dev() const { return send_dev_; }
  uint8_t* recv_dev() const { return recv_dev_; }

 private:
  struct PeerLink {
    int peer_rank = -1;
    std::string hca_name;
    ibv::SparkIbvContext* ctx = nullptr;
    ibv::SparkIbvPd* pd = nullptr;
    ibv::SparkIbvMr* send_mr = nullptr;
    ibv::SparkIbvMr* recv_mr = nullptr;
    ibv::SparkIbvCq* cq = nullptr;
    ibv::SparkIbvQp* qp = nullptr;
    uint16_t lid = 0;
    int active_mtu = ibv::kMtu4096;
    uint8_t local_gid[16] = {};
    uint32_t psn = 0;
    uint32_t max_inline = 256;
    uint32_t remote_rkey = 0;
    uint64_t remote_recv_addr = 0;
    int send_inflight = 0;
    int send_unsignaled = 0;
    bool relaxed_ordering = false;
  };

  static constexpr int kSignalInterval = 16;
  static constexpr int kSendQueueDepth = 32;
  // Force a CQE before the stall cap. Signaling at >= 16 made every later WR signaled.
  static constexpr int kSignalNearFull = kSendQueueDepth - 4;

  bool drain_cq(PeerLink& l, uint32_t* slot_arrived, int max_poll = 8) {
    ibv::SparkIbvWc wcs[8];
    if (max_poll > 8) max_poll = 8;
    int n = ibv::LibIbverbs::poll_cq(l.cq, max_poll, wcs, l.ctx);
    for (int i = 0; i < n; ++i) {
      if (wcs[i].status != ibv::kWcSuccess) {
        std::fprintf(stderr,
                     "[uma_rdma] WC error rank=%d peer=%d status=%d vendor_err=0x%x opcode=%d\n",
                     rank_, l.peer_rank, wcs[i].status, wcs[i].vendor_err, wcs[i].opcode);
        error_msg_ = "RDMA WC error status=" + std::to_string(wcs[i].status) +
                     " peer=" + std::to_string(l.peer_rank);
        error_.store(true, std::memory_order_release);
        continue;
      }
      if (wcs[i].opcode == ibv::kWcRdmaWrite) {
        int batch = static_cast<int>(wcs[i].wr_id >> 16);
        if (batch <= 0) batch = 1;
        l.send_inflight = (l.send_inflight >= batch) ? (l.send_inflight - batch) : 0;
      } else if (wcs[i].opcode == ibv::kWcRecvRdmaWithImm) {
        uint32_t imm = __builtin_bswap32(wcs[i].imm_data);
        uint32_t s = (imm >> 4) & kSlotMask;
        slot_arrived[s] += 1u;
        post_empty_recv(l);
      }
    }
    return n > 0;
  }

  void post_empty_recv(PeerLink& l) {
    ibv::SparkIbvRecvWr rwr{};
    rwr.wr_id = static_cast<uint64_t>(l.peer_rank);
    rwr.num_sge = 0;
    ibv::SparkIbvRecvWr* bad = nullptr;
    ibv::LibIbverbs::post_recv(l.qp, &rwr, &bad);
  }

  void post_write_imm(PeerLink& l, uint64_t slot, uint32_t op, uint64_t nbytes,
                      uint32_t* slot_arrived) {
    while (!stop_.load(std::memory_order_relaxed) &&
           !error_.load(std::memory_order_acquire) &&
           l.send_inflight >= kSendQueueDepth) {
      drain_cq(l, slot_arrived);
    }
    if (error_.load(std::memory_order_acquire)) return;

    const bool rs_sharded =
        (op == kOpReduceScatter) && ((nbytes % static_cast<uint64_t>(world_size_)) == 0u);
    const uint64_t xfer_bytes =
        rs_sharded ? (nbytes / static_cast<uint64_t>(world_size_)) : nbytes;
    const uint64_t off = rs_sharded ? (static_cast<uint64_t>(l.peer_rank) * xfer_bytes) : 0u;

    ibv::SparkIbvSge sge{};
    sge.addr = reinterpret_cast<uint64_t>(send_host_ + slot * slot_bytes_ + off);
    sge.length = static_cast<uint32_t>(xfer_bytes);
    sge.lkey = l.send_mr->lkey;

    ibv::SparkIbvSendWr wr{};
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = ibv::kWrRdmaWriteWithImm;
    wr.send_flags = 0;
    if (xfer_bytes <= l.max_inline) wr.send_flags |= ibv::kSendInline;
    // One CQE per kSignalInterval WRs. Also signal near the send-queue cap so
    // drain_cq can move inflight before post_write_imm stalls.
    const bool do_signal =
        ((l.send_unsignaled + 1) >= kSignalInterval) || (l.send_inflight >= kSignalNearFull);
    if (do_signal) {
      const int batch_cnt = l.send_unsignaled + 1;
      wr.send_flags |= ibv::kSendSignaled;
      // wr_id[31:16] is the batch count drain_cq subtracts from send_inflight.
      wr.wr_id = (static_cast<uint64_t>(batch_cnt) << 16) | (slot << 4) |
                 static_cast<uint64_t>(l.peer_rank);
      l.send_unsignaled = 0;
    } else {
      wr.wr_id = (slot << 4) | static_cast<uint64_t>(l.peer_rank);
      ++l.send_unsignaled;
    }
    // imm_data encodes (slot << 4) | src_rank in network byte order.
    uint32_t imm = static_cast<uint32_t>((slot << 4) | (rank_ & 0xf));
    wr.imm_data = __builtin_bswap32(imm);
    wr.rdma.remote_addr =
        l.remote_recv_addr +
        slot * (static_cast<uint64_t>(world_size_) * slot_bytes_) +
        static_cast<uint64_t>(rank_) * slot_bytes_ + off;
    wr.rdma.rkey = l.remote_rkey;

    ibv::SparkIbvSendWr* bad = nullptr;
    if (ibv::LibIbverbs::post_send(l.qp, &wr, &bad) != 0) {
      error_msg_ = "ibv_post_send failed for peer " + std::to_string(l.peer_rank);
      error_.store(true, std::memory_order_release);
      return;
    }
    ++l.send_inflight;
  }

  void proxy_loop() {
    pin_thread_to_core(cpu_core_);
    uint64_t next_seq = 1;
    uint64_t idle_start_ns = monotonic_ns();
    constexpr uint64_t kSpinBudgetNs = 50000000ull;
    uint32_t slot_arrived[kNumSlots] = {};
    const uint32_t need = static_cast<uint32_t>(links_.size());

    while (!stop_.load(std::memory_order_relaxed)) {
      bool active = false;
      // Poll the GPU doorbell first so peer writes fire immediately with minimal latency.
      uint64_t db = __atomic_load_n(&ctl_host_->gpu_doorbell_seq, __ATOMIC_ACQUIRE);
      if (db >= next_seq) {
        active = true;
        if (error_.load(std::memory_order_acquire)) {
          // Wake GPU immediately so a transport failure never hangs the stream.
          __atomic_store_n(&ctl_host_->proxy_done_seq, next_seq, __ATOMIC_RELEASE);
          ++next_seq;
          continue;
        }
        const uint64_t slot = (next_seq - 1) & kSlotMask;
        const uint32_t op = ctl_host_->gpu_doorbell_op;
        const uint64_t nbytes = ctl_host_->gpu_doorbell_nbytes;
        // Post all 1-hop writes back-to-back across distinct HCAs/ports.
        for (auto& l : links_) {
          post_write_imm(l, slot, op, nbytes, slot_arrived);
        }
        // Wait for all N-1 peer writes into this slot (or error/stop).
        while (!stop_.load(std::memory_order_relaxed) &&
               !error_.load(std::memory_order_acquire) &&
               slot_arrived[slot] < need) {
          for (auto& l : links_) {
            drain_cq(l, slot_arrived);
          }
        }
        if (stop_.load(std::memory_order_relaxed)) return;
        if (slot_arrived[slot] >= need) slot_arrived[slot] -= need;
        __atomic_store_n(&ctl_host_->proxy_done_seq, next_seq, __ATOMIC_RELEASE);
        ++next_seq;
      }

      for (auto& l : links_) {
        if (drain_cq(l, slot_arrived)) active = true;
      }

      if (active) {
        idle_start_ns = monotonic_ns();
      } else if (monotonic_ns() - idle_start_ns > kSpinBudgetNs) {
        idle_sleep_50us();
      }
    }
  }

  void cleanup_rdma() {
    auto& lib = ibv::LibIbverbs::instance();
    if (!lib.loaded()) return;
    for (auto& l : links_) {
      if (l.qp) lib.destroy_qp(l.qp);
      if (l.cq) lib.destroy_cq(l.cq);
      if (l.recv_mr) lib.dereg_mr(l.recv_mr);
      if (l.send_mr) lib.dereg_mr(l.send_mr);
      if (l.pd) lib.dealloc_pd(l.pd);
      if (l.ctx) lib.close_device(l.ctx);
      l = PeerLink{};
    }
    links_.clear();
  }

  int rank_;
  int world_size_;
  size_t slot_bytes_;
  int gid_index_;
  int cpu_core_;
  bool connected_ = false;
  std::atomic<bool> stop_{false};
  std::atomic<bool> error_{false};
  std::string error_msg_;

  std::unique_ptr<MappedRegion> ctl_mem_;
  std::unique_ptr<MappedRegion> send_mem_;
  std::unique_ptr<MappedRegion> recv_mem_;
  UmaControlBlock* ctl_host_ = nullptr;
  UmaControlBlock* ctl_dev_ = nullptr;
  uint8_t* send_host_ = nullptr;
  uint8_t* send_dev_ = nullptr;
  uint8_t* recv_host_ = nullptr;
  uint8_t* recv_dev_ = nullptr;

  std::vector<PeerLink> links_;
  std::thread proxy_;
};

}  // namespace uma
}  // namespace spark_tp
