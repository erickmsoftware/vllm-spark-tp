// SPDX-License-Identifier: Apache-2.0
// Clean-room LP64 rdma-core (libibverbs.so.1) ABI shim loaded via dlopen().
// Zero compile-time dependency on libibverbs-dev / rdma-core headers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace spark_tp {
namespace ibv {

// Enum & bitmask constants verified against Linux LP64 rdma-core headers.
static constexpr int kPortActive = 4;
static constexpr int kLinkLayerEthernet = 2;
static constexpr int kQptRc = 2;
static constexpr int kQpsInit = 1;
static constexpr int kQpsRtr = 2;
static constexpr int kQpsRts = 3;
static constexpr int kMtu4096 = 5;

static constexpr int kWrRdmaWriteWithImm = 1;
static constexpr int kSendSignaled = 2;
static constexpr int kSendInline = 8;

static constexpr int kAccessLocalWrite = 1;
static constexpr int kAccessRemoteWrite = 2;
static constexpr int kAccessRemoteRead = 4;
static constexpr int kAccessRelaxedOrdering = 1048576;

static constexpr int kWcSuccess = 0;
static constexpr int kWcRdmaWrite = 1;
static constexpr int kWcRecvRdmaWithImm = 129;

static constexpr int kQpState = 1;
static constexpr int kQpAccessFlags = 8;
static constexpr int kQpPkeyIndex = 16;
static constexpr int kQpPort = 32;
static constexpr int kQpAv = 128;
static constexpr int kQpPathMtu = 256;
static constexpr int kQpTimeout = 512;
static constexpr int kQpRetryCnt = 1024;
static constexpr int kQpRnrRetry = 2048;
static constexpr int kQpRqPsn = 4096;
static constexpr int kQpMaxQpRdAtomic = 8192;
static constexpr int kQpMinRnrTimer = 32768;
static constexpr int kQpSqPsn = 65536;
static constexpr int kQpMaxDestRdAtomic = 131072;
static constexpr int kQpDestQpn = 1048576;

struct SparkIbvDevice {
  uint8_t pad0[24];
  char name[64];
  uint8_t pad1[16];
};

struct SparkIbvPd;
struct SparkIbvCq;
struct SparkIbvSrq;

struct SparkIbvMr {
  void* context;
  void* pd;
  void* addr;
  size_t length;
  uint32_t handle;
  uint32_t lkey;
  uint32_t rkey;
  uint32_t pad;
};
static_assert(sizeof(SparkIbvMr) == 48, "ibv_mr size mismatch");
static_assert(offsetof(SparkIbvMr, lkey) == 36, "ibv_mr.lkey offset mismatch");
static_assert(offsetof(SparkIbvMr, rkey) == 40, "ibv_mr.rkey offset mismatch");

struct SparkIbvDeviceAttr {
  alignas(8) uint8_t raw[232];
};
static_assert(sizeof(SparkIbvDeviceAttr) == 232, "ibv_device_attr size mismatch");

struct SparkIbvPortAttr {
  int state;
  int max_mtu;
  int active_mtu;
  int gid_tbl_len;
  uint32_t port_cap_flags;
  uint32_t max_msg_sz;
  uint32_t bad_pkey_cntr;
  uint32_t qkey_viol_cntr;
  uint16_t pkey_tbl_len;
  uint16_t lid;
  uint16_t sm_lid;
  uint8_t lmc;
  uint8_t max_vl_num;
  uint8_t sm_sl;
  uint8_t subnet_timeout;
  uint8_t init_type_reply;
  uint8_t active_width;
  uint8_t active_speed;
  uint8_t phys_state;
  uint8_t link_layer;
  uint8_t flags;
  uint16_t port_cap_flags2;
  uint8_t pad[6];
};
static_assert(sizeof(SparkIbvPortAttr) == 56, "ibv_port_attr size mismatch");
static_assert(offsetof(SparkIbvPortAttr, state) == 0, "ibv_port_attr.state mismatch");
static_assert(offsetof(SparkIbvPortAttr, active_mtu) == 8, "ibv_port_attr.active_mtu mismatch");
static_assert(offsetof(SparkIbvPortAttr, lid) == 34, "ibv_port_attr.lid mismatch");
static_assert(offsetof(SparkIbvPortAttr, link_layer) == 46, "ibv_port_attr.link_layer mismatch");

struct SparkIbvQpCap {
  uint32_t max_send_wr;
  uint32_t max_recv_wr;
  uint32_t max_send_sge;
  uint32_t max_recv_sge;
  uint32_t max_inline_data;
};
static_assert(sizeof(SparkIbvQpCap) == 20, "ibv_qp_cap size mismatch");
static_assert(offsetof(SparkIbvQpCap, max_inline_data) == 16, "max_inline_data mismatch");

struct SparkIbvQpInitAttr {
  void* qp_context;
  SparkIbvCq* send_cq;
  SparkIbvCq* recv_cq;
  SparkIbvSrq* srq;
  SparkIbvQpCap cap;
  int qp_type;
  int sq_sig_all;
  uint32_t pad;
};
static_assert(sizeof(SparkIbvQpInitAttr) == 64, "ibv_qp_init_attr size mismatch");
static_assert(offsetof(SparkIbvQpInitAttr, send_cq) == 8, "send_cq offset mismatch");
static_assert(offsetof(SparkIbvQpInitAttr, recv_cq) == 16, "recv_cq offset mismatch");
static_assert(offsetof(SparkIbvQpInitAttr, cap) == 32, "cap offset mismatch");
static_assert(offsetof(SparkIbvQpInitAttr, qp_type) == 52, "qp_type offset mismatch");
static_assert(offsetof(SparkIbvQpInitAttr, sq_sig_all) == 56, "sq_sig_all offset mismatch");

struct SparkIbvGlobalRoute {
  uint8_t dgid[16];
  uint32_t flow_label;
  uint8_t sgid_index;
  uint8_t hop_limit;
  uint8_t traffic_class;
  uint8_t pad;
};
static_assert(sizeof(SparkIbvGlobalRoute) == 24, "ibv_global_route size mismatch");
static_assert(offsetof(SparkIbvGlobalRoute, sgid_index) == 20, "sgid_index mismatch");
static_assert(offsetof(SparkIbvGlobalRoute, hop_limit) == 21, "hop_limit mismatch");

struct SparkIbvAhAttr {
  SparkIbvGlobalRoute grh;
  uint16_t dlid;
  uint8_t sl;
  uint8_t src_path_bits;
  uint8_t static_rate;
  uint8_t is_global;
  uint8_t port_num;
  uint8_t pad;
};
static_assert(sizeof(SparkIbvAhAttr) == 32, "ibv_ah_attr size mismatch");
static_assert(offsetof(SparkIbvAhAttr, dlid) == 24, "ah_attr.dlid mismatch");
static_assert(offsetof(SparkIbvAhAttr, is_global) == 29, "ah_attr.is_global mismatch");
static_assert(offsetof(SparkIbvAhAttr, port_num) == 30, "ah_attr.port_num mismatch");

struct SparkIbvQpAttr {
  int qp_state;
  int cur_qp_state;
  int path_mtu;
  int path_mig_state;
  uint32_t qkey;
  uint32_t rq_psn;
  uint32_t sq_psn;
  uint32_t dest_qp_num;
  int qp_access_flags;
  SparkIbvQpCap cap;
  SparkIbvAhAttr ah_attr;
  SparkIbvAhAttr alt_ah_attr;
  uint16_t pkey_index;
  uint16_t alt_pkey_index;
  uint8_t en_sqd_async_notify;
  uint8_t sq_draining;
  uint8_t max_rd_atomic;
  uint8_t max_dest_rd_atomic;
  uint8_t min_rnr_timer;
  uint8_t port_num;
  uint8_t timeout;
  uint8_t retry_cnt;
  uint8_t rnr_retry;
  uint8_t alt_port_num;
  uint8_t alt_timeout;
  uint8_t pad[5];
  uint32_t rate_limit;
};
static_assert(sizeof(SparkIbvQpAttr) == 144, "ibv_qp_attr size mismatch");
static_assert(offsetof(SparkIbvQpAttr, qp_state) == 0, "qp_state mismatch");
static_assert(offsetof(SparkIbvQpAttr, path_mtu) == 8, "path_mtu mismatch");
static_assert(offsetof(SparkIbvQpAttr, qkey) == 16, "qkey mismatch");
static_assert(offsetof(SparkIbvQpAttr, rq_psn) == 20, "rq_psn mismatch");
static_assert(offsetof(SparkIbvQpAttr, sq_psn) == 24, "sq_psn mismatch");
static_assert(offsetof(SparkIbvQpAttr, dest_qp_num) == 28, "dest_qp_num mismatch");
static_assert(offsetof(SparkIbvQpAttr, qp_access_flags) == 32, "qp_access_flags mismatch");
static_assert(offsetof(SparkIbvQpAttr, ah_attr) == 56, "ah_attr mismatch");
static_assert(offsetof(SparkIbvQpAttr, pkey_index) == 120, "pkey_index mismatch");
static_assert(offsetof(SparkIbvQpAttr, max_rd_atomic) == 126, "max_rd_atomic mismatch");
static_assert(offsetof(SparkIbvQpAttr, max_dest_rd_atomic) == 127, "max_dest_rd_atomic mismatch");
static_assert(offsetof(SparkIbvQpAttr, min_rnr_timer) == 128, "min_rnr_timer mismatch");
static_assert(offsetof(SparkIbvQpAttr, port_num) == 129, "port_num mismatch");
static_assert(offsetof(SparkIbvQpAttr, timeout) == 130, "timeout mismatch");
static_assert(offsetof(SparkIbvQpAttr, retry_cnt) == 131, "retry_cnt mismatch");
static_assert(offsetof(SparkIbvQpAttr, rnr_retry) == 132, "rnr_retry mismatch");

struct SparkIbvQp {
  void* context;
  void* qp_context;
  SparkIbvPd* pd;
  SparkIbvCq* send_cq;
  SparkIbvCq* recv_cq;
  SparkIbvSrq* srq;
  uint32_t handle;
  uint32_t qp_num;
};
static_assert(offsetof(SparkIbvQp, qp_num) == 52, "ibv_qp.qp_num mismatch");

struct SparkIbvSge {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};
static_assert(sizeof(SparkIbvSge) == 16, "ibv_sge size mismatch");

struct SparkIbvSendWr {
  uint64_t wr_id;
  SparkIbvSendWr* next;
  SparkIbvSge* sg_list;
  int num_sge;
  int opcode;
  unsigned int send_flags;
  uint32_t imm_data;
  struct {
    uint64_t remote_addr;
    uint32_t rkey;
    uint32_t pad;
  } rdma;
  uint8_t tail[72];
};
static_assert(sizeof(SparkIbvSendWr) == 128, "ibv_send_wr size mismatch");
static_assert(offsetof(SparkIbvSendWr, sg_list) == 16, "send_wr.sg_list mismatch");
static_assert(offsetof(SparkIbvSendWr, opcode) == 28, "send_wr.opcode mismatch");
static_assert(offsetof(SparkIbvSendWr, send_flags) == 32, "send_wr.send_flags mismatch");
static_assert(offsetof(SparkIbvSendWr, imm_data) == 36, "send_wr.imm_data mismatch");
static_assert(offsetof(SparkIbvSendWr, rdma) == 40, "send_wr.rdma mismatch");

struct SparkIbvRecvWr {
  uint64_t wr_id;
  SparkIbvRecvWr* next;
  SparkIbvSge* sg_list;
  int num_sge;
  uint32_t pad;
};
static_assert(sizeof(SparkIbvRecvWr) == 32, "ibv_recv_wr size mismatch");

struct SparkIbvWc {
  uint64_t wr_id;
  int status;
  int opcode;
  uint32_t vendor_err;
  uint32_t byte_len;
  uint32_t imm_data;
  uint32_t qp_num;
  uint32_t src_qp;
  unsigned int wc_flags;
  uint16_t pkey_index;
  uint16_t slid;
  uint8_t sl;
  uint8_t dlid_path_bits;
  uint8_t pad[2];
};
static_assert(sizeof(SparkIbvWc) == 48, "ibv_wc size mismatch");
static_assert(offsetof(SparkIbvWc, status) == 8, "ibv_wc.status mismatch");
static_assert(offsetof(SparkIbvWc, opcode) == 12, "ibv_wc.opcode mismatch");
static_assert(offsetof(SparkIbvWc, imm_data) == 24, "ibv_wc.imm_data mismatch");

struct SparkIbvContext;
using PollCqFn = int (*)(SparkIbvCq*, int, SparkIbvWc*);
using PostSendFn = int (*)(SparkIbvQp*, SparkIbvSendWr*, SparkIbvSendWr**);
using PostRecvFn = int (*)(SparkIbvQp*, SparkIbvRecvWr*, SparkIbvRecvWr**);

struct SparkIbvContextOps {
  uint8_t pad0[88];
  PollCqFn poll_cq;      // offset 88
  uint8_t pad1[104];
  PostSendFn post_send;  // offset 200
  PostRecvFn post_recv;  // offset 208
  uint8_t pad2[112];
};
static_assert(offsetof(SparkIbvContextOps, poll_cq) == 88, "ops.poll_cq mismatch");
static_assert(offsetof(SparkIbvContextOps, post_send) == 200, "ops.post_send mismatch");
static_assert(offsetof(SparkIbvContextOps, post_recv) == 208, "ops.post_recv mismatch");

struct SparkIbvContext {
  SparkIbvDevice* device;       // offset 0
  SparkIbvContextOps ops;       // offset 8
};
static_assert(offsetof(SparkIbvContext, ops) == 8, "ibv_context.ops mismatch");

// Runtime dlopen() dispatch table.
struct LibIbverbs {
  void* handle = nullptr;
  SparkIbvDevice** (*get_device_list)(int*) = nullptr;
  void (*free_device_list)(SparkIbvDevice**) = nullptr;
  const char* (*get_device_name)(SparkIbvDevice*) = nullptr;
  SparkIbvContext* (*open_device)(SparkIbvDevice*) = nullptr;
  int (*close_device)(SparkIbvContext*) = nullptr;
  int (*query_port)(SparkIbvContext*, uint8_t, SparkIbvPortAttr*) = nullptr;
  int (*query_gid)(SparkIbvContext*, uint8_t, int, uint8_t*) = nullptr;
  SparkIbvPd* (*alloc_pd)(SparkIbvContext*) = nullptr;
  int (*dealloc_pd)(SparkIbvPd*) = nullptr;
  SparkIbvMr* (*reg_mr)(SparkIbvPd*, void*, size_t, int) = nullptr;
  int (*dereg_mr)(SparkIbvMr*) = nullptr;
  SparkIbvCq* (*create_cq)(SparkIbvContext*, int, void*, void*, int) = nullptr;
  int (*destroy_cq)(SparkIbvCq*) = nullptr;
  SparkIbvQp* (*create_qp)(SparkIbvPd*, SparkIbvQpInitAttr*) = nullptr;
  int (*modify_qp)(SparkIbvQp*, SparkIbvQpAttr*, int) = nullptr;
  int (*destroy_qp)(SparkIbvQp*) = nullptr;

  bool loaded() const { return handle != nullptr && reg_mr != nullptr; }

  static LibIbverbs& instance() {
    static LibIbverbs lib = load_once();
    return lib;
  }

  static int poll_cq(SparkIbvCq* cq, int n, SparkIbvWc* wc, SparkIbvContext* ctx) {
    return ctx->ops.poll_cq(cq, n, wc);
  }
  static int post_send(SparkIbvQp* qp, SparkIbvSendWr* wr, SparkIbvSendWr** bad) {
    auto* ctx = static_cast<SparkIbvContext*>(qp->context);
    return ctx->ops.post_send(qp, wr, bad);
  }
  static int post_recv(SparkIbvQp* qp, SparkIbvRecvWr* wr, SparkIbvRecvWr** bad) {
    auto* ctx = static_cast<SparkIbvContext*>(qp->context);
    return ctx->ops.post_recv(qp, wr, bad);
  }

 private:
  template <typename Fn>
  static bool bind_sym(void* h, const char* name, Fn& out) {
    void* p = dlsym(h, name);
    if (!p) return false;
    std::memcpy(&out, &p, sizeof(out));
    return true;
  }

  static LibIbverbs load_once() {
    LibIbverbs lib;
    lib.handle = dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib.handle) return lib;
    bool ok = true;
    ok &= bind_sym(lib.handle, "ibv_get_device_list", lib.get_device_list);
    ok &= bind_sym(lib.handle, "ibv_free_device_list", lib.free_device_list);
    ok &= bind_sym(lib.handle, "ibv_get_device_name", lib.get_device_name);
    ok &= bind_sym(lib.handle, "ibv_open_device", lib.open_device);
    ok &= bind_sym(lib.handle, "ibv_close_device", lib.close_device);
    ok &= bind_sym(lib.handle, "ibv_query_port", lib.query_port);
    ok &= bind_sym(lib.handle, "ibv_query_gid", lib.query_gid);
    ok &= bind_sym(lib.handle, "ibv_alloc_pd", lib.alloc_pd);
    ok &= bind_sym(lib.handle, "ibv_dealloc_pd", lib.dealloc_pd);
    ok &= bind_sym(lib.handle, "ibv_reg_mr", lib.reg_mr);
    ok &= bind_sym(lib.handle, "ibv_dereg_mr", lib.dereg_mr);
    ok &= bind_sym(lib.handle, "ibv_create_cq", lib.create_cq);
    ok &= bind_sym(lib.handle, "ibv_destroy_cq", lib.destroy_cq);
    ok &= bind_sym(lib.handle, "ibv_create_qp", lib.create_qp);
    ok &= bind_sym(lib.handle, "ibv_modify_qp", lib.modify_qp);
    ok &= bind_sym(lib.handle, "ibv_destroy_qp", lib.destroy_qp);
    if (!ok) {
      dlclose(lib.handle);
      lib = LibIbverbs{};
    }
    return lib;
  }
};

struct HcaInfo {
  std::string name;
  int active_ports = 0;
  int link_layer = 0;
  int gid_tbl_len = 0;
  int port_state = 0;
  int active_mtu = 0;
};

inline std::vector<HcaInfo> list_rdma_hcas() {
  std::vector<HcaInfo> out;
  auto& lib = LibIbverbs::instance();
  if (!lib.loaded()) return out;
  int num = 0;
  SparkIbvDevice** list = lib.get_device_list(&num);
  if (!list) return out;
  for (int i = 0; i < num; ++i) {
    HcaInfo info;
    const char* name = lib.get_device_name(list[i]);
    info.name = name ? name : "";
    SparkIbvContext* ctx = lib.open_device(list[i]);
    if (ctx) {
      SparkIbvPortAttr pattr{};
      if (lib.query_port(ctx, 1, &pattr) == 0) {
        info.port_state = pattr.state;
        info.link_layer = pattr.link_layer;
        info.gid_tbl_len = pattr.gid_tbl_len;
        info.active_mtu = pattr.active_mtu;
        if (pattr.state == kPortActive) info.active_ports = 1;
      }
      lib.close_device(ctx);
    }
    out.push_back(info);
  }
  lib.free_device_list(list);
  return out;
}

}  // namespace ibv
}  // namespace spark_tp
