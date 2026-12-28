// SPDX-License-Identifier: Apache-2.0
// PyTorch C++/CUDA extension bindings for vllm-spark-tp uma_rdma.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ibverbs_abi.h"
#include "rdma_transport.h"
#include "uma_rdma_kernels.cuh"

namespace py = pybind11;

namespace spark_tp {
namespace {

bool ibverbs_available() { return ibv::LibIbverbs::instance().loaded(); }

py::list list_rdma_hcas_py() {
  py::list out;
  for (const auto& h : ibv::list_rdma_hcas()) {
    py::dict d;
    d["name"] = h.name;
    d["active_ports"] = h.active_ports;
    d["port_state"] = h.port_state;
    d["link_layer"] = h.link_layer;
    d["gid_tbl_len"] = h.gid_tbl_len;
    d["active_mtu"] = h.active_mtu;
    out.append(d);
  }
  return out;
}

py::dict probe_uma_mr_py(const std::string& hca_name) {
  py::dict res;
  res["hca_name"] = hca_name;
  res["ok"] = false;
  auto& lib = ibv::LibIbverbs::instance();
  if (!lib.loaded()) {
    res["error"] = "libibverbs.so.1 not loaded";
    return res;
  }
  int num = 0;
  ibv::SparkIbvDevice** list = lib.get_device_list(&num);
  if (!list || num == 0) {
    if (list) lib.free_device_list(list);
    res["error"] = "no RDMA devices found";
    return res;
  }
  ibv::SparkIbvDevice* dev = nullptr;
  for (int i = 0; i < num; ++i) {
    const char* nm = lib.get_device_name(list[i]);
    if (nm && hca_name == nm) {
      dev = list[i];
      break;
    }
  }
  if (!dev) {
    lib.free_device_list(list);
    res["error"] = "HCA not found: " + hca_name;
    return res;
  }

  ibv::SparkIbvContext* ctx = lib.open_device(dev);
  lib.free_device_list(list);
  if (!ctx) {
    res["error"] = "ibv_open_device failed";
    return res;
  }
  ibv::SparkIbvPd* pd = lib.alloc_pd(ctx);
  if (!pd) {
    lib.close_device(ctx);
    res["error"] = "ibv_alloc_pd failed";
    return res;
  }

  void* host = nullptr;
  cudaError_t ce = cudaHostAlloc(&host, 4096, cudaHostAllocMapped);
  if (ce != cudaSuccess) {
    lib.dealloc_pd(pd);
    lib.close_device(ctx);
    res["error"] = std::string("cudaHostAllocMapped failed: ") + cudaGetErrorString(ce);
    return res;
  }
  std::memset(host, 0, 4096);

  bool relaxed = true;
  int flags = ibv::kAccessLocalWrite | ibv::kAccessRemoteWrite | ibv::kAccessRelaxedOrdering;
  ibv::SparkIbvMr* mr = lib.reg_mr(pd, host, 4096, flags);
  if (!mr) {
    relaxed = false;
    flags = ibv::kAccessLocalWrite | ibv::kAccessRemoteWrite;
    mr = lib.reg_mr(pd, host, 4096, flags);
  }
  if (!mr) {
    cudaFreeHost(host);
    lib.dealloc_pd(pd);
    lib.close_device(ctx);
    res["error"] = "ibv_reg_mr failed on cudaHostAllocMapped memory";
    return res;
  }

  ibv::SparkIbvCq* cq = lib.create_cq(ctx, 16, nullptr, nullptr, 0);
  ibv::SparkIbvQp* qp = nullptr;
  if (cq) {
    ibv::SparkIbvQpInitAttr qi{};
    qi.send_cq = cq;
    qi.recv_cq = cq;
    qi.qp_type = ibv::kQptRc;
    qi.cap.max_send_wr = 16;
    qi.cap.max_recv_wr = 16;
    qi.cap.max_send_sge = 1;
    qi.cap.max_recv_sge = 1;
    qi.cap.max_inline_data = 256;
    qp = lib.create_qp(pd, &qi);
    if (qp) {
      res["qp_num"] = qp->qp_num;
      res["max_inline_data"] = qi.cap.max_inline_data;
    }
  }

  res["ok"] = true;
  res["lkey"] = mr->lkey;
  res["rkey"] = mr->rkey;
  res["relaxed_ordering"] = relaxed;
  res["qp_created"] = (qp != nullptr);

  if (qp) lib.destroy_qp(qp);
  if (cq) lib.destroy_cq(cq);
  lib.dereg_mr(mr);
  cudaFreeHost(host);
  lib.dealloc_pd(pd);
  lib.close_device(ctx);
  return res;
}

template <int N>
void launch_all_reduce_impl(uma::UmaControlBlock* ctl, uint8_t* send_dev, uint8_t* recv_dev,
                            size_t slot_bytes, int rank, const torch::Tensor& input,
                            torch::Tensor& output, cudaStream_t stream) {
  const uint64_t numel = static_cast<uint64_t>(input.numel());
  const uint64_t nbytes = numel * static_cast<uint64_t>(input.element_size());
  if (nbytes > slot_bytes) {
    throw std::invalid_argument("tensor bytes exceed slot_bytes");
  }
  const int grid = uma::pick_grid_size(nbytes);
  if (input.scalar_type() == torch::kBFloat16) {
    uma::uma_all_reduce_kernel<__nv_bfloat16, N><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank,
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), numel);
  } else if (input.scalar_type() == torch::kFloat16) {
    uma::uma_all_reduce_kernel<__half, N><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank,
        reinterpret_cast<const __half*>(input.data_ptr()),
        reinterpret_cast<__half*>(output.data_ptr()), numel);
  } else if (input.scalar_type() == torch::kFloat32) {
    uma::uma_all_reduce_kernel<float, N><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank, input.data_ptr<float>(),
        output.data_ptr<float>(), numel);
  } else {
    throw std::invalid_argument("all_reduce supports bf16, fp16, fp32");
  }
}

void launch_all_reduce(int world_size, uma::UmaControlBlock* ctl, uint8_t* send_dev,
                       uint8_t* recv_dev, size_t slot_bytes, int rank,
                       const torch::Tensor& input, torch::Tensor& output) {
  auto stream = c10::cuda::getCurrentCUDAStream(input.device().index());
  if (world_size == 2) {
    launch_all_reduce_impl<2>(ctl, send_dev, recv_dev, slot_bytes, rank, input, output, stream);
  } else if (world_size == 3) {
    launch_all_reduce_impl<3>(ctl, send_dev, recv_dev, slot_bytes, rank, input, output, stream);
  } else if (world_size == 4) {
    launch_all_reduce_impl<4>(ctl, send_dev, recv_dev, slot_bytes, rank, input, output, stream);
  } else {
    throw std::invalid_argument("world_size must be in [2, 4]");
  }
}

void launch_all_gather(int world_size, uma::UmaControlBlock* ctl, uint8_t* send_dev,
                       uint8_t* recv_dev, size_t slot_bytes, int rank,
                       const torch::Tensor& input, torch::Tensor& output) {
  const uint64_t nbytes =
      static_cast<uint64_t>(input.numel()) * static_cast<uint64_t>(input.element_size());
  if (nbytes > slot_bytes) {
    throw std::invalid_argument("tensor bytes exceed slot_bytes");
  }
  const int grid = uma::pick_grid_size(nbytes);
  auto stream = c10::cuda::getCurrentCUDAStream(input.device().index());
  const auto* in_ptr = static_cast<const uint8_t*>(input.data_ptr());
  auto* out_ptr = static_cast<uint8_t*>(output.data_ptr());
  if (world_size == 2) {
    uma::uma_all_gather_kernel<2><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank, in_ptr, out_ptr, nbytes);
  } else if (world_size == 3) {
    uma::uma_all_gather_kernel<3><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank, in_ptr, out_ptr, nbytes);
  } else if (world_size == 4) {
    uma::uma_all_gather_kernel<4><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank, in_ptr, out_ptr, nbytes);
  } else {
    throw std::invalid_argument("world_size must be in [2, 4]");
  }
}

template <int N>
void launch_reduce_scatter_impl(uma::UmaControlBlock* ctl, uint8_t* send_dev, uint8_t* recv_dev,
                                size_t slot_bytes, int rank, const torch::Tensor& input,
                                torch::Tensor& output, cudaStream_t stream) {
  const uint64_t numel = static_cast<uint64_t>(input.numel());
  if (numel % N != 0) {
    throw std::invalid_argument("input numel must be divisible by world_size");
  }
  const uint64_t chunk_numel = numel / N;
  const uint64_t nbytes = numel * static_cast<uint64_t>(input.element_size());
  if (nbytes > slot_bytes) {
    throw std::invalid_argument("tensor bytes exceed slot_bytes");
  }
  const int grid = uma::pick_grid_size(nbytes);
  if (input.scalar_type() == torch::kBFloat16) {
    uma::uma_reduce_scatter_kernel<__nv_bfloat16, N><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank,
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), chunk_numel);
  } else if (input.scalar_type() == torch::kFloat16) {
    uma::uma_reduce_scatter_kernel<__half, N><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank,
        reinterpret_cast<const __half*>(input.data_ptr()),
        reinterpret_cast<__half*>(output.data_ptr()), chunk_numel);
  } else if (input.scalar_type() == torch::kFloat32) {
    uma::uma_reduce_scatter_kernel<float, N><<<grid, uma::kBlockThreads, 0, stream>>>(
        ctl, send_dev, recv_dev, slot_bytes, rank, input.data_ptr<float>(),
        output.data_ptr<float>(), chunk_numel);
  } else {
    throw std::invalid_argument("reduce_scatter supports bf16, fp16, fp32");
  }
}

void launch_reduce_scatter(int world_size, uma::UmaControlBlock* ctl, uint8_t* send_dev,
                           uint8_t* recv_dev, size_t slot_bytes, int rank,
                           const torch::Tensor& input, torch::Tensor& output) {
  auto stream = c10::cuda::getCurrentCUDAStream(input.device().index());
  if (world_size == 2) {
    launch_reduce_scatter_impl<2>(ctl, send_dev, recv_dev, slot_bytes, rank, input, output, stream);
  } else if (world_size == 3) {
    launch_reduce_scatter_impl<3>(ctl, send_dev, recv_dev, slot_bytes, rank, input, output, stream);
  } else if (world_size == 4) {
    launch_reduce_scatter_impl<4>(ctl, send_dev, recv_dev, slot_bytes, rank, input, output, stream);
  } else {
    throw std::invalid_argument("world_size must be in [2, 4]");
  }
}

class LocalMeshHandle {
 public:
  LocalMeshHandle(int world_size, size_t max_bytes)
      : transport_(std::make_unique<uma::LocalMeshTransport>(world_size, max_bytes)) {}

  torch::Tensor all_reduce(int rank, const torch::Tensor& input) {
    auto out = torch::empty_like(input);
    all_reduce_into(rank, input, out);
    return out;
  }

  void all_reduce_into(int rank, const torch::Tensor& input, torch::Tensor& output) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be contiguous CUDA tensor");
    c10::cuda::CUDAGuard guard(input.device());
    launch_all_reduce(transport_->world_size(), transport_->ctl_dev(rank),
                      transport_->send_dev(rank), transport_->recv_dev(rank),
                      transport_->slot_bytes(), rank, input, output);
  }

  torch::Tensor all_gather(int rank, const torch::Tensor& input) {
    std::vector<int64_t> shape;
    shape.push_back(transport_->world_size());
    for (auto s : input.sizes()) shape.push_back(s);
    auto out = torch::empty(shape, input.options());
    all_gather_into(rank, input, out);
    return out;
  }

  void all_gather_into(int rank, const torch::Tensor& input, torch::Tensor& output) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be contiguous CUDA tensor");
    c10::cuda::CUDAGuard guard(input.device());
    launch_all_gather(transport_->world_size(), transport_->ctl_dev(rank),
                      transport_->send_dev(rank), transport_->recv_dev(rank),
                      transport_->slot_bytes(), rank, input, output);
  }

  torch::Tensor reduce_scatter(int rank, const torch::Tensor& input) {
    const int ws = transport_->world_size();
    TORCH_CHECK(input.dim() >= 1 && input.size(0) % ws == 0,
                "dim 0 must be divisible by world_size");
    std::vector<int64_t> shape(input.sizes().begin(), input.sizes().end());
    shape[0] /= ws;
    auto out = torch::empty(shape, input.options());
    reduce_scatter_into(rank, input, out);
    return out;
  }

  void reduce_scatter_into(int rank, const torch::Tensor& input, torch::Tensor& output) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be contiguous CUDA tensor");
    c10::cuda::CUDAGuard guard(input.device());
    launch_reduce_scatter(transport_->world_size(), transport_->ctl_dev(rank),
                          transport_->send_dev(rank), transport_->recv_dev(rank),
                          transport_->slot_bytes(), rank, input, output);
  }

  void destroy() {
    if (transport_) transport_->destroy();
  }

 private:
  std::unique_ptr<uma::LocalMeshTransport> transport_;
};

class RdmaMeshHandle {
 public:
  RdmaMeshHandle(int rank, int world_size, size_t max_bytes,
                 const std::vector<std::string>& peer_hcas, int gid_index, int cpu_core)
      : transport_(std::make_unique<uma::RdmaMeshTransport>(
            rank, world_size, max_bytes, peer_hcas, gid_index, cpu_core)) {}

  py::list local_metadata() const {
    py::list out;
    for (const auto& m : transport_->local_metadata()) {
      py::dict d;
      d["rank"] = m.rank;
      d["peer_rank"] = m.peer_rank;
      d["hca_name"] = m.hca_name;
      d["port_num"] = m.port_num;
      d["qpn"] = m.qpn;
      d["lid"] = m.lid;
      d["rkey"] = m.rkey;
      d["remote_recv_addr"] = m.remote_recv_addr;
      d["gid"] = py::bytes(reinterpret_cast<const char*>(m.gid), 16);
      d["psn"] = m.psn;
      out.append(d);
    }
    return out;
  }

  void connect(const py::list& peer_metas) {
    std::vector<uma::PeerEndpointMeta> vec;
    vec.reserve(py::len(peer_metas));
    for (auto item : peer_metas) {
      py::dict d = item.cast<py::dict>();
      uma::PeerEndpointMeta m;
      m.rank = d["rank"].cast<int>();
      m.peer_rank = d["peer_rank"].cast<int>();
      m.hca_name = d["hca_name"].cast<std::string>();
      m.port_num = d["port_num"].cast<int>();
      m.qpn = d["qpn"].cast<uint32_t>();
      m.lid = d["lid"].cast<uint16_t>();
      m.rkey = d["rkey"].cast<uint32_t>();
      m.remote_recv_addr = d["remote_recv_addr"].cast<uint64_t>();
      std::string gbytes = d["gid"].cast<std::string>();
      if (gbytes.size() == 16) std::memcpy(m.gid, gbytes.data(), 16);
      m.psn = d["psn"].cast<uint32_t>();
      vec.push_back(m);
    }
    transport_->connect(vec);
  }

  torch::Tensor all_reduce(const torch::Tensor& input) {
    auto out = torch::empty_like(input);
    all_reduce_into(input, out);
    return out;
  }

  void all_reduce_into(const torch::Tensor& input, torch::Tensor& output) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be contiguous CUDA tensor");
    c10::cuda::CUDAGuard guard(input.device());
    launch_all_reduce(transport_->world_size(), transport_->ctl_dev(), transport_->send_dev(),
                      transport_->recv_dev(), transport_->slot_bytes(), transport_->rank(), input,
                      output);
  }

  torch::Tensor all_gather(const torch::Tensor& input) {
    std::vector<int64_t> shape;
    shape.push_back(transport_->world_size());
    for (auto s : input.sizes()) shape.push_back(s);
    auto out = torch::empty(shape, input.options());
    all_gather_into(input, out);
    return out;
  }

  void all_gather_into(const torch::Tensor& input, torch::Tensor& output) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be contiguous CUDA tensor");
    c10::cuda::CUDAGuard guard(input.device());
    launch_all_gather(transport_->world_size(), transport_->ctl_dev(), transport_->send_dev(),
                      transport_->recv_dev(), transport_->slot_bytes(), transport_->rank(), input,
                      output);
  }

  torch::Tensor reduce_scatter(const torch::Tensor& input) {
    const int ws = transport_->world_size();
    TORCH_CHECK(input.dim() >= 1 && input.size(0) % ws == 0,
                "dim 0 must be divisible by world_size");
    std::vector<int64_t> shape(input.sizes().begin(), input.sizes().end());
    shape[0] /= ws;
    auto out = torch::empty(shape, input.options());
    reduce_scatter_into(input, out);
    return out;
  }

  void reduce_scatter_into(const torch::Tensor& input, torch::Tensor& output) {
    const int ws = transport_->world_size();
    TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be contiguous CUDA tensor");
    c10::cuda::CUDAGuard guard(input.device());
    launch_reduce_scatter(ws, transport_->ctl_dev(), transport_->send_dev(),
                          transport_->recv_dev(), transport_->slot_bytes(), transport_->rank(),
                          input, output);
  }

  void destroy() {
    if (transport_) transport_->destroy();
  }

 private:
  std::unique_ptr<uma::RdmaMeshTransport> transport_;
};

}  // namespace
}  // namespace spark_tp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Zero-copy N-node (TP=2/3/4) UMA RDMA collectives for Blackwell GB10 (SM121)";
  m.def("ibverbs_available", &spark_tp::ibverbs_available);
  m.def("list_rdma_hcas", &spark_tp::list_rdma_hcas_py);
  m.def("probe_uma_mr", &spark_tp::probe_uma_mr_py);

  py::class_<spark_tp::LocalMeshHandle>(m, "LocalMeshHandle")
      .def(py::init<int, size_t>(), py::arg("world_size"), py::arg("max_bytes"))
      .def("all_reduce", &spark_tp::LocalMeshHandle::all_reduce)
      .def("all_reduce_into", &spark_tp::LocalMeshHandle::all_reduce_into)
      .def("all_gather", &spark_tp::LocalMeshHandle::all_gather)
      .def("all_gather_into", &spark_tp::LocalMeshHandle::all_gather_into)
      .def("reduce_scatter", &spark_tp::LocalMeshHandle::reduce_scatter)
      .def("reduce_scatter_into", &spark_tp::LocalMeshHandle::reduce_scatter_into)
      .def("destroy", &spark_tp::LocalMeshHandle::destroy);

  py::class_<spark_tp::RdmaMeshHandle>(m, "RdmaMeshHandle")
      .def(py::init<int, int, size_t, const std::vector<std::string>&, int, int>(),
           py::arg("rank"), py::arg("world_size"), py::arg("max_bytes"), py::arg("peer_hcas"),
           py::arg("gid_index") = 0, py::arg("cpu_core") = -1)
      .def("local_metadata", &spark_tp::RdmaMeshHandle::local_metadata)
      .def("connect", &spark_tp::RdmaMeshHandle::connect)
      .def("all_reduce", &spark_tp::RdmaMeshHandle::all_reduce)
      .def("all_reduce_into", &spark_tp::RdmaMeshHandle::all_reduce_into)
      .def("all_gather", &spark_tp::RdmaMeshHandle::all_gather)
      .def("all_gather_into", &spark_tp::RdmaMeshHandle::all_gather_into)
      .def("reduce_scatter", &spark_tp::RdmaMeshHandle::reduce_scatter)
      .def("reduce_scatter_into", &spark_tp::RdmaMeshHandle::reduce_scatter_into)
      .def("destroy", &spark_tp::RdmaMeshHandle::destroy);
}
