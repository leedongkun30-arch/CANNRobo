static unsigned long long h2_captures = 0, h2_replays = 0;
#include "acl/acl.h"
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "torch_npu/csrc/core/npu/NPUGraph.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <memory>
#include <vector>

namespace py = pybind11;

struct CppNPUGraph {
    c10_npu::NPUGraph g;
    void capture_begin(unsigned long pool_lo, unsigned long pool_hi) {
        c10_npu::MempoolId_t pool = {pool_lo, pool_hi};
        ++h2_captures;
        g.capture_begin(pool, aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_GLOBAL, true);
    }
    void capture_end() { g.capture_end(); }
    void replay() { g.replay(); ++h2_replays; }
    void reset() { g.reset(); }
    std::pair<unsigned long, unsigned long> pool() {
        auto p = g.pool();
        return {p.first, p.second};
    }
};

static inline void fast_d2d_copy(at::Tensor& dst, const at::Tensor& src, aclrtStream stream, size_t nbytes) {
    TORCH_CHECK(dst.nbytes() == nbytes && src.numel() == dst.numel() &&
                src.device() == dst.device(), "Mismatched direct graph input");
    if (dst.is_contiguous() && dst.dtype() == at::kFloat && src.is_contiguous() && src.dtype() == at::kFloat && src.numel() * 4 == static_cast<int64_t>(nbytes)) {
        aclrtMemcpyAsync(dst.data_ptr(), nbytes, src.data_ptr(), nbytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    } else {
        dst.copy_(src);
    }
}

struct CppDirectDispatcher {
    std::shared_ptr<CppNPUGraph> g_ik_sl;
    std::shared_ptr<CppNPUGraph> g_lin_c1_w0;
    std::shared_ptr<CppNPUGraph> g_fit1_c1_w0;
    std::shared_ptr<CppNPUGraph> g_fit4_c4_w0;
    std::shared_ptr<CppNPUGraph> g_wave1;
    std::shared_ptr<CppNPUGraph> g_df_fb;

    at::Tensor in_q_start;
    at::Tensor in_gp;
    at::Tensor in_gq;
    at::Tensor sl_meta_npu;
    at::Tensor end_meta_npu;
    at::Tensor w1_meta_npu;
    float G_f = 192.0f;
    bool prefer_fit4 = true;

    int64_t calls = 0;
    int64_t lin_hits = 0;
    int64_t arch_hits = 0;
    int64_t fit4_hits = 0;
    int64_t tier2_fit1_hits = 0;
    int64_t tier2_fit4_hits = 0;
    int64_t wave1_npu_calls = 0;

    void configure(
        std::shared_ptr<CppNPUGraph> g_ik_sl_,
        std::shared_ptr<CppNPUGraph> g_lin_,
        std::shared_ptr<CppNPUGraph> g_fit1_,
        std::shared_ptr<CppNPUGraph> g_fit4_,
        std::shared_ptr<CppNPUGraph> g_wave1_,
        at::Tensor q_buf,
        at::Tensor gp_buf,
        at::Tensor gq_buf,
        at::Tensor sl_meta,
        at::Tensor end_meta,
        at::Tensor w1_meta,
        float G_val,
        bool prefer_fit4_val
    ) {
        g_ik_sl = std::move(g_ik_sl_);
        g_lin_c1_w0 = std::move(g_lin_);
        g_fit1_c1_w0 = std::move(g_fit1_);
        g_fit4_c4_w0 = std::move(g_fit4_);
        g_wave1 = std::move(g_wave1_);
        in_q_start = std::move(q_buf);
        in_gp = std::move(gp_buf);
        in_gq = std::move(gq_buf);
        sl_meta_npu = std::move(sl_meta);
        end_meta_npu = std::move(end_meta);
        w1_meta_npu = std::move(w1_meta);
        G_f = G_val;
        prefer_fit4 = prefer_fit4_val;
    }

    void set_df_fb(std::shared_ptr<CppNPUGraph> g_df_fb_) {
        g_df_fb = std::move(g_df_fb_);
    }

    std::vector<float> read_end_and_wave1(const std::shared_ptr<CppNPUGraph>& g, aclrtStream stream) {
        g->replay();
        float end_buf[12];
        aclrtMemcpyAsync(end_buf, 12 * sizeof(float), end_meta_npu.data_ptr(), 12 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtSynchronizeStream(stream);
        std::vector<float> end_vec(end_buf, end_buf + 12);
        bool any_win = end_buf[0] > 0.5f;
        float cnt = end_buf[1];
        bool w0_ok = (end_buf[3] > 0.5f) || (end_buf[4] > 0.5f);
        bool w0_val = end_buf[5] > 0.5f;
        if (any_win && !w0_ok && w0_val && cnt >= 2.0f && cnt <= 128.0f && g_wave1) {
            wave1_npu_calls += 1;
            g_wave1->replay();
            float w1_buf[4];
            aclrtMemcpyAsync(w1_buf, 4 * sizeof(float), w1_meta_npu.data_ptr(), 4 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtSynchronizeStream(stream);
            end_vec.insert(end_vec.end(), w1_buf, w1_buf + 4);
        }
        return end_vec;
    }

    py::tuple dispatch_fastpath(
        const at::Tensor& q_start,
        const at::Tensor& gpos,
        const at::Tensor& gquat,
        float ik_thresh,
        bool enable_lin,
        bool enable_arch
    ) {
        calls += 1;
        auto stream_obj = c10_npu::getCurrentNPUStream(in_q_start.device().index());
        aclrtStream stream = stream_obj.stream(true);

        fast_d2d_copy(in_q_start, q_start, stream, in_q_start.nbytes());
        fast_d2d_copy(in_gp, gpos, stream, in_gp.nbytes());
        fast_d2d_copy(in_gq, gquat, stream, in_gq.nbytes());

        g_ik_sl->replay();

        float sl_buf[16];
        aclrtMemcpyAsync(sl_buf, 16 * sizeof(float), sl_meta_npu.data_ptr(), 16 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtSynchronizeStream(stream);

        std::vector<float> sl_vec(sl_buf, sl_buf + 16);
        std::vector<float> end_vec;

        float nz_cnt = sl_buf[15];
        if (nz_cnt < ik_thresh) {
            return py::make_tuple(0, sl_vec, end_vec);
        }

        float best_pen = sl_buf[0];
        float i0 = sl_buf[2];
        float ok0 = sl_buf[11];
        bool any_ok4 = (sl_buf[11] + sl_buf[12] + sl_buf[13] + sl_buf[14]) > 0.5f;
        bool is_wide_ok0 = (best_pen <= 1.0e-6f) && (ok0 > 0.5f);
        bool is_clean_any = (best_pen <= 1.0e-6f) && any_ok4;
        bool is_lin = is_wide_ok0 && (i0 < G_f);

        if (is_lin && enable_lin && g_lin_c1_w0) {
            lin_hits += 1;
            end_vec = read_end_and_wave1(g_lin_c1_w0, stream);
            return py::make_tuple(2, sl_vec, end_vec);
        }
        if (enable_arch) {
            if (!prefer_fit4 && is_wide_ok0 && g_fit1_c1_w0) {
                arch_hits += 1;
                end_vec = read_end_and_wave1(g_fit1_c1_w0, stream);
                if (!end_vec.empty() && end_vec[0] > 0.5f) {
                    return py::make_tuple(3, sl_vec, end_vec);
                }
                if (g_fit4_c4_w0) {
                    fit4_hits += 1;
                    end_vec = read_end_and_wave1(g_fit4_c4_w0, stream);
                    return py::make_tuple(4, sl_vec, end_vec);
                }
                return py::make_tuple(3, sl_vec, end_vec);
            }
            if (is_clean_any && g_fit4_c4_w0) {
                fit4_hits += 1;
                end_vec = read_end_and_wave1(g_fit4_c4_w0, stream);
                return py::make_tuple(4, sl_vec, end_vec);
            }
        }
        if (g_df_fb) {
            g_df_fb->replay();
        }
        return py::make_tuple(1, sl_vec, end_vec);
    }

    py::tuple replay_fit1(
        const at::Tensor& q_start,
        const at::Tensor& gpos,
        const at::Tensor& gquat,
        bool allow_fit4_cascade
    ) {
        auto stream_obj = c10_npu::getCurrentNPUStream(in_q_start.device().index());
        aclrtStream stream = stream_obj.stream(true);
        fast_d2d_copy(in_q_start, q_start, stream, in_q_start.nbytes());
        fast_d2d_copy(in_gp, gpos, stream, in_gp.nbytes());
        fast_d2d_copy(in_gq, gquat, stream, in_gq.nbytes());
        tier2_fit1_hits += 1;
        std::vector<float> end_vec = read_end_and_wave1(g_fit1_c1_w0, stream);
        if (!end_vec.empty() && end_vec[0] > 0.5f) {
            return py::make_tuple(3, end_vec);
        }
        if (allow_fit4_cascade && g_fit4_c4_w0) {
            tier2_fit4_hits += 1;
            end_vec = read_end_and_wave1(g_fit4_c4_w0, stream);
            return py::make_tuple(4, end_vec);
        }
        return py::make_tuple(3, end_vec);
    }

    std::vector<float> replay_fit4(
        const at::Tensor& q_start,
        const at::Tensor& gpos,
        const at::Tensor& gquat
    ) {
        tier2_fit4_hits += 1;
        auto stream_obj = c10_npu::getCurrentNPUStream(in_q_start.device().index());
        aclrtStream stream = stream_obj.stream(true);
        fast_d2d_copy(in_q_start, q_start, stream, in_q_start.nbytes());
        fast_d2d_copy(in_gp, gpos, stream, in_gp.nbytes());
        fast_d2d_copy(in_gq, gquat, stream, in_gq.nbytes());
        return read_end_and_wave1(g_fit4_c4_w0, stream);
    }

    py::dict stats() const {
        py::dict d;
        d["calls"] = calls;
        d["lin_hits"] = lin_hits;
        d["arch_hits"] = arch_hits;
        d["fit4_hits"] = fit4_hits;
        d["tier2_fit1_hits"] = tier2_fit1_hits;
        d["tier2_fit4_hits"] = tier2_fit4_hits;
        d["wave1_npu_calls"] = wave1_npu_calls;
        return d;
    }
};


static inline int64_t read_scalar_bytes_to_i64(const char* buf, at::ScalarType st) {
    if (st == at::kBool || st == at::kByte) {
        return static_cast<int64_t>(*reinterpret_cast<const uint8_t*>(buf));
    } else if (st == at::kInt) {
        return static_cast<int64_t>(*reinterpret_cast<const int32_t*>(buf));
    } else if (st == at::kLong) {
        return *reinterpret_cast<const int64_t*>(buf);
    } else if (st == at::kFloat) {
        return static_cast<int64_t>(*reinterpret_cast<const float*>(buf));
    }
    return 0;
}

static inline size_t scalar_nbytes(at::ScalarType st) {
    if (st == at::kBool || st == at::kByte) return 1;
    if (st == at::kInt || st == at::kFloat) return 4;
    if (st == at::kLong || st == at::kDouble) return 8;
    return 4;
}

py::tuple cpp_read_succ_and_tstep(const at::Tensor& succ_t, const at::Tensor& tstep_t) {
    auto stream_obj = c10_npu::getCurrentNPUStream(succ_t.device().index());
    aclrtStream stream = stream_obj.stream(true);
    char s_buf[8] = {0};
    char t_buf[8] = {0};
    aclrtMemcpyAsync(s_buf, scalar_nbytes(succ_t.scalar_type()), succ_t.data_ptr(), scalar_nbytes(succ_t.scalar_type()), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtMemcpyAsync(t_buf, scalar_nbytes(tstep_t.scalar_type()), tstep_t.data_ptr(), scalar_nbytes(tstep_t.scalar_type()), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
    bool succ = (read_scalar_bytes_to_i64(s_buf, succ_t.scalar_type()) != 0);
    int64_t n_st = read_scalar_bytes_to_i64(t_buf, tstep_t.scalar_type());
    return py::make_tuple(succ, n_st);
}

py::tuple cpp_certify_w0_w1(
    std::shared_ptr<CppNPUGraph> g_w0,
    std::shared_ptr<CppNPUGraph> g_w1,
    const at::Tensor& w0_meta,
    const at::Tensor& w1_meta,
    const at::Tensor& finite_flag_npu
) {
    auto stream_obj = c10_npu::getCurrentNPUStream(w0_meta.device().index());
    aclrtStream stream = stream_obj.stream(true);

    g_w0->replay();

    float meta0[5];
    float fin = 1.0f;
    bool check_fin = (finite_flag_npu.numel() > 0);
    aclrtMemcpyAsync(meta0, 5 * sizeof(float), w0_meta.data_ptr(), 5 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (check_fin) {
        aclrtMemcpyAsync(&fin, sizeof(float), finite_flag_npu.data_ptr(), sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    }
    aclrtSynchronizeStream(stream);

    if (check_fin && !(fin > 0.5f)) {
        std::vector<float> v0(meta0, meta0 + 5);
        return py::make_tuple(-1, v0);
    }
    bool ok0 = meta0[0] > 0.5f;
    bool ok1 = meta0[1] > 0.5f;
    bool valid_c = meta0[2] > 0.5f;
    if (!valid_c) {
        std::vector<float> v0(meta0, meta0 + 5);
        return py::make_tuple(-3, v0);
    }
    if (ok0 || ok1) {
        std::vector<float> v0(meta0, meta0 + 5);
        return py::make_tuple(ok0 ? 0 : 1, v0);
    }
    if (g_w1) {
        g_w1->replay();
        float meta1[4];
        aclrtMemcpyAsync(meta1, 4 * sizeof(float), w1_meta.data_ptr(), 4 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtSynchronizeStream(stream);
        bool ok2 = meta1[0] > 0.5f;
        bool valid_c1 = meta1[1] > 0.5f;
        std::vector<float> v1(meta1, meta1 + 4);
        if (!valid_c1) {
            return py::make_tuple(-4, v1);
        }
        if (ok2) {
            return py::make_tuple(2, v1);
        }
        return py::make_tuple(-2, v1);
    }
    std::vector<float> empty_v;
    return py::make_tuple(-5, empty_v);
}


py::tuple cpp_fetch_w0_w1(
    const at::Tensor& w0_q_in,
    const at::Tensor& w0_ws,
    const at::Tensor& w1_ws,
    int64_t n_st,
    int64_t dof
) {
    auto stream = c10_npu::getCurrentNPUStream(w0_q_in.device().index()).stream(true);
    auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    at::Tensor cpu_q = at::empty({n_st, dof}, opts);
    at::Tensor cpu_w0 = at::empty({256, 2}, opts);
    at::Tensor cpu_w1 = at::empty({256, 2}, opts);
    aclrtMemcpyAsync(cpu_q.data_ptr(), n_st * dof * sizeof(float), w0_q_in.data_ptr(), n_st * dof * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtMemcpyAsync(cpu_w0.data_ptr(), 256 * 2 * sizeof(float), w0_ws.data_ptr(), 256 * 2 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtMemcpyAsync(cpu_w1.data_ptr(), 256 * 2 * sizeof(float), w1_ws.data_ptr(), 256 * 2 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
    return py::make_tuple(cpu_q, cpu_w0, cpu_w1);
}

at::Tensor cpp_eval_batch(
    std::shared_ptr<CppNPUGraph> g_batch,
    const at::Tensor& q_in,
    const at::Tensor& out_ws,
    const at::Tensor& cpu_q_chunk,
    int64_t n_c,
    int64_t dof
) {
    auto stream = c10_npu::getCurrentNPUStream(q_in.device().index()).stream(true);
    aclrtMemcpyAsync(q_in.data_ptr(), n_c * dof * sizeof(float), cpu_q_chunk.data_ptr(), n_c * dof * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    g_batch->replay();
    at::Tensor cpu_out = at::empty({n_c, 2}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    aclrtMemcpyAsync(cpu_out.data_ptr(), n_c * 2 * sizeof(float), out_ws.data_ptr(), n_c * 2 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
    return cpu_out;
}

PYBIND11_MODULE(p6b_cpp_direct, m) {
    m.def("h2_counts", [](){return py::make_tuple(h2_captures,h2_replays);});
    py::class_<CppNPUGraph, std::shared_ptr<CppNPUGraph>>(m, "CppNPUGraph")
        .def(py::init<>())
        .def("capture_begin", &CppNPUGraph::capture_begin, py::arg("pool_lo") = 0, py::arg("pool_hi") = 0)
        .def("capture_end", &CppNPUGraph::capture_end)
        .def("replay", &CppNPUGraph::replay)
        .def("reset", &CppNPUGraph::reset)
        .def("pool", &CppNPUGraph::pool);

    py::class_<CppDirectDispatcher, std::shared_ptr<CppDirectDispatcher>>(m, "CppDirectDispatcher")
        .def(py::init<>())
        .def("configure", &CppDirectDispatcher::configure)
        .def("set_df_fb", &CppDirectDispatcher::set_df_fb)
        .def("dispatch_fastpath", &CppDirectDispatcher::dispatch_fastpath)
        .def("replay_fit1", &CppDirectDispatcher::replay_fit1)
        .def("replay_fit4", &CppDirectDispatcher::replay_fit4)
        .def("stats", &CppDirectDispatcher::stats);

    m.def("cpp_read_succ_and_tstep", &cpp_read_succ_and_tstep);
    m.def("cpp_certify_w0_w1", &cpp_certify_w0_w1);
    m.def("cpp_fetch_w0_w1", &cpp_fetch_w0_w1);
    m.def("cpp_eval_batch", &cpp_eval_batch);
}
