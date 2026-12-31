#include "acl/acl.h"
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "torch_npu/csrc/core/npu/NPUGraph.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>



namespace py = pybind11;

struct P8BNpuGraph {
    c10_npu::NPUGraph g;
    void capture_begin(unsigned long pool_lo, unsigned long pool_hi) {
        c10_npu::MempoolId_t pool = {pool_lo, pool_hi};
        g.capture_begin(pool, aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_GLOBAL, true);
    }
    void capture_end() { g.capture_end(); }
    void replay() { g.replay(); }
    void reset() { g.reset(); }
    std::pair<unsigned long, unsigned long> pool() {
        auto p = g.pool();
        return {p.first, p.second};
    }
};

static inline c10_npu::NPUGraph* extract_graph_ptr(const py::object& obj) {
    if (obj.is_none()) return nullptr;
    if (py::isinstance<P8BNpuGraph>(obj)) {
        return &obj.cast<std::shared_ptr<P8BNpuGraph>>()->g;
    }
    return &obj.cast<c10_npu::NPUGraph&>();
}

static inline int64_t read_scalar_bytes(const char* buf, at::ScalarType st) {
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

struct CppTrajOptRunner {
    std::vector<py::object> keep_graphs;

    c10_npu::NPUGraph* g_pre = nullptr;
    c10_npu::NPUGraph* g_proc = nullptr;
    c10_npu::NPUGraph* g_rp_init = nullptr;
    c10_npu::NPUGraph* g_elig = nullptr;
    c10_npu::NPUGraph* g_opt = nullptr;
    c10_npu::NPUGraph* g_rp_m = nullptr;
    c10_npu::NPUGraph* g_fin_bn = nullptr;
    c10_npu::NPUGraph* g_w0_bn = nullptr;
    c10_npu::NPUGraph* g_fin_b1 = nullptr;
    c10_npu::NPUGraph* g_w0_b1 = nullptr;
    c10_npu::NPUGraph* g_w1 = nullptr;
    c10_npu::NPUGraph* g_ft_step = nullptr;
    c10_npu::NPUGraph* g_fb_reset = nullptr;

    at::Tensor in_seed, in_cp, in_gp, in_gq;
    at::Tensor in_cv, in_ca, in_cj, in_cdt;
    bool has_cv = false, has_ca = false, has_cj = false, has_cdt = false;

    std::vector<at::Tensor> pre_opt_in, pre_opt_out;
    std::vector<at::Tensor> opt_in, opt_out;
    at::Tensor proc_in_act, preopt_out_act, opt_act_buf, proc_in_use_ext_dt, b_false;

    at::Tensor rp_init_any_dev, rp_masked_imp_dev, rp_success_buf, elig_dev;
    at::Tensor in_lane_idx_dev, in_cur_pos_b1, out_succ_b1, out_tstep_b1;
    at::Tensor in_cur_pos_bn, out_succ_bn, out_tstep_bn;
    at::Tensor w0_meta, w1_meta, fin_ok_buf, w0_q_in, w0_ws, w1_ws;
    bool has_b1 = false, has_cert = false;

    int bs = 1, ns = 4, return_seeds = 1, dof = 7;

    c10_npu::NPUGraph* reg_graph(const py::object& obj) {
        if (obj.is_none()) return nullptr;
        keep_graphs.push_back(obj);
        return extract_graph_ptr(obj);
    }

    c10_npu::NPUGraph* g_extra = nullptr;
    at::Tensor extra_out;
    int extra_budget = 0;
    void configure_extra(py::object graph, at::Tensor out, int budget) {
        TORCH_CHECK(out.numel()==4 && out.scalar_type()==at::kFloat && out.is_contiguous());
        extra_out=out;
        extra_budget=budget;
        g_extra=reg_graph(graph);
    }

    bool refine_extra(aclrtStream stream, int n, std::vector<float>& meta) {
        if (!g_extra || n<2 || n>64 || dof!=7 || 8*n-7>extra_budget) return false;
        float checked[4]={};
        g_extra->replay();
        TORCH_CHECK(aclrtMemcpyAsync(checked,sizeof(checked),extra_out.data_ptr(),sizeof(checked),
                                     ACL_MEMCPY_DEVICE_TO_HOST,stream)==0);
        TORCH_CHECK(aclrtSynchronizeStream(stream)==0);
        if (!(checked[0]>0.5f && checked[1]>0.5f)) return false;
        meta={1.f,1.f,checked[2],checked[3],float(8*n-7)};
        return true;
    }

    void configure_graphs(
        py::object g_pre_, py::object g_proc_, py::object g_rp_init_, py::object g_elig_,
        py::object g_opt_, py::object g_rp_m_, py::object g_fin_bn_, py::object g_w0_bn_,
        py::object g_fin_b1_, py::object g_w0_b1_, py::object g_w1_,
        py::object g_ft_step_, py::object g_fb_reset_
    ) {
        keep_graphs.clear();
        g_pre = reg_graph(g_pre_);
        g_proc = reg_graph(g_proc_);
        g_rp_init = reg_graph(g_rp_init_);
        g_elig = reg_graph(g_elig_);
        g_opt = reg_graph(g_opt_);
        g_rp_m = reg_graph(g_rp_m_);
        g_fin_bn = reg_graph(g_fin_bn_);
        g_w0_bn = reg_graph(g_w0_bn_);
        g_fin_b1 = reg_graph(g_fin_b1_);
        g_w0_b1 = reg_graph(g_w0_b1_);
        g_w1 = reg_graph(g_w1_);
        g_ft_step = reg_graph(g_ft_step_);
        g_fb_reset = reg_graph(g_fb_reset_);
        has_b1 = (g_fin_b1 != nullptr);
    }

    void configure_io(
        at::Tensor in_seed_, at::Tensor in_cp_, at::Tensor in_gp_, at::Tensor in_gq_,
        c10::optional<at::Tensor> in_cv_, c10::optional<at::Tensor> in_ca_,
        c10::optional<at::Tensor> in_cj_, c10::optional<at::Tensor> in_cdt_,
        std::vector<at::Tensor> pre_opt_in_, std::vector<at::Tensor> pre_opt_out_,
        std::vector<at::Tensor> opt_in_, std::vector<at::Tensor> opt_out_,
        at::Tensor proc_in_act_, at::Tensor preopt_out_act_, at::Tensor opt_act_buf_,
        at::Tensor proc_in_use_ext_dt_, at::Tensor b_false_,
        at::Tensor rp_init_any_dev_, at::Tensor rp_masked_imp_dev_,
        at::Tensor rp_success_buf_, at::Tensor elig_dev_,
        int bs_, int ns_, int return_seeds_, int dof_
    ) {
        in_seed = std::move(in_seed_);
        in_cp = std::move(in_cp_);
        in_gp = std::move(in_gp_);
        in_gq = std::move(in_gq_);
        has_cv = in_cv_.has_value(); if (has_cv) in_cv = *in_cv_;
        has_ca = in_ca_.has_value(); if (has_ca) in_ca = *in_ca_;
        has_cj = in_cj_.has_value(); if (has_cj) in_cj = *in_cj_;
        has_cdt = in_cdt_.has_value(); if (has_cdt) in_cdt = *in_cdt_;
        pre_opt_in = std::move(pre_opt_in_);
        pre_opt_out = std::move(pre_opt_out_);
        opt_in = std::move(opt_in_);
        opt_out = std::move(opt_out_);
        proc_in_act = std::move(proc_in_act_);
        preopt_out_act = std::move(preopt_out_act_);
        opt_act_buf = std::move(opt_act_buf_);
        proc_in_use_ext_dt = std::move(proc_in_use_ext_dt_);
        b_false = std::move(b_false_);
        rp_init_any_dev = std::move(rp_init_any_dev_);
        rp_masked_imp_dev = std::move(rp_masked_imp_dev_);
        rp_success_buf = std::move(rp_success_buf_);
        elig_dev = std::move(elig_dev_);
        bs = bs_; ns = ns_; return_seeds = return_seeds_; dof = dof_;
    }

    void configure_fin_and_cert(
        at::Tensor in_cur_pos_bn_, at::Tensor out_succ_bn_, at::Tensor out_tstep_bn_,
        c10::optional<at::Tensor> in_lane_idx_dev_, c10::optional<at::Tensor> in_cur_pos_b1_,
        c10::optional<at::Tensor> out_succ_b1_, c10::optional<at::Tensor> out_tstep_b1_,
        c10::optional<at::Tensor> w0_meta_, c10::optional<at::Tensor> w1_meta_,
        c10::optional<at::Tensor> fin_ok_buf_, c10::optional<at::Tensor> w0_q_in_,
        c10::optional<at::Tensor> w0_ws_, c10::optional<at::Tensor> w1_ws_
    ) {
        in_cur_pos_bn = std::move(in_cur_pos_bn_);
        out_succ_bn = std::move(out_succ_bn_);
        out_tstep_bn = std::move(out_tstep_bn_);
        if (in_lane_idx_dev_.has_value()) in_lane_idx_dev = *in_lane_idx_dev_;
        if (in_cur_pos_b1_.has_value()) in_cur_pos_b1 = *in_cur_pos_b1_;
        if (out_succ_b1_.has_value()) out_succ_b1 = *out_succ_b1_;
        if (out_tstep_b1_.has_value()) out_tstep_b1 = *out_tstep_b1_;
        has_cert = w0_meta_.has_value();
        if (has_cert) {
            w0_meta = *w0_meta_;
            w1_meta = *w1_meta_;
            fin_ok_buf = *fin_ok_buf_;
            w0_q_in = *w0_q_in_;
            w0_ws = *w0_ws_;
            w1_ws = *w1_ws_;
        }
    }

    py::tuple run(
        const at::Tensor& action_seed,
        const at::Tensor& cur_pos,
        const at::Tensor& gp,
        const at::Tensor& gq,
        c10::optional<at::Tensor> cv,
        c10::optional<at::Tensor> ca,
        c10::optional<at::Tensor> cj,
        c10::optional<at::Tensor> cdt,
        int active_bs,
        int max_cont_chunks,
        bool has_ft,
        bool do_cert
    ) {
        c10::NoGradGuard no_grad;
        aclrtStream stream = c10_npu::getCurrentNPUStream(in_seed.device().index()).stream(true);

        auto copy_input = [&](at::Tensor& dst, const at::Tensor& src) {
            if (dst.is_contiguous() && src.is_contiguous() && dst.sizes()==src.sizes() &&
                dst.device()==src.device() && dst.scalar_type()==src.scalar_type() && !src.is_neg()) {
                if (dst.data_ptr()!=src.data_ptr())
                    TORCH_CHECK(aclrtMemcpyAsync(dst.data_ptr(),dst.nbytes(),src.data_ptr(),src.nbytes(),
                                                ACL_MEMCPY_DEVICE_TO_DEVICE,stream)==0);
            } else dst.copy_(src);
        };
        copy_input(in_seed,action_seed);
        copy_input(in_cp,cur_pos);
        copy_input(in_gp,gp);
        copy_input(in_gq,gq);
        if (has_cv && cv.has_value()) copy_input(in_cv,*cv);
        if (has_ca && ca.has_value()) copy_input(in_ca,*ca);
        if (has_cj && cj.has_value()) copy_input(in_cj,*cj);
        if (has_cdt && cdt.has_value()) copy_input(in_cdt,*cdt);

        g_pre->replay();
        proc_in_act.copy_(preopt_out_act);
        proc_in_use_ext_dt.copy_(b_false);
        g_proc->replay();
        g_rp_init->replay();
        g_elig->replay();

        const int succ_bytes = bs * ns;
        uint8_t any_flag = 0;
        std::vector<uint8_t> succ_h(succ_bytes, 0);
        std::vector<uint8_t> elig_h(succ_bytes, 0);

        aclrtMemcpyAsync(&any_flag, 1, rp_init_any_dev.data_ptr(), 1, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtMemcpyAsync(succ_h.data(), succ_bytes, rp_success_buf.data_ptr(), succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtMemcpyAsync(elig_h.data(), succ_bytes, elig_dev.data_ptr(), succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtSynchronizeStream(stream);

        int chunks_ran = 1;
        bool any_success = (any_flag != 0);
        auto check_all_ok = [&]() -> bool {
            for (int b = 0; b < active_bs; ++b) {
                bool ok_b = false;
                for (int s = 0; s < ns; ++s) {
                    if (succ_h[b * ns + s] != 0) { ok_b = true; break; }
                }
                if (!ok_b) return false;
            }
            return true;
        };
        bool all_ok = check_all_ok();

        for (int c = 0; c < max_cont_chunks && !all_ok; ++c) {
            if (c == 0) {
                for (size_t k = 0; k < pre_opt_in.size(); ++k) pre_opt_in[k].copy_(pre_opt_out[k]);
            } else {
                for (size_t k = 0; k < opt_in.size(); ++k) opt_in[k].copy_(opt_out[k]);
            }
            g_opt->replay();
            proc_in_act.copy_(opt_act_buf);
            g_proc->replay();
            g_rp_m->replay();
            g_elig->replay();
            chunks_ran++;

            aclrtMemcpyAsync(&any_flag, 1, rp_masked_imp_dev.data_ptr(), 1, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtMemcpyAsync(succ_h.data(), succ_bytes, rp_success_buf.data_ptr(), succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtMemcpyAsync(elig_h.data(), succ_bytes, elig_dev.data_ptr(), succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtSynchronizeStream(stream);

            if (any_flag != 0) any_success = true;
            all_ok = check_all_ok();
        }

        bool refined = false;
        if (has_ft && any_success && g_ft_step != nullptr) {
            g_ft_step->replay();
            g_elig->replay();
            aclrtMemcpyAsync(elig_h.data(), succ_bytes, elig_dev.data_ptr(), succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtSynchronizeStream(stream);
            refined = true;
        }

        auto run_fin_w0 = [&](int& fin_mode_out, bool& out_succ_any, int64_t& n_st_out, float meta0[5], float& fin_val) {
            int elig_cnt = 0;
            int k_elig = 0;
            for (int i = 0; i < succ_bytes; ++i) {
                if (elig_h[i] != 0) {
                    if (elig_cnt == 0) k_elig = i;
                    elig_cnt++;
                }
            }
            bool use_b1 = has_b1 && (bs == 1) && (ns == 4) && (return_seeds == 1) && (elig_cnt == 1);
            fin_mode_out = use_b1 ? 1 : (bs * ns);

            const at::Tensor& s_t = use_b1 ? out_succ_b1 : out_succ_bn;
            const at::Tensor& t_t = use_b1 ? out_tstep_b1 : out_tstep_bn;
            c10_npu::NPUGraph* g_w0 = use_b1 ? g_w0_b1 : g_w0_bn;

            if (use_b1) {
                int64_t k64 = static_cast<int64_t>(k_elig);
                aclrtMemcpyAsync(in_lane_idx_dev.data_ptr(), sizeof(int64_t), &k64, sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
                in_cur_pos_b1.copy_(cur_pos);
                g_fin_b1->replay();
            } else {
                in_cur_pos_bn.copy_(cur_pos);
                g_fin_bn->replay();
            }
            bool run_w0 = do_cert && has_cert && (g_w0 != nullptr);
            if (run_w0) {
                g_w0->replay();
            }

            char s_buf[64] = {0};
            char t_buf[64] = {0};
            size_t snb = static_cast<size_t>(s_t.numel()) * scalar_nbytes(s_t.scalar_type());
            size_t tnb = static_cast<size_t>(t_t.numel()) * scalar_nbytes(t_t.scalar_type());
            if (snb > sizeof(s_buf)) snb = sizeof(s_buf);
            if (tnb > sizeof(t_buf)) tnb = sizeof(t_buf);
            aclrtMemcpyAsync(s_buf, snb, s_t.data_ptr(), snb, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtMemcpyAsync(t_buf, tnb, t_t.data_ptr(), tnb, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            if (run_w0) {
                aclrtMemcpyAsync(meta0, 5 * sizeof(float), w0_meta.data_ptr(), 5 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
                aclrtMemcpyAsync(&fin_val, sizeof(float), fin_ok_buf.data_ptr(), sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
            }
            aclrtSynchronizeStream(stream);

            size_t elem_sz = scalar_nbytes(s_t.scalar_type());
            out_succ_any = false;
            int n_check = std::min<int>(active_bs * return_seeds, static_cast<int>(s_t.numel()));
            for (int i = 0; i < n_check; ++i) {
                if (read_scalar_bytes(s_buf + i * elem_sz, s_t.scalar_type()) != 0) {
                    out_succ_any = true;
                    break;
                }
            }
            n_st_out = read_scalar_bytes(t_buf, t_t.scalar_type());
        };

        int fin_mode = bs * ns;
        bool out_succ = false;
        int64_t n_st = 0;
        float meta0[5] = {0};
        float fin_val = 1.0f;
        run_fin_w0(fin_mode, out_succ, n_st, meta0, fin_val);

        if (refined && !out_succ && g_fb_reset != nullptr) {
            g_fb_reset->replay();
            g_elig->replay();
            aclrtMemcpyAsync(elig_h.data(), succ_bytes, elig_dev.data_ptr(), succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtSynchronizeStream(stream);
            run_fin_w0(fin_mode, out_succ, n_st, meta0, fin_val);
        }

        int cert_code = -9; // -9 = not run
        std::vector<float> cert_meta;
        py::object fetch_obj = py::none();

        if (do_cert && out_succ && has_cert && (fin_mode == 1 ? g_w0_b1 : g_w0_bn) != nullptr) {
            if (!(fin_val > 0.5f)) {
                cert_code = -1;
                cert_meta.assign(meta0, meta0 + 5);
            } else {
                bool ok0 = meta0[0] > 0.5f;
                bool ok1 = meta0[1] > 0.5f;
                bool valid_c = meta0[2] > 0.5f;
                if (!valid_c) {
                    cert_code = -3;
                    cert_meta.assign(meta0, meta0 + 5);
                } else if (ok0 || ok1) {
                    cert_code = ok0 ? 0 : 1;
                    cert_meta.assign(meta0, meta0 + 5);
                } else if (g_w1 != nullptr) {
                    g_w1->replay();
                    float meta1[4] = {0};
                    aclrtMemcpyAsync(meta1, 4 * sizeof(float), w1_meta.data_ptr(), 4 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
                    aclrtSynchronizeStream(stream);
                    bool ok2 = meta1[0] > 0.5f;
                    bool valid_c1 = meta1[1] > 0.5f;
                    cert_meta.assign(meta1, meta1 + 4);
                    if (!valid_c1) {
                        cert_code = -4;
                    } else if (ok2) {
                        cert_code = 2;
                    } else if (refine_extra(stream, n_st, cert_meta)) {
                        cert_code = 3;
                    } else {
                        TORCH_CHECK(n_st>=2 && n_st<=128);
                        cert_code = -2;
                        auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
                        at::Tensor cpu_q = at::empty({n_st, dof}, opts);
                        at::Tensor cpu_w0 = at::empty({256, 2}, opts);
                        at::Tensor cpu_w1 = at::empty({256, 2}, opts);
                        aclrtMemcpyAsync(cpu_q.data_ptr(), n_st * dof * sizeof(float), w0_q_in.data_ptr(), n_st * dof * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
                        aclrtMemcpyAsync(cpu_w0.data_ptr(), 256 * 2 * sizeof(float), w0_ws.data_ptr(), 256 * 2 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
                        aclrtMemcpyAsync(cpu_w1.data_ptr(), 256 * 2 * sizeof(float), w1_ws.data_ptr(), 256 * 2 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream);
                        aclrtSynchronizeStream(stream);
                        fetch_obj = py::make_tuple(cpu_q, cpu_w0, cpu_w1);
                    }
                } else {
                    cert_code = -5;
                }
            }
        }

        return py::make_tuple(fin_mode, chunks_ran, any_success, out_succ, n_st, cert_code, cert_meta, fetch_obj);
    }
};

PYBIND11_MODULE(p8b_cpp_trajopt, m) {
    py::class_<P8BNpuGraph, std::shared_ptr<P8BNpuGraph>>(m, "P8BNpuGraph")
        .def(py::init<>())
        .def("capture_begin", &P8BNpuGraph::capture_begin, py::arg("pool_lo") = 0, py::arg("pool_hi") = 0)
        .def("capture_end", &P8BNpuGraph::capture_end)
        .def("replay", &P8BNpuGraph::replay)
        .def("reset", &P8BNpuGraph::reset)
        .def("pool", &P8BNpuGraph::pool);

    py::class_<CppTrajOptRunner, std::shared_ptr<CppTrajOptRunner>>(m, "CppTrajOptRunner")
        .def(py::init<>())
        .def("configure_extra", &CppTrajOptRunner::configure_extra)
        .def("configure_graphs", &CppTrajOptRunner::configure_graphs)
        .def("configure_io", &CppTrajOptRunner::configure_io)
        .def("configure_fin_and_cert", &CppTrajOptRunner::configure_fin_and_cert)
        .def("run", &CppTrajOptRunner::run);
}
