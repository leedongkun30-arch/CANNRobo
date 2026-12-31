static unsigned long long h2_captures = 0, h2_replays = 0;
#include <acl/acl.h>
#include <super_kernel/super_kernel.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

inline aclrtStream get_cur_stream() {
    return c10_npu::getCurrentNPUStream().stream(true);
}

struct PinnedRingSlot {
    float* h_dims = nullptr;
    float* h_inv = nullptr;
    float* h_wb = nullptr;
    uint8_t* h_en = nullptr;
    int32_t* h_cnt = nullptr;
    int32_t* h_ones_i32 = nullptr;
    int cap = 0;

    void ensure(int max_n) {
        if (max_n <= cap) return;
        if (h_dims)     { aclrtFreeHost(h_dims);     h_dims = nullptr; }
        if (h_inv)      { aclrtFreeHost(h_inv);      h_inv = nullptr; }
        if (h_wb)       { aclrtFreeHost(h_wb);       h_wb = nullptr; }
        if (h_en)       { aclrtFreeHost(h_en);       h_en = nullptr; }
        if (h_cnt)      { aclrtFreeHost(h_cnt);      h_cnt = nullptr; }
        if (h_ones_i32) { aclrtFreeHost(h_ones_i32); h_ones_i32 = nullptr; }
        int c = (max_n < 64) ? 64 : max_n;
        aclrtMallocHost((void**)&h_dims,     (size_t)c * 4 * sizeof(float));
        aclrtMallocHost((void**)&h_inv,      (size_t)c * 8 * sizeof(float));
        aclrtMallocHost((void**)&h_wb,       (size_t)c * 8 * sizeof(float));
        aclrtMallocHost((void**)&h_en,       (size_t)c * sizeof(uint8_t));
        aclrtMallocHost((void**)&h_cnt,      sizeof(int32_t));
        aclrtMallocHost((void**)&h_ones_i32, (size_t)c * sizeof(int32_t));
        for (int i = 0; i < c; ++i) h_ones_i32[i] = 1;
        cap = c;
    }
};

constexpr int kRingSize = 8;
static PinnedRingSlot g_cuboid_ring[kRingSize];
static int g_cuboid_slot = 0;

static float* g_t1_meta_host = nullptr;
static uint8_t* g_ik_valid_host = nullptr;
static int g_ik_valid_cap = 0;
static float* g_t2_smg_host = nullptr;
static int g_t2_smg_cap = 0;
static uint8_t* g_succ_host = nullptr;
static int g_succ_cap = 0;
static uint8_t* g_flag_host = nullptr;
static int64_t* g_i64_host = nullptr;

inline void ensure_small_host_bufs(int succ_bytes = 64, int ik_valid_n = 64, int t2_floats = 1024) {
    if (!g_t1_meta_host) {
        aclrtMallocHost((void**)&g_t1_meta_host, 64 * sizeof(float));
    }
    if (!g_flag_host) {
        aclrtMallocHost((void**)&g_flag_host, 8 * sizeof(uint8_t));
    }
    if (!g_i64_host) {
        aclrtMallocHost((void**)&g_i64_host, 4 * sizeof(int64_t));
    }
    if (succ_bytes > g_succ_cap) {
        if (g_succ_host) { aclrtFreeHost(g_succ_host); g_succ_host = nullptr; }
        int c = std::max(256, succ_bytes);
        aclrtMallocHost((void**)&g_succ_host, (size_t)c);
        g_succ_cap = c;
    }
    if (ik_valid_n > g_ik_valid_cap) {
        if (g_ik_valid_host) { aclrtFreeHost(g_ik_valid_host); g_ik_valid_host = nullptr; }
        int c = std::max(64, ik_valid_n);
        aclrtMallocHost((void**)&g_ik_valid_host, (size_t)c);
        g_ik_valid_cap = c;
    }
    if (t2_floats > g_t2_smg_cap) {
        if (g_t2_smg_host) { aclrtFreeHost(g_t2_smg_host); g_t2_smg_host = nullptr; }
        int c = std::max(2048, t2_floats);
        aclrtMallocHost((void**)&g_t2_smg_host, (size_t)c * sizeof(float));
        g_t2_smg_cap = c;
    }
}

static PyObject* kAttrPose = nullptr;
static PyObject* kAttrDims = nullptr;
static PyObject* kAttrName = nullptr;

inline void ensure_py_keys() {
    if (!kAttrPose) kAttrPose = PyUnicode_InternFromString("pose");
    if (!kAttrDims) kAttrDims = PyUnicode_InternFromString("dims");
    if (!kAttrName) kAttrName = PyUnicode_InternFromString("name");
}

inline void read_floats_seq(PyObject* seq, int n, float* out) {
    if (PyList_CheckExact(seq)) {
        for (int i = 0; i < n; ++i) {
            out[i] = static_cast<float>(PyFloat_AsDouble(PyList_GET_ITEM(seq, i)));
        }
    } else if (PyTuple_CheckExact(seq)) {
        for (int i = 0; i < n; ++i) {
            out[i] = static_cast<float>(PyFloat_AsDouble(PyTuple_GET_ITEM(seq, i)));
        }
    } else {
        py::handle h(seq);
        py::sequence s = py::reinterpret_borrow<py::sequence>(h);
        for (int i = 0; i < n; ++i) {
            out[i] = s[i].cast<float>();
        }
    }
}

inline bool check_all_active_success(const uint8_t* succ_buf, int active_batch_size, int num_seeds) {
    for (int b = 0; b < active_batch_size; ++b) {
        const uint8_t* row = succ_buf + b * num_seeds;
        bool row_ok = false;
        for (int s = 0; s < num_seeds; ++s) {
            if (row[s] != 0) {
                row_ok = true;
                break;
            }
        }
        if (!row_ok) return false;
    }
    return true;
}

inline py::tuple make_3lists_from_flat(const float* buf, int B) {
    py::list l0(B), l1(B), l2(B);
    PyObject* p0 = l0.ptr();
    PyObject* p1 = l1.ptr();
    PyObject* p2 = l2.ptr();
    for (int i = 0; i < B; ++i) {
        PyList_SET_ITEM(p0, i, PyFloat_FromDouble(static_cast<double>(buf[i])));
        PyList_SET_ITEM(p1, i, PyFloat_FromDouble(static_cast<double>(buf[B + i])));
        PyList_SET_ITEM(p2, i, PyFloat_FromDouble(static_cast<double>(buf[2 * B + i])));
    }
    return py::make_tuple(l0, l1, l2);
}

} // namespace

py::list cpp_pack_cuboids_fast(
    py::list cuboids_py,
    at::Tensor dims_env,
    at::Tensor inv_pose_env,
    at::Tensor world_bounds_env,
    at::Tensor enable_env,
    at::Tensor count_env,
    int max_n,
    c10::optional<at::Tensor> obstacle_layers_env = c10::nullopt
) {
    ensure_py_keys();
    int n = static_cast<int>(PyList_GET_SIZE(cuboids_py.ptr()));
    if (n > max_n) {
        throw std::runtime_error("cpp_pack_cuboids_fast: num_cuboids > max_n");
    }

    int d_stride = static_cast<int>(dims_env.stride(0));
    int p_stride = static_cast<int>(inv_pose_env.stride(0));
    int w_stride = static_cast<int>(world_bounds_env.stride(0));

    g_cuboid_slot = (g_cuboid_slot + 1) & (kRingSize - 1);
    PinnedRingSlot& slot = g_cuboid_ring[g_cuboid_slot];
    slot.ensure(max_n);

    PyObject* names_list = PyList_New(max_n);
    float pose_tmp[7];
    float dims_tmp[3];

    for (int i = 0; i < n; ++i) {
        PyObject* cub = PyList_GET_ITEM(cuboids_py.ptr(), i);
        PyObject* py_pose = PyObject_GetAttr(cub, kAttrPose);
        PyObject* py_dims = PyObject_GetAttr(cub, kAttrDims);
        PyObject* py_name = PyObject_GetAttr(cub, kAttrName);

        read_floats_seq(py_pose, 7, pose_tmp);
        read_floats_seq(py_dims, 3, dims_tmp);
        Py_DECREF(py_pose);
        Py_DECREF(py_dims);
        PyList_SET_ITEM(names_list, i, py_name);

        float px = pose_tmp[0], py_v = pose_tmp[1], pz = pose_tmp[2];
        float qw = pose_tmp[3], qx = pose_tmp[4], qy = pose_tmp[5], qz = pose_tmp[6];
        float qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        float inv_qn = (qn > 1e-12f) ? (1.0f / qn) : 1.0f;
        float w = qw * inv_qn, x = qx * inv_qn, y = qy * inv_qn, z = qz * inv_qn;

        float r00 = 1.0f - 2.0f * (y * y + z * z);
        float r01 = 2.0f * (x * y - z * w);
        float r02 = 2.0f * (x * z + y * w);
        float r10 = 2.0f * (x * y + z * w);
        float r11 = 1.0f - 2.0f * (x * x + z * z);
        float r12 = 2.0f * (y * z - x * w);
        float r20 = 2.0f * (x * z - y * w);
        float r21 = 2.0f * (y * z + x * w);
        float r22 = 1.0f - 2.0f * (x * x + y * y);

        float ipx = -(r00 * px + r10 * py_v + r20 * pz);
        float ipy = -(r01 * px + r11 * py_v + r21 * pz);
        float ipz = -(r02 * px + r12 * py_v + r22 * pz);

        float* dp = slot.h_dims + i * d_stride;
        dp[0] = dims_tmp[0]; dp[1] = dims_tmp[1]; dp[2] = dims_tmp[2];
        if (d_stride > 3) dp[3] = 0.0f;

        float* pp = slot.h_inv + i * p_stride;
        pp[0] = ipx; pp[1] = ipy; pp[2] = ipz;
        pp[3] = w;   pp[4] = -x;  pp[5] = -y;  pp[6] = -z;
        if (p_stride > 7) pp[7] = 0.0f;

        float hx = 0.5f * dims_tmp[0];
        float hy = 0.5f * dims_tmp[1];
        float hz = 0.5f * dims_tmp[2];
        float ex = std::fabs(r00) * hx + std::fabs(r01) * hy + std::fabs(r02) * hz;
        float ey = std::fabs(r10) * hx + std::fabs(r11) * hy + std::fabs(r12) * hz;
        float ez = std::fabs(r20) * hx + std::fabs(r21) * hy + std::fabs(r22) * hz;

        float* wp = slot.h_wb + i * w_stride;
        wp[0] = px; wp[1] = py_v; wp[2] = pz; wp[3] = 0.0f;
        wp[4] = ex; wp[5] = ey;   wp[6] = ez; wp[7] = 0.0f;

        slot.h_en[i] = 1;
    }
    for (int i = n; i < max_n; ++i) {
        Py_INCREF(Py_None);
        PyList_SET_ITEM(names_list, i, Py_None);
        slot.h_en[i] = 0;
    }
    slot.h_cnt[0] = n;

    aclrtStream stream = get_cur_stream();
    if (obstacle_layers_env.has_value()) {
        aclrtMemcpyAsync(obstacle_layers_env.value().data_ptr(), (size_t)max_n * sizeof(int32_t),
                         slot.h_ones_i32, (size_t)max_n * sizeof(int32_t),
                         ACL_MEMCPY_HOST_TO_DEVICE, stream);
    }
    if (n > 0) {
        aclrtMemcpy2dAsync(dims_env.data_ptr(), (size_t)d_stride * sizeof(float),
                           slot.h_dims, (size_t)d_stride * sizeof(float),
                           3 * sizeof(float), (size_t)n,
                           ACL_MEMCPY_HOST_TO_DEVICE, stream);
        aclrtMemcpy2dAsync(inv_pose_env.data_ptr(), (size_t)p_stride * sizeof(float),
                           slot.h_inv, (size_t)p_stride * sizeof(float),
                           7 * sizeof(float), (size_t)n,
                           ACL_MEMCPY_HOST_TO_DEVICE, stream);
        aclrtMemcpyAsync(world_bounds_env.data_ptr(), (size_t)n * w_stride * sizeof(float),
                         slot.h_wb, (size_t)n * w_stride * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE, stream);
    }
    aclrtMemcpyAsync(enable_env.data_ptr(), (size_t)max_n * sizeof(uint8_t),
                     slot.h_en, (size_t)max_n * sizeof(uint8_t),
                     ACL_MEMCPY_HOST_TO_DEVICE, stream);
    aclrtMemcpyAsync(count_env.data_ptr(), sizeof(int32_t),
                     slot.h_cnt, sizeof(int32_t),
                     ACL_MEMCPY_HOST_TO_DEVICE, stream);

    return py::reinterpret_steal<py::list>(names_list);
}

void cpp_replay_graph(py::object g_obj) {
    c10::NoGradGuard no_grad;
    auto& g = g_obj.cast<c10_npu::NPUGraph&>();
    g.replay(); ++h2_replays;
}

static inline void copy_ik_valid_into(at::Tensor ik_valid_dst, py::object ik_valid_mask_obj, aclrtStream stream) {
    int G = static_cast<int>(ik_valid_dst.size(0));
    ensure_small_host_bufs(64, G, 256);
    if (ik_valid_mask_obj.is_none()) {
        std::memset(g_ik_valid_host, 1, (size_t)G);
        aclrtMemcpyAsync(ik_valid_dst.data_ptr(), (size_t)G, g_ik_valid_host, (size_t)G, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        return;
    }
    PyObject* raw = ik_valid_mask_obj.ptr();
    if (PyList_CheckExact(raw) || PyTuple_CheckExact(raw)) {
        Py_ssize_t len = PyList_CheckExact(raw) ? PyList_GET_SIZE(raw) : PyTuple_GET_SIZE(raw);
        bool any_true = false;
        for (int i = 0; i < G; ++i) {
            uint8_t v = 0;
            if (i < len) {
                PyObject* it = PyList_CheckExact(raw) ? PyList_GET_ITEM(raw, i) : PyTuple_GET_ITEM(raw, i);
                v = (PyObject_IsTrue(it) > 0) ? 1 : 0;
            }
            g_ik_valid_host[i] = v;
            any_true |= (v != 0);
        }
        if (!any_true) {
            std::memset(g_ik_valid_host, 1, (size_t)G);
        }
        aclrtMemcpyAsync(ik_valid_dst.data_ptr(), (size_t)G, g_ik_valid_host, (size_t)G, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        return;
    }
    at::Tensor t = ik_valid_mask_obj.cast<at::Tensor>().reshape({-1});
    int nv = std::min(static_cast<int>(t.numel()), G);
    if (nv > 0) {
        ik_valid_dst.slice(0, 0, nv).copy_(t.slice(0, 0, nv));
    }
    if (nv < G) {
        ik_valid_dst.slice(0, nv, G).fill_(false);
    }
}

py::tuple cpp_shortlist_t1_replay(
    py::object g_t1_obj,
    at::Tensor q_start_dst,
    at::Tensor q_start_src,
    at::Tensor ik_goals_dst,
    at::Tensor ik_goals_src,
    at::Tensor ik_valid_dst,
    at::Tensor t1_meta_dev,
    int n_meta,
    py::object ik_valid_mask_obj = py::none()
) {
    c10::NoGradGuard no_grad;
    ensure_small_host_bufs();
    aclrtStream stream = get_cur_stream();
    q_start_dst.copy_(q_start_src);
    int G_in = static_cast<int>(ik_goals_src.size(0));
    int G_dst = static_cast<int>(ik_goals_dst.size(0));
    if (G_in == G_dst) {
        ik_goals_dst.copy_(ik_goals_src);
    } else {
        int n_cp = std::min(G_in, G_dst);
        ik_goals_dst.slice(0, 0, n_cp).copy_(ik_goals_src.slice(0, 0, n_cp));
        if (G_in < G_dst && G_in > 0) {
            ik_goals_dst.slice(0, G_in, G_dst).copy_(ik_goals_src.slice(0, 0, 1).expand({G_dst - G_in, ik_goals_src.size(1)}));
        }
    }
    if (!ik_valid_mask_obj.is_none() || ik_valid_dst.defined()) {
        // When caller passes py::none(), caller may have already copied or wants all-ones; check bool
        copy_ik_valid_into(ik_valid_dst, ik_valid_mask_obj, stream);
    }
    auto& g_t1 = g_t1_obj.cast<c10_npu::NPUGraph&>();
    g_t1.replay(); ++h2_replays;
    aclrtMemcpyAsync(g_t1_meta_host, (size_t)n_meta * sizeof(float),
                     t1_meta_dev.data_ptr(), (size_t)n_meta * sizeof(float),
                     ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
    py::tuple out(n_meta);
    for (int i = 0; i < n_meta; ++i) {
        out[i] = py::float_(g_t1_meta_host[i]);
    }
    return out;
}

py::tuple cpp_shortlist_t2_replay(
    py::object g_t2_obj,
    at::Tensor q_start_dst,
    at::Tensor q_start_src,
    at::Tensor ik_goals_dst,
    at::Tensor ik_goals_src,
    at::Tensor out_smg_dev
) {
    c10::NoGradGuard no_grad;
    int B = static_cast<int>(out_smg_dev.size(1));
    int n_floats = 3 * B;
    ensure_small_host_bufs(64, 64, n_floats);
    q_start_dst.copy_(q_start_src);
    int G_in = static_cast<int>(ik_goals_src.size(0));
    int G_dst = static_cast<int>(ik_goals_dst.size(0));
    if (G_in == G_dst) {
        ik_goals_dst.copy_(ik_goals_src);
    } else {
        int n_cp = std::min(G_in, G_dst);
        ik_goals_dst.slice(0, 0, n_cp).copy_(ik_goals_src.slice(0, 0, n_cp));
        if (G_in < G_dst && G_in > 0) {
            ik_goals_dst.slice(0, G_in, G_dst).copy_(ik_goals_src.slice(0, 0, 1).expand({G_dst - G_in, ik_goals_src.size(1)}));
        }
    }
    g_t2_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;
    aclrtStream stream = get_cur_stream();
    aclrtMemcpyAsync(g_t2_smg_host, (size_t)n_floats * sizeof(float),
                     out_smg_dev.data_ptr(), (size_t)n_floats * sizeof(float),
                     ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
    return make_3lists_from_flat(g_t2_smg_host, B);
}

py::tuple cpp_shortlist_exact_top_replay(
    py::object g_top_obj,
    at::Tensor q_top_dst,
    at::Tensor q_cand,
    at::Tensor pool_idx,
    at::Tensor out_top_smg_dev
) {
    c10::NoGradGuard no_grad;
    int B_top = static_cast<int>(out_top_smg_dev.size(1));
    int n_floats = 3 * B_top;
    ensure_small_host_bufs(64, 64, n_floats);
    q_top_dst.copy_(q_cand.index_select(0, pool_idx));
    g_top_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;
    aclrtStream stream = get_cur_stream();
    aclrtMemcpyAsync(g_t2_smg_host, (size_t)n_floats * sizeof(float),
                     out_top_smg_dev.data_ptr(), (size_t)n_floats * sizeof(float),
                     ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
    return make_3lists_from_flat(g_t2_smg_host, B_top);
}

int64_t cpp_ik_eval_replay(
    py::object g_ik_obj,
    std::vector<at::Tensor> dst_list,
    std::vector<at::Tensor> src_list,
    at::Tensor nz_out
) {
    c10::NoGradGuard no_grad;
    ensure_small_host_bufs();
    const size_t n = dst_list.size();
    for (size_t i = 0; i < n; ++i) {
        dst_list[i].copy_(src_list[i]);
    }
    g_ik_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;
    aclrtStream stream = get_cur_stream();
    aclrtMemcpyAsync(g_i64_host, sizeof(int64_t), nz_out.data_ptr(), sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
    return g_i64_host[0];
}

void cpp_preopt_proc_dispatch(
    py::object g_preopt_obj,
    std::vector<at::Tensor> dst_list,
    std::vector<at::Tensor> src_list,
    py::object g_proc_obj,
    at::Tensor proc_in_act,
    at::Tensor preopt_out_act,
    at::Tensor proc_in_use_ext_dt,
    at::Tensor b_false
) {
    c10::NoGradGuard no_grad;
    const size_t n = dst_list.size();
    for (size_t i = 0; i < n; ++i) {
        dst_list[i].copy_(src_list[i]);
    }
    g_preopt_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;
    proc_in_act.copy_(preopt_out_act);
    proc_in_use_ext_dt.copy_(b_false);
    g_proc_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;
}

void cpp_proc_replay(
    py::object g_proc_obj,
    at::Tensor proc_in_act,
    at::Tensor actions,
    at::Tensor proc_in_use_ext_dt,
    at::Tensor proc_in_ext_dt,
    c10::optional<at::Tensor> ext_dt,
    at::Tensor b_true,
    at::Tensor b_false
) {
    c10::NoGradGuard no_grad;
    proc_in_act.copy_(actions);
    if (ext_dt.has_value()) {
        proc_in_ext_dt.copy_(ext_dt.value());
        proc_in_use_ext_dt.copy_(b_true);
    } else {
        proc_in_use_ext_dt.copy_(b_false);
    }
    g_proc_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;
}

int cpp_trajopt_chunk_loop(
    py::object g_opt_iters_obj,
    py::object g_proc_obj,
    py::object g_rp_masked_obj,
    at::Tensor proc_in_act,
    at::Tensor opt_act_buf,
    at::Tensor proc_in_use_ext_dt,
    at::Tensor b_false,
    at::Tensor rp_success_buf,
    int active_batch_size,
    int max_chunks
) {
    c10::NoGradGuard no_grad;
    int bs = static_cast<int>(rp_success_buf.size(0));
    int ns = static_cast<int>(rp_success_buf.size(1));
    int succ_bytes = bs * ns;
    ensure_small_host_bufs(succ_bytes);
    auto& g_opt = g_opt_iters_obj.cast<c10_npu::NPUGraph&>();
    auto& g_proc = g_proc_obj.cast<c10_npu::NPUGraph&>();
    auto& g_rp = g_rp_masked_obj.cast<c10_npu::NPUGraph&>();
    aclrtStream stream = get_cur_stream();

    int chunks_ran = 0;
    for (int c = 0; c < max_chunks; ++c) {
        g_opt.replay(); ++h2_replays;
        proc_in_act.copy_(opt_act_buf);
        proc_in_use_ext_dt.copy_(b_false);
        g_proc.replay(); ++h2_replays;
        g_rp.replay(); ++h2_replays;
        chunks_ran++;

        aclrtMemcpyAsync(g_succ_host, (size_t)succ_bytes, rp_success_buf.data_ptr(), (size_t)succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtSynchronizeStream(stream);
        if (check_all_active_success(g_succ_host, active_batch_size, ns)) {
            break;
        }
    }
    return chunks_ran;
}

py::tuple cpp_trajopt_solve_loop(
    py::object g_preopt_obj,
    std::vector<at::Tensor> pre_dst,
    std::vector<at::Tensor> pre_src,
    py::object g_proc_obj,
    at::Tensor proc_in_act,
    at::Tensor preopt_out_act,
    at::Tensor proc_in_use_ext_dt,
    at::Tensor b_false,
    py::object g_rp_init_obj,
    at::Tensor rp_init_any_dev,
    py::object g_opt_iters_obj,
    std::vector<at::Tensor> pre_opt_in_tensors,
    std::vector<at::Tensor> pre_opt_out_tensors,
    std::vector<at::Tensor> opt_in_tensors,
    std::vector<at::Tensor> opt_out_tensors,
    at::Tensor opt_act_buf,
    py::object g_rp_masked_obj,
    at::Tensor rp_masked_imp_dev,
    at::Tensor rp_success_buf,
    int active_batch_size,
    int max_cont_chunks
) {
    c10::NoGradGuard no_grad;
    int bs = static_cast<int>(rp_success_buf.size(0));
    int ns = static_cast<int>(rp_success_buf.size(1));
    int succ_bytes = bs * ns;
    ensure_small_host_bufs(succ_bytes);
    aclrtStream stream = get_cur_stream();

    // Chunk 0: preopt (_prepare_initial_iteration_state + _opt_iters) -> proc -> rp._initial_update_graph
    for (size_t i = 0; i < pre_dst.size(); ++i) {
        pre_dst[i].copy_(pre_src[i]);
    }
    g_preopt_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;

    proc_in_act.copy_(preopt_out_act);
    proc_in_use_ext_dt.copy_(b_false);
    g_proc_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;
    g_rp_init_obj.cast<c10_npu::NPUGraph&>().replay(); ++h2_replays;

    aclrtMemcpyAsync(g_flag_host, 1, rp_init_any_dev.data_ptr(), 1, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtMemcpyAsync(g_succ_host, (size_t)succ_bytes, rp_success_buf.data_ptr(), (size_t)succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);

    int chunks_ran = 1;
    bool any_success = (g_flag_host[0] != 0);
    bool all_active_ok = check_all_active_success(g_succ_host, active_batch_size, ns);

    if (!all_active_ok && max_cont_chunks > 0) {
        auto& g_opt = g_opt_iters_obj.cast<c10_npu::NPUGraph&>();
        auto& g_proc = g_proc_obj.cast<c10_npu::NPUGraph&>();
        auto& g_rp_m = g_rp_masked_obj.cast<c10_npu::NPUGraph&>();
        const size_t n_pre_opt = pre_opt_in_tensors.size();
        const size_t n_opt = opt_in_tensors.size();
        for (int c = 0; c < max_cont_chunks; ++c) {
            if (c == 0) {
                for (size_t k = 0; k < n_pre_opt; ++k) {
                    pre_opt_in_tensors[k].copy_(pre_opt_out_tensors[k]);
                }
            } else {
                for (size_t k = 0; k < n_opt; ++k) {
                    opt_in_tensors[k].copy_(opt_out_tensors[k]);
                }
            }
            g_opt.replay(); ++h2_replays;
            proc_in_act.copy_(opt_act_buf);
            // proc_in_use_ext_dt remains b_false
            g_proc.replay(); ++h2_replays;
            g_rp_m.replay(); ++h2_replays;
            chunks_ran++;

            aclrtMemcpyAsync(g_flag_host, 1, rp_masked_imp_dev.data_ptr(), 1, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtMemcpyAsync(g_succ_host, (size_t)succ_bytes, rp_success_buf.data_ptr(), (size_t)succ_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
            aclrtSynchronizeStream(stream);

            if (g_flag_host[0] != 0) {
                any_success = true;
            }
            all_active_ok = check_all_active_success(g_succ_host, active_batch_size, ns);
            if (all_active_ok) {
                break;
            }
        }
    }
    return py::make_tuple(chunks_ran, any_success, all_active_ok);
}

PYBIND11_MODULE(p6a_cpp_trajopt, m) {
    m.def("h2_counts", [](){return py::make_tuple(h2_captures,h2_replays);});
    m.def("cpp_pack_cuboids_fast", &cpp_pack_cuboids_fast,
          py::arg("cuboids_py"), py::arg("dims_env"), py::arg("inv_pose_env"),
          py::arg("world_bounds_env"), py::arg("enable_env"), py::arg("count_env"),
          py::arg("max_n"), py::arg("obstacle_layers_env") = py::none());
    m.def("cpp_replay_graph", &cpp_replay_graph);
    m.def("cpp_shortlist_t1_replay", &cpp_shortlist_t1_replay,
          py::arg("g_t1_obj"), py::arg("q_start_dst"), py::arg("q_start_src"),
          py::arg("ik_goals_dst"), py::arg("ik_goals_src"), py::arg("ik_valid_dst"),
          py::arg("t1_meta_dev"), py::arg("n_meta"), py::arg("ik_valid_mask_obj") = py::none());
    m.def("cpp_shortlist_t2_replay", &cpp_shortlist_t2_replay);
    m.def("cpp_shortlist_exact_top_replay", &cpp_shortlist_exact_top_replay);
    m.def("cpp_ik_eval_replay", &cpp_ik_eval_replay);
    m.def("cpp_preopt_proc_dispatch", &cpp_preopt_proc_dispatch);
    m.def("cpp_proc_replay", &cpp_proc_replay);
    m.def("cpp_trajopt_chunk_loop", &cpp_trajopt_chunk_loop);
    m.def("cpp_trajopt_solve_loop", &cpp_trajopt_solve_loop);
}
