static unsigned long long h2_captures = 0, h2_replays = 0;
#include <acl/acl.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

inline aclrtStream get_cur_stream() {
    return c10_npu::getCurrentNPUStream().stream(true);
}

struct PinnedHostBufs {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool inited = false;

    void ensure(size_t need_bytes) {
        if (inited && bytes >= need_bytes) return;
        if (inited && ptr != nullptr) {
            aclrtFreeHost(ptr);
            ptr = nullptr;
            bytes = 0;
            inited = false;
        }
        size_t alloc_sz = std::max<size_t>(need_bytes, 64 * 1024);
        aclError err = aclrtMallocHost(&ptr, alloc_sz);
        if (err != ACL_ERROR_NONE) {
            throw std::runtime_error("aclrtMallocHost failed in p6h_cpp_prm");
        }
        bytes = alloc_sz;
        inited = true;
    }
};

PinnedHostBufs g_host;

// Exact match to CubePlanFrontierPRM._build_and_search edge selection in C++
py::tuple cpp_prm_build_edges(
    at::Tensor V_nodes,
    int64_t G,
    std::vector<int> gv_mask,
    int64_t k_nn,
    int64_t max_edges,
    int64_t n_old,
    at::Tensor dmat_prev,
    std::vector<int64_t> existing_u,
    std::vector<int64_t> existing_v,
    std::vector<int64_t> c_start_idx,
    std::vector<int64_t> c_goal_idx,
    bool skip_internal = false,
    bool is_incremental = false
) {
    if (!V_nodes.is_cpu() || V_nodes.dtype() != at::kFloat) {
        throw std::runtime_error("V_nodes must be CPU float32");
    }
    auto V_c = V_nodes.contiguous();
    int64_t V = V_c.size(0);
    int64_t D = V_c.size(1);
    const float* Vp = V_c.data_ptr<float>();

    auto dmat_t = at::empty({V, V}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    float* dm = dmat_t.data_ptr<float>();

    if (n_old > 0 && dmat_prev.defined() && dmat_prev.numel() > 0) {
        auto dp_c = dmat_prev.contiguous();
        const float* dp = dp_c.data_ptr<float>();
        for (int64_t i = 0; i < n_old; ++i) {
            std::memcpy(dm + i * V, dp + i * n_old, static_cast<size_t>(n_old) * sizeof(float));
        }
        for (int64_t i = n_old; i < V; ++i) {
            const float* xi = Vp + i * D;
            for (int64_t j = 0; j < V; ++j) {
                const float* xj = Vp + j * D;
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) {
                    double diff = static_cast<double>(xi[d]) - static_cast<double>(xj[d]);
                    s += diff * diff;
                }
                float dist = static_cast<float>(std::sqrt(s));
                dm[i * V + j] = dist;
                dm[j * V + i] = dist;
            }
        }
    } else {
        for (int64_t i = 0; i < V; ++i) {
            const float* xi = Vp + i * D;
            dm[i * V + i] = 1.0e9f;
            for (int64_t j = i + 1; j < V; ++j) {
                const float* xj = Vp + j * D;
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) {
                    double diff = static_cast<double>(xi[d]) - static_cast<double>(xj[d]);
                    s += diff * diff;
                }
                float dist = static_cast<float>(std::sqrt(s));
                dm[i * V + j] = dist;
                dm[j * V + i] = dist;
            }
        }
    }
    for (int64_t i = 0; i < V; ++i) dm[i * V + i] = 1.0e9f;

    std::vector<uint8_t> seen(static_cast<size_t>(V * V), 0);
    for (size_t i = 0; i < existing_u.size(); ++i) {
        int64_t u = existing_u[i], v = existing_v[i];
        if (u >= 0 && u < V && v >= 0 && v < V) {
            if (u > v) std::swap(u, v);
            seen[static_cast<size_t>(u * V + v)] = 1;
        }
    }

    int64_t max_total = 2 * max_edges;
    std::vector<int64_t> eu;
    std::vector<int64_t> ev;
    eu.reserve(static_cast<size_t>(max_total));
    ev.reserve(static_cast<size_t>(max_total));

    auto add_e = [&](int64_t u, int64_t v) -> bool {
        if (u == v) return false;
        int64_t a = u < v ? u : v;
        int64_t b = u < v ? v : u;
        if (seen[static_cast<size_t>(a * V + b)]) return false;
        seen[static_cast<size_t>(a * V + b)] = 1;
        eu.push_back(a);
        ev.push_back(b);
        return static_cast<int64_t>(eu.size()) >= max_total;
    };

    std::vector<int64_t> idx(static_cast<size_t>(V));

    if (!is_incremental) {
        // Direct start -> valid goals
        for (int64_t g = 0; g < G; ++g) {
            if (g < static_cast<int64_t>(gv_mask.size()) && gv_mask[g]) {
                if (add_e(0, 1 + g)) goto done_edges;
            }
        }
        // k_root = min(24, V - 1) from start (skip if skip_internal=True and start edges already cached)
        if (!skip_internal && static_cast<int64_t>(eu.size()) < max_total && V > 1) {
            int64_t k_root = std::min<int64_t>(24, V - 1);
            for (int64_t j = 0; j < V; ++j) idx[j] = j;
            const float* row0 = dm;
            std::nth_element(idx.begin(), idx.begin() + k_root, idx.end(),
                             [row0](int64_t a, int64_t b) { return row0[a] < row0[b]; });
            std::sort(idx.begin(), idx.begin() + k_root,
                      [row0](int64_t a, int64_t b) { return row0[a] < row0[b]; });
            for (int64_t t = 0; t < k_root; ++t) {
                if (add_e(0, idx[t])) goto done_edges;
            }
        }
        // k_g = min(16, V - 1) from each valid goal
        if (static_cast<int64_t>(eu.size()) < max_total && V > 1) {
            int64_t k_g = std::min<int64_t>(16, V - 1);
            for (int64_t g = 0; g < G; ++g) {
                if (g >= static_cast<int64_t>(gv_mask.size()) || !gv_mask[g]) continue;
                for (int64_t j = 0; j < V; ++j) idx[j] = j;
                const float* rowg = dm + (1 + g) * V;
                std::nth_element(idx.begin(), idx.begin() + k_g, idx.end(),
                                 [rowg](int64_t a, int64_t b) { return rowg[a] < rowg[b]; });
                std::sort(idx.begin(), idx.begin() + k_g,
                          [rowg](int64_t a, int64_t b) { return rowg[a] < rowg[b]; });
                for (int64_t t = 0; t < k_g; ++t) {
                    if (add_e(1 + g, idx[t])) goto done_edges;
                }
            }
        }
    } else if (V > n_old) {
        // Wave 2/3 bridge wiring to c_start_idx and c_goal_idx (smaller frontier first, ka=3 vs 2)
        auto wire_anc = [&](const std::vector<int64_t>& anc, int64_t ka_req, int64_t budget) {
            if (anc.empty()) return;
            int64_t ka = std::min<int64_t>(ka_req, static_cast<int64_t>(anc.size()));
            std::vector<std::tuple<float, int64_t, int64_t>> cands;
            cands.reserve(static_cast<size_t>((V - n_old) * ka));
            std::vector<std::pair<float, int64_t>> tmp(anc.size());
            for (int64_t u = n_old; u < V; ++u) {
                const float* row = dm + u * V;
                for (size_t a = 0; a < anc.size(); ++a) {
                    tmp[a] = {row[anc[a]], anc[a]};
                }
                std::nth_element(tmp.begin(), tmp.begin() + ka, tmp.end(),
                                 [](const auto& x, const auto& y) { return x.first < y.first; });
                for (int64_t t = 0; t < ka; ++t) {
                    cands.emplace_back(tmp[t].first, u, tmp[t].second);
                }
            }
            std::sort(cands.begin(), cands.end(),
                      [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
            for (const auto& c : cands) {
                add_e(std::get<1>(c), std::get<2>(c));
                if (static_cast<int64_t>(eu.size()) >= budget) break;
            }
        };
        if (c_goal_idx.size() <= c_start_idx.size()) {
            wire_anc(c_goal_idx, 3, max_total / 3);
            wire_anc(c_start_idx, 2, (2 * max_total) / 3);
        } else {
            wire_anc(c_start_idx, 3, max_total / 3);
            wire_anc(c_goal_idx, 2, (2 * max_total) / 3);
        }
    }

    // Internal vertices [base_u, V): k_use = min(k_nn, V-1), globally sorted by edge distance!
    if (!skip_internal && static_cast<int64_t>(eu.size()) < max_total) {
        int64_t base_u = std::max<int64_t>(1 + G, is_incremental ? n_old : 0);
        if (V > base_u) {
            int64_t k_use = std::min<int64_t>(k_nn, V - 1);
            std::vector<std::tuple<float, int64_t, int64_t>> cands;
            cands.reserve(static_cast<size_t>((V - base_u) * k_use));
            for (int64_t u = base_u; u < V; ++u) {
                for (int64_t j = 0; j < V; ++j) idx[j] = j;
                const float* row = dm + u * V;
                std::nth_element(idx.begin(), idx.begin() + k_use, idx.end(),
                                 [row](int64_t a, int64_t b) { return row[a] < row[b]; });
                for (int64_t t = 0; t < k_use; ++t) {
                    int64_t v = idx[t];
                    cands.emplace_back(row[v], u, v);
                }
            }
            std::sort(cands.begin(), cands.end(),
                      [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
            for (const auto& c : cands) {
                if (add_e(std::get<1>(c), std::get<2>(c))) goto done_edges;
            }
        }
    }

done_edges:
    int64_t E = static_cast<int64_t>(eu.size());
    auto eu_t = at::empty({E}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    auto ev_t = at::empty({E}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    if (E > 0) {
        std::memcpy(eu_t.data_ptr<int64_t>(), eu.data(), static_cast<size_t>(E) * sizeof(int64_t));
        std::memcpy(ev_t.data_ptr<int64_t>(), ev.data(), static_cast<size_t>(E) * sizeof(int64_t));
    }
    return py::make_tuple(dmat_t, eu_t, ev_t);
}

void run_dijkstra_cpp(
    int64_t V,
    const std::vector<std::vector<std::pair<int32_t, float>>>& adj,
    const std::vector<int64_t>& sources,
    std::vector<float>& dist,
    std::vector<int64_t>& parent
) {
    dist.assign(static_cast<size_t>(V), 1.0e9f);
    parent.assign(static_cast<size_t>(V), -1);
    using P = std::pair<float, int32_t>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    for (int64_t s : sources) {
        if (s >= 0 && s < V) {
            dist[static_cast<size_t>(s)] = 0.0f;
            pq.emplace(0.0f, static_cast<int32_t>(s));
        }
    }
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[static_cast<size_t>(u)]) continue;
        for (const auto& [v, w] : adj[static_cast<size_t>(u)]) {
            float nd = d + w;
            if (nd < dist[static_cast<size_t>(v)]) {
                dist[static_cast<size_t>(v)] = nd;
                parent[static_cast<size_t>(v)] = u;
                pq.emplace(nd, v);
            }
        }
    }
}

py::tuple cpp_prm_dijkstra(
    int64_t V,
    std::vector<int64_t> edge_u,
    std::vector<int64_t> edge_v,
    std::vector<float> edge_w,
    std::vector<int64_t> sources
) {
    std::vector<std::vector<std::pair<int32_t, float>>> adj(static_cast<size_t>(V));
    for (size_t i = 0; i < edge_u.size(); ++i) {
        int32_t u = static_cast<int32_t>(edge_u[i]);
        int32_t v = static_cast<int32_t>(edge_v[i]);
        float w = edge_w[i];
        if (u >= 0 && u < V && v >= 0 && v < V) {
            adj[u].emplace_back(v, w);
            adj[v].emplace_back(u, w);
        }
    }
    std::vector<float> dist;
    std::vector<int64_t> parent;
    run_dijkstra_cpp(V, adj, sources, dist, parent);
    return py::make_tuple(dist, parent);
}

py::tuple cpp_prm_eval_chunks_and_search(
    py::object g_edge_obj,
    at::Tensor euv_buf,
    at::Tensor edge_ok_out,
    at::Tensor edge_u_cpu,
    at::Tensor edge_v_cpu,
    at::Tensor dmat_cpu,
    int64_t V,
    int64_t G,
    std::vector<int> gv_mask,
    int64_t max_edges,
    std::vector<int64_t> init_ok_u,
    std::vector<int64_t> init_ok_v,
    std::vector<float> init_ok_w
) {
    c10::NoGradGuard no_grad;
    g_host.ensure(static_cast<size_t>(max_edges) * 4 + 4096);
    uint8_t* h_ok = reinterpret_cast<uint8_t*>(g_host.ptr);

    auto& g_edge = g_edge_obj.cast<c10_npu::NPUGraph&>();
    int64_t E = edge_u_cpu.numel();
    const int64_t* eup = edge_u_cpu.contiguous().data_ptr<int64_t>();
    const int64_t* evp = edge_v_cpu.contiguous().data_ptr<int64_t>();
    const float* dm = dmat_cpu.contiguous().data_ptr<float>();

    std::vector<std::vector<std::pair<int32_t, float>>> adj(static_cast<size_t>(V));
    std::vector<int64_t> out_u = init_ok_u;
    std::vector<int64_t> out_v = init_ok_v;
    std::vector<float> out_w = init_ok_w;
    for (size_t i = 0; i < init_ok_u.size(); ++i) {
        int32_t u = static_cast<int32_t>(init_ok_u[i]);
        int32_t v = static_cast<int32_t>(init_ok_v[i]);
        float w = init_ok_w[i];
        adj[u].emplace_back(v, w);
        adj[v].emplace_back(u, w);
    }

    auto cpu_euv = at::empty({2, max_edges}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    int64_t* cu_dst = cpu_euv.data_ptr<int64_t>();
    int64_t* cv_dst = cu_dst + max_edges;

    std::vector<float> dist(static_cast<size_t>(V), 1.0e9f);
    std::vector<int64_t> parent(static_cast<size_t>(V), -1);
    std::vector<bool> succ(static_cast<size_t>(G), false);
    std::vector<int64_t> sources = {0};

    if (E == 0) {
        run_dijkstra_cpp(V, adj, sources, dist, parent);
        for (int64_t g = 0; g < G; ++g) {
            succ[g] = (dist[1 + g] < 5.0e8f) && (g < static_cast<int64_t>(gv_mask.size()) && gv_mask[g]);
        }
    } else {
        for (int64_t cs = 0; cs < E; cs += max_edges) {
            int64_t ce = std::min<int64_t>(cs + max_edges, E);
            int64_t n_ch = ce - cs;
            for (int64_t k = 0; k < n_ch; ++k) {
                cu_dst[k] = eup[cs + k];
                cv_dst[k] = evp[cs + k];
            }
            for (int64_t k = n_ch; k < max_edges; ++k) {
                cu_dst[k] = eup[cs];
                cv_dst[k] = evp[cs];
            }
            euv_buf.copy_(cpu_euv);
            g_edge.replay(); ++h2_replays;
            aclrtStream stream = get_cur_stream();
            aclrtMemcpyAsync(
                h_ok, static_cast<size_t>(n_ch) * sizeof(uint8_t),
                edge_ok_out.data_ptr(), static_cast<size_t>(n_ch) * sizeof(uint8_t),
                ACL_MEMCPY_DEVICE_TO_HOST, stream
            );
            aclrtSynchronizeStream(stream);

            for (int64_t k = 0; k < n_ch; ++k) {
                if (h_ok[k]) {
                    int32_t u = static_cast<int32_t>(cu_dst[k]);
                    int32_t v = static_cast<int32_t>(cv_dst[k]);
                    float w = dm[static_cast<size_t>(u) * V + v];
                    adj[u].emplace_back(v, w);
                    adj[v].emplace_back(u, w);
                    out_u.push_back(u);
                    out_v.push_back(v);
                    out_w.push_back(w);
                }
            }
            run_dijkstra_cpp(V, adj, sources, dist, parent);
            bool any_ok = false;
            for (int64_t g = 0; g < G; ++g) {
                bool ok = (dist[1 + g] < 5.0e8f) && (g < static_cast<int64_t>(gv_mask.size()) && gv_mask[g]);
                succ[g] = ok;
                any_ok = any_ok || ok;
            }
            if (any_ok) break;
        }
    }

    return py::make_tuple(out_u, out_v, out_w, dist, parent, succ);
}

py::tuple cpp_rrt_growth_loop(
    py::object g0_obj,
    py::object g1_obj,
    at::Tensor in_prop_0,
    at::Tensor in_prop_1,
    at::Tensor proposals_all,
    at::Tensor query_active,
    at::Tensor conn_indices,
    at::Tensor start_counts,
    at::Tensor goal_counts,
    int64_t B,
    int64_t iteration_budget,
    int64_t check_stride,
    std::vector<uint8_t> init_active,
    std::vector<int> group_ids,
    std::vector<uint8_t> group_valid
) {
    c10::NoGradGuard no_grad;
    size_t need = static_cast<size_t>(B) * 64 + 512;
    g_host.ensure(need);
    uint8_t* base = reinterpret_cast<uint8_t*>(g_host.ptr);
    uint8_t* h_qa = base;
    size_t off1 = (static_cast<size_t>(B) + 63) & ~size_t(63);
    uint8_t* h_conn_raw = base + off1;
    size_t off2 = off1 + ((static_cast<size_t>(B) * 16 + 63) & ~size_t(63));
    uint8_t* h_sc_raw = base + off2;
    size_t off3 = off2 + ((static_cast<size_t>(B) * 8 + 63) & ~size_t(63));
    uint8_t* h_gc_raw = base + off3;

    auto& g0 = g0_obj.cast<c10_npu::NPUGraph&>();
    auto& g1 = g1_obj.cast<c10_npu::NPUGraph&>();

    std::vector<uint8_t> cur_active = init_active;
    std::vector<uint8_t> g_solved(group_valid.size(), 0);
    std::vector<int64_t> lane_solve_iter(static_cast<size_t>(B), -1);

    int64_t T = std::min<int64_t>(iteration_budget, proposals_all.size(0));
    int64_t stride = std::max<int64_t>(1, check_stride);
    int64_t growth_steps = 0;

    bool conn_is_i64 = (conn_indices.scalar_type() == at::kLong);
    bool cnt_is_i64 = (start_counts.scalar_type() == at::kLong);

    for (int64_t it = 0; it < T; ++it) {
        if ((it & 1) == 0) {
            in_prop_0.copy_(proposals_all.select(0, it));
            g0.replay(); ++h2_replays;
        } else {
            in_prop_1.copy_(proposals_all.select(0, it));
            g1.replay(); ++h2_replays;
        }
        growth_steps = it + 1;

        bool do_check = (((it + 1) % stride) == 0) || (it + 1 == T);
        if (!do_check) continue;

        aclrtStream stream = get_cur_stream();
        aclrtMemcpyAsync(h_qa, static_cast<size_t>(B), query_active.data_ptr(), static_cast<size_t>(B),
                         ACL_MEMCPY_DEVICE_TO_HOST, stream);
        aclrtSynchronizeStream(stream);

        bool any_still_active = false;
        for (int64_t b = 0; b < B; ++b) {
            if (cur_active[b] && !h_qa[b]) {
                cur_active[b] = 0;
                lane_solve_iter[b] = it + 1;
                int gid = group_ids[b];
                if (gid >= 0 && gid < static_cast<int>(g_solved.size())) {
                    g_solved[gid] = 1;
                }
            }
            if (cur_active[b]) any_still_active = true;
        }
        bool all_valid_solved = true;
        for (size_t g = 0; g < group_valid.size(); ++g) {
            if (group_valid[g] && !g_solved[g]) {
                all_valid_solved = false;
                break;
            }
        }
        if (all_valid_solved || !any_still_active) {
            break;
        }
    }

    aclrtStream stream = get_cur_stream();
    size_t conn_bytes = static_cast<size_t>(B * 2) * (conn_is_i64 ? 8 : 4);
    size_t cnt_bytes = static_cast<size_t>(B) * (cnt_is_i64 ? 8 : 4);
    aclrtMemcpyAsync(h_qa, static_cast<size_t>(B), query_active.data_ptr(), static_cast<size_t>(B),
                     ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtMemcpyAsync(h_conn_raw, conn_bytes, conn_indices.data_ptr(), conn_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtMemcpyAsync(h_sc_raw, cnt_bytes, start_counts.data_ptr(), cnt_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtMemcpyAsync(h_gc_raw, cnt_bytes, goal_counts.data_ptr(), cnt_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);

    std::vector<int64_t> conn_out(static_cast<size_t>(B * 2));
    std::vector<int64_t> sc_out(static_cast<size_t>(B));
    std::vector<int64_t> gc_out(static_cast<size_t>(B));
    std::vector<uint8_t> qa_out(static_cast<size_t>(B));
    for (int64_t b = 0; b < B; ++b) {
        qa_out[b] = h_qa[b];
        if (conn_is_i64) {
            const int64_t* p = reinterpret_cast<const int64_t*>(h_conn_raw);
            conn_out[2 * b] = p[2 * b];
            conn_out[2 * b + 1] = p[2 * b + 1];
        } else {
            const int32_t* p = reinterpret_cast<const int32_t*>(h_conn_raw);
            conn_out[2 * b] = p[2 * b];
            conn_out[2 * b + 1] = p[2 * b + 1];
        }
        if (cnt_is_i64) {
            sc_out[b] = reinterpret_cast<const int64_t*>(h_sc_raw)[b];
            gc_out[b] = reinterpret_cast<const int64_t*>(h_gc_raw)[b];
        } else {
            sc_out[b] = reinterpret_cast<const int32_t*>(h_sc_raw)[b];
            gc_out[b] = reinterpret_cast<const int32_t*>(h_gc_raw)[b];
        }
    }

    return py::make_tuple(growth_steps, conn_out, sc_out, gc_out, qa_out, lane_solve_iter);
}


at::Tensor cpp_prm_shortcut_dp_interp(
    std::vector<std::vector<int64_t>> path_seqs,
    std::vector<int> valid_mask,
    at::Tensor V_nodes,
    std::vector<int64_t> chord_g,
    std::vector<int64_t> chord_i,
    std::vector<int64_t> chord_j,
    std::vector<uint8_t> chord_ok,
    int64_t interp_steps
) {
    auto V_c = V_nodes.contiguous();
    int64_t G = static_cast<int64_t>(path_seqs.size());
    int64_t D = V_c.size(1);
    const float* Vp = V_c.data_ptr<float>();

    auto out_t = at::zeros({G, interp_steps, D}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    float* op = out_t.data_ptr<float>();

    // Build per-goal chord lookup
    std::vector<std::vector<std::pair<int64_t, int64_t>>> g_chords(static_cast<size_t>(G));
    for (size_t k = 0; k < chord_ok.size(); ++k) {
        if (chord_ok[k]) {
            int64_t g = chord_g[k];
            if (g >= 0 && g < G) {
                g_chords[g].emplace_back(chord_i[k], chord_j[k]);
            }
        }
    }

    for (int64_t g = 0; g < G; ++g) {
        const float* qs0 = Vp + 0 * D;
        const float* qgg = Vp + (1 + g) * D;
        float* dst = op + g * interp_steps * D;

        if (!valid_mask[g] || path_seqs[g].empty()) {
            for (int64_t t = 0; t < interp_steps; ++t) {
                float alpha = (interp_steps > 1) ? static_cast<float>(t) / static_cast<float>(interp_steps - 1) : 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    dst[t * D + d] = qs0[d] + alpha * (qgg[d] - qs0[d]);
                }
            }
            continue;
        }

        const auto& seq = path_seqs[g];
        int64_t L = static_cast<int64_t>(seq.size());
        std::vector<int64_t> keep;
        if (L > 2) {
            std::vector<std::vector<uint8_t>> has_chord(static_cast<size_t>(L), std::vector<uint8_t>(static_cast<size_t>(L), 0));
            for (const auto& pr : g_chords[g]) {
                if (pr.first >= 0 && pr.first < L && pr.second > pr.first && pr.second < L) {
                    has_chord[pr.first][pr.second] = 1;
                }
            }
            std::vector<double> dp(static_cast<size_t>(L), 1.0e18);
            std::vector<int64_t> prv(static_cast<size_t>(L), -1);
            dp[0] = 0.0;
            for (int64_t i = 0; i < L; ++i) {
                const float* pi = Vp + seq[i] * D;
                for (int64_t j = i + 1; j < L; ++j) {
                    if (j == i + 1 || has_chord[i][j]) {
                        const float* pj = Vp + seq[j] * D;
                        double s = 0.0;
                        for (int64_t d = 0; d < D; ++d) {
                            double diff = static_cast<double>(pj[d]) - static_cast<double>(pi[d]);
                            s += diff * diff;
                        }
                        double c = std::sqrt(s);
                        if (dp[i] + c < dp[j]) {
                            dp[j] = dp[i] + c;
                            prv[j] = i;
                        }
                    }
                }
            }
            int64_t cur = L - 1;
            while (cur != -1) {
                keep.push_back(seq[cur]);
                cur = prv[cur];
            }
            std::reverse(keep.begin(), keep.end());
        } else {
            keep = seq;
        }

        int64_t K = static_cast<int64_t>(keep.size());
        std::vector<double> cum(static_cast<size_t>(K), 0.0);
        for (int64_t i = 1; i < K; ++i) {
            const float* pa = Vp + keep[i - 1] * D;
            const float* pb = Vp + keep[i] * D;
            double s = 1.0e-12;
            for (int64_t d = 0; d < D; ++d) {
                double diff = static_cast<double>(pb[d]) - static_cast<double>(pa[d]);
                s += diff * diff;
            }
            cum[i] = cum[i - 1] + std::sqrt(s);
        }
        double total_len = std::max(cum.back(), 1.0e-6);
        std::vector<double> s_norm(static_cast<size_t>(K));
        for (int64_t i = 0; i < K; ++i) s_norm[i] = cum[i] / total_len;

        int64_t hi = 1;
        for (int64_t t = 0; t < interp_steps; ++t) {
            double tg = (interp_steps > 1) ? static_cast<double>(t) / static_cast<double>(interp_steps - 1) : 0.0;
            while (hi + 1 < K && s_norm[hi] < tg) ++hi;
            int64_t lo = hi - 1;
            double denom = std::max(s_norm[hi] - s_norm[lo], 1.0e-8);
            double w = std::clamp((tg - s_norm[lo]) / denom, 0.0, 1.0);
            const float* pa = Vp + keep[lo] * D;
            const float* pb = Vp + keep[hi] * D;
            for (int64_t d = 0; d < D; ++d) {
                dst[t * D + d] = static_cast<float>(pa[d] + w * (pb[d] - pa[d]));
            }
        }
        for (int64_t d = 0; d < D; ++d) {
            dst[0 * D + d] = qs0[d];
            dst[(interp_steps - 1) * D + d] = qgg[d];
        }
    }
    return out_t;
}

}  // namespace

PYBIND11_MODULE(p7a_cpp_prm, m) {
    m.def("h2_counts", [](){return py::make_tuple(h2_captures,h2_replays);});
    m.def(
        "cpp_prm_build_edges",
        &cpp_prm_build_edges,
        py::arg("V_nodes"),
        py::arg("G"),
        py::arg("gv_mask"),
        py::arg("k_nn"),
        py::arg("max_edges"),
        py::arg("n_old"),
        py::arg("dmat_prev"),
        py::arg("existing_u"),
        py::arg("existing_v"),
        py::arg("c_start_idx"),
        py::arg("c_goal_idx"),
        py::arg("skip_internal") = false,
        py::arg("is_incremental") = false
    );
    m.def("cpp_prm_dijkstra", &cpp_prm_dijkstra);
    m.def("cpp_prm_eval_chunks_and_search", &cpp_prm_eval_chunks_and_search);
    m.def("cpp_rrt_growth_loop", &cpp_rrt_growth_loop);
    m.def("cpp_prm_shortcut_dp_interp", &cpp_prm_shortcut_dp_interp);
}
