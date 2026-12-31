// Ultra-fast Batched Ping-Pong Ascend C Bitmask-to-ActiveMeta Compaction (replaces aclnnTopk!)
// Batches 8 contiguous states per MTE2 burst (zero uncached scalar GM reads) and ping-pong
// double-buffers MTE3 writes so Scalar ctz extraction overlaps with GM stores.
// Requires bmask_gm [N_AL, NW_AL], hit_cnt_gm [N_AL], active_meta_gm [N_AL, K_MAX] with N_AL = ceil(N/8)*8.
#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void bmask_compact_ac_kernel(
    GM_ADDR bmask_addr,      // [N_AL, NW_AL] uint32 (32B-aligned row stride!)
    GM_ADDR hit_cnt_addr,    // [N_AL] int32 (multiple of 8!)
    GM_ADDR pair_meta_addr,  // [N_GP] int32
    GM_ADDR active_meta_addr,// [N_AL, K_MAX] int32 (K_MAX multiple of 8!)
    int32_t N,
    int32_t NW,
    int32_t NW_AL,
    int32_t N_GP,
    int32_t K_MAX
) {
    int32_t pid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t n_cores = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::GlobalTensor<uint32_t> bmask_gm;    bmask_gm.SetGlobalBuffer((__gm__ uint32_t*)bmask_addr);
    AscendC::GlobalTensor<int32_t>  hit_cnt_gm;  hit_cnt_gm.SetGlobalBuffer((__gm__ int32_t*)hit_cnt_addr);
    AscendC::GlobalTensor<int32_t>  pmeta_gm;    pmeta_gm.SetGlobalBuffer((__gm__ int32_t*)pair_meta_addr);
    AscendC::GlobalTensor<int32_t>  ameta_gm;    ameta_gm.SetGlobalBuffer((__gm__ int32_t*)active_meta_addr);

    int32_t ngp_al = ((N_GP + 7) / 8) * 8;
    int32_t kmax_al = ((K_MAX + 7) / 8) * 8;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_pmeta, b_cnt, b_bm, b_out0, b_out1;
    pipe.InitBuffer(b_pmeta, ngp_al * sizeof(int32_t));
    pipe.InitBuffer(b_cnt,   8 * sizeof(int32_t));
    pipe.InitBuffer(b_bm,    8 * NW_AL * sizeof(uint32_t));
    pipe.InitBuffer(b_out0,  kmax_al * sizeof(int32_t));
    pipe.InitBuffer(b_out1,  kmax_al * sizeof(int32_t));

    auto pmeta_ub = b_pmeta.Get<int32_t>();
    auto cnt_ub   = b_cnt.Get<int32_t>();
    auto bm_ub    = b_bm.Get<uint32_t>();
    AscendC::LocalTensor<int32_t> out_ub[2] = {b_out0.Get<int32_t>(), b_out1.Get<int32_t>()};

    {
        AscendC::DataCopyExtParams ep{1, static_cast<uint32_t>(N_GP * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pp{true, 0, static_cast<uint8_t>(ngp_al - N_GP), 0};
        AscendC::DataCopyPad(pmeta_ub, pmeta_gm, ep, pp);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    // Ping-pong flags: 0 and 1 start ready for Scalar write!
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(1);
    int32_t slot = 0;

    int32_t n_chunks = (N + 7) / 8;
    for (int32_t ci = pid; ci < n_chunks; ci += n_cores) {
        int32_t blk = ci * 8;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::DataCopy(cnt_ub, hit_cnt_gm[blk], 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        int32_t cnts[8];
        int32_t any_act = 0;
        for (int32_t lane = 0; lane < 8; ++lane) {
            int32_t st = blk + lane;
            int32_t c = (st < N) ? cnt_ub.GetValue(lane) : 0;
            cnts[lane] = c;
            if (c > 0 && c <= K_MAX) any_act = 1;
        }
        if (!any_act) continue;

        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(1);
        AscendC::DataCopy(bm_ub, bmask_gm[blk * NW_AL], 8 * NW_AL);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);

        for (int32_t lane = 0; lane < 8; ++lane) {
            int32_t c = cnts[lane];
            if (c <= 0 || c > K_MAX) continue;
            int32_t st = blk + lane;
            int32_t bm_off = lane * NW_AL;

            if (slot == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            else           AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(1);

            auto cur_out = out_ub[slot];
            int32_t out_i = 0;
            for (int32_t w = 0; w < NW; ++w) {
                uint32_t m = bm_ub.GetValue(bm_off + w);
                int32_t base_gp = w << 5;
                while (m != 0u) {
                    int32_t bit = __builtin_ctz(m);
                    m &= (m - 1u);
                    int32_t gp = base_gp + bit;
                    if (gp < N_GP && out_i < K_MAX) {
                        cur_out.SetValue(out_i++, pmeta_ub.GetValue(gp));
                    }
                }
            }
            int32_t write_n = ((out_i + 7) / 8) * 8;
            if (write_n > 0) {
                if (slot == 0) {
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::DataCopy(ameta_gm[st * K_MAX], cur_out, write_n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(1);
                    AscendC::DataCopy(ameta_gm[st * K_MAX], cur_out, write_n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(1);
                }
            } else {
                if (slot == 0) AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                else           AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(1);
            }
            slot ^= 1;
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(1);
}

extern "C" int64_t call_bmask_compact_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t bmask_addr,
    uint64_t hit_cnt_addr,
    uint64_t pair_meta_addr,
    uint64_t active_meta_addr,
    int32_t N,
    int32_t NW,
    int32_t NW_AL,
    int32_t N_GP,
    int32_t K_MAX
) {
    bmask_compact_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(bmask_addr),
        reinterpret_cast<GM_ADDR>(hit_cnt_addr),
        reinterpret_cast<GM_ADDR>(pair_meta_addr),
        reinterpret_cast<GM_ADDR>(active_meta_addr),
        N, NW, NW_AL, N_GP, K_MAX
    );
    return 0;
}
