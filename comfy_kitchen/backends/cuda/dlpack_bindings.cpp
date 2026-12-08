// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cublaslt_runtime.h"
#include "input_act_codes.h"

namespace nb = nanobind;
template<class... Spec> using Gpu = nb::ndarray<nb::device::cuda, Spec...>;
template<size_t Rank, class... Scalar> using Ranked = Gpu<nb::ndim<Rank>, Scalar...>;
template<class... Scalar> using Matrix = Ranked<2, Scalar...>;
using Array = Gpu<>;
using Optional = std::optional<Array>;

extern "C" {
void launch_quantize_fp8_kernel(const void* input, void* output, const void* scale, int64_t numel,
    int input_dtype_code, int output_dtype_code, cudaStream_t stream);
void launch_dequantize_fp8_kernel(const void* input, void* output, const void* scale, int64_t numel,
    int input_dtype_code, int output_dtype_code, cudaStream_t stream);
void launch_stochastic_round_fp8_kernel(void* rng_and_output, const void* input, int64_t numel,
    int rng_dtype_code, int input_dtype_code, int output_dtype_code, cudaStream_t stream);
void launch_cublas_gemm_blockwise_fp4_kernel(const void* B_ptr, const void* B_decode_scale_ptr,
    const void* A_ptr, const void* A_decode_scale_ptr, void* D_ptr, const void* bias_ptr, int64_t M, int64_t N,
    int64_t K, const float* alpha_device_ptr, int out_dtype_code, void* workspace_ptr, bool accumulate,
    cudaStream_t stream);
void launch_apply_rope_kernel(const void* xq, const void* xk, const void* freqs, void* xq_out, void* xk_out,
    int64_t batch, int64_t dim1, int64_t dim2, int64_t head_dim, int64_t freqs_batch, int64_t freqs_dim1,
    int64_t freqs_dim2, int64_t q_s0, int64_t q_s1, int64_t q_s2, int64_t q_s3, int64_t k_s0, int64_t k_s1,
    int64_t k_s2, int64_t k_s3, int64_t qo_s0, int64_t qo_s1, int64_t qo_s2, int64_t qo_s3, int64_t ko_s0,
    int64_t ko_s1, int64_t ko_s2, int64_t ko_s3, int64_t stride_freqs_batch, int64_t stride_freqs_dim1,
    int64_t stride_freqs_dim2, int64_t stride_freqs_dim, int64_t stride_freqs_rot, int64_t stride_freqs_pair,
    int input_dtype_code, int freqs_dtype_code, bool has_k, bool split_half, cudaStream_t stream);
void launch_quantize_nvfp4_kernel(const void* input, const void* global_scale, void* output, void* block_scales,
    int64_t num_rows, int64_t num_cols, int64_t orig_rows, int64_t orig_cols, float epsilon,
    int input_dtype_code, bool hi_first, cudaStream_t stream);
void launch_rms_rope_kernel(const void* q, const void* k, const void* freqs, const void* q_scale,
    const void* k_scale, void* q_out, void* k_out, int64_t batch, int64_t dim1, int64_t dim2, int64_t head_dim,
    int64_t rot_dim, int64_t freqs_batch, int64_t freqs_dim1, int64_t freqs_dim2, int64_t q_s0, int64_t q_s1,
    int64_t q_s2, int64_t q_s3, int64_t k_s0, int64_t k_s1, int64_t k_s2, int64_t k_s3, int64_t qo_s0,
    int64_t qo_s1, int64_t qo_s2, int64_t qo_s3, int64_t ko_s0, int64_t ko_s1, int64_t ko_s2, int64_t ko_s3,
    int64_t f_s0, int64_t f_s1, int64_t f_s2, int64_t f_s3, int64_t f_s4, int64_t f_s5, int64_t qs_stride,
    int64_t ks_stride, float epsilon, int input_dtype_code, int freqs_dtype_code, int scale_dtype_code,
    bool has_k, bool split_half, cudaStream_t stream);
void launch_dequantize_nvfp4_kernel(const void* input, const void* global_scale, const void* block_scales,
    void* output, int64_t num_rows, int64_t num_cols, int output_dtype_code, bool hi_first,
    cudaStream_t stream);
void launch_quantize_mxfp8_kernel(const void* input, void* output, void* block_scales, int64_t num_rows,
    int64_t num_cols, int64_t orig_rows, int64_t orig_cols, int input_dtype_code, cudaStream_t stream);
void launch_quant_qk_per_thread_int8(const void* q, void* q_int8, void* q_scale, const void* k, void* k_int8,
    void* k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C, int BLKQ, int WARPQ, int BLKK, int WARPK,
    int64_t q_stride_b, int64_t q_stride_h, int64_t q_stride_n, int64_t k_stride_b, int64_t k_stride_h,
    int64_t k_stride_n, int input_dtype_code, void* anchor_indices, cudaStream_t stream);
void launch_quant_v_int8_kernel(const void* v, void* out, void* scale, int B, int H, int N, int D, int padded_N,
    int64_t sb, int64_t sh, int64_t sn, int input_dtype_code, cudaStream_t stream);
void launch_sage_attn_kernel(const void* q, const void* k, const void* v, void* o, const void* q_scale,
    const void* k_scale, const void* v_scale, const void* mask, int64_t mask_stride_b, int64_t mask_stride_h,
    int64_t mask_stride_q, int64_t mask_stride_k, int mask_dtype_code, int cta_k, int B, int Lq, int Lk, int H_q,
    int H_kv, int D, int64_t q_st_bz, int q_st_n, int64_t q_st_h, int64_t k_st_bz, int k_st_n, int64_t k_st_h,
    int64_t v_st_bz, int64_t v_st_h, int v_st_d, int64_t o_st_bz, int o_st_n, int64_t o_st_h, float sm_scale,
    int output_dtype_code, cudaStream_t stream, const float *mask_tile_bias = nullptr);
void launch_sage_prepare_key_mask(const void *mask, float *packed, int batch, int heads, int length,
    int64_t stride_b, int64_t stride_h, int64_t stride_k, int dtype_code, cudaStream_t stream);
void launch_svdquant_quantize_w4a4_kernel(const void* x, const void* smooth, const void* lora_down, void* q_x,
    void* ascales, void* lora_act, int M, int M_pad, int K, int R, int input_dtype_code, int act_unsigned,
    cudaStream_t stream);
void launch_svdquant_scaled_mm_w4a4_kernel(const void* act, const void* wgt, const void* ascales,
    const void* wscales, const void* lora_act_in, const void* lora_up, const void* bias, void* out, int M, int N,
    int K, int R, int act_unsigned, int out_dtype_code, int tile_packed, int fast_accum, int shared_scale,
    int fuse_lora, cudaStream_t stream);
void launch_awq_w4a16_kernel(const void* x, const void* qweight, const void* wscales, const void* wzeros,
    void* out, int M, int N, int K, int G, int dtype_code, cudaStream_t stream);
void launch_na3d_kernel(const void* q, const void* k, const void* v, void* out, int batch, int t_size,
    int h_size, int w_size, int num_heads, int head_dim, int kt, int kh, int kw, int causal_t, int causal_h,
    int causal_w, float scale, int dtype_code, cudaStream_t stream);
extern const char* const sol_attn_plan_names[];
int sol_attn_plan(int batch, int seq_len, int num_heads, int n_tok, int64_t* out, int cap);
void sol_producer_begin(void* workspace, int batch, int seq_len, int num_heads, int n_tok, cudaStream_t stream);
void sol_producer_chunk(void* workspace, const void* qkv, const void* fab, const void* qw, const void* kw,
    const void* kmean, const void* vscale, const void* blen, float rope_eps, int rot_dim, int t0, int M,
    int batch, int seq_len, int num_heads, int n_tok, cudaStream_t stream);
void launch_sol_attn_core(void* workspace, void* out, const void* vscale, void* kmean_next, void* vamax_out,
    const void* blen, int tail, int batch, int seq_len, int num_heads, float tau, float scale,
    const void* ext_threshold, int sink_start, int sink_end, int sink_q_start, int sink_q_end, int n_tok,
    cudaStream_t stream);
void launch_sol_attn(const void* q, const void* k, const void* v, void* out, void* workspace, int batch,
    int seq_len, int num_heads, int head_dim, int elem, float tau, float scale, const void* key_bias,
    const void* ext_threshold, const void* blen, int tail, int sink_start, int sink_end, int sink_q_start,
    int sink_q_end, int64_t qs_b, int64_t qs_t, int64_t qs_h, int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h, int n_tok, cudaStream_t stream);
bool launch_cutlass_fp16_conv3d(const void* x, const void* w, const void* bias, const void* resid,
    bool resid_full, void* out, int N, int D, int H, int W, int C, int K, int T, int R, int S, int Z, int P,
    int Q, int sd, int sh, int sw, int config, int xs_w, int xs_h, int xs_d, int xs_n, int os_w, int os_h,
    int os_d, int os_n, cudaStream_t stream);
void launch_group_norm_silu_pad3d(const void* x, const void* gamma, const void* beta, void* out, void* workspace,
    const void* stats_in, int B, int C, int T, int H, int W, int G, float eps, int left, int right, int top,
    int bottom, int front, bool silu, bool zero_pad, int64_t row_stride, int dtype_code, cudaStream_t stream);
void launch_group_norm_stats3d(const void* x, void* workspace, void* stats, int B, int C, int T, int H, int W,
    int G, float eps, int64_t row_stride, int dtype_code, cudaStream_t stream);
void launch_adaln_kernel(const void* x, const void* scale, const void* shift, void* out, int64_t N, int64_t D,
    int64_t scale_group, int64_t shift_group, float eps, int dtype_code, bool subtract_mean,
    cudaStream_t stream);
void launch_delaunay_vote(const void* pt_tet, const void* pt_prio, int n_pts, void* vote, cudaStream_t stream);
void launch_delaunay_split(int n_tets, const void* vote, const void* split_rank, const void* prio_to_pt,
    void* tet_v, void* tet_opp, void* alive, void* pt_tet, void* active, cudaStream_t stream);
void launch_delaunay_relocate_split(int n_pts, const void* vote, const void* split_rank, int base_new,
    const void* tet_v, const void* points, void* pt_tet, cudaStream_t stream);
void launch_delaunay_flip_detect(int n_active, const void* active_list, const void* active_flag,
    const void* tet_v, const void* tet_opp, const void* points, void* cand_info, void* cand_n, void* cand_m,
    void* owner, void* retry, cudaStream_t stream);
void launch_delaunay_flip_decide(int n_cand, const void* active_list, const void* cand_info, const void* cand_n,
    const void* cand_m, const void* owner, void* exec, void* active_next, cudaStream_t stream);
void launch_delaunay_flip_execute(int n_cand, const void* active_list, const void* exec, const void* cand_n,
    const void* cand_m, const void* slot_rank, const void* run_rank, int base_new, const void* points,
    void* tet_v, void* tet_opp, void* alive, void* flipped, void* redirect, void* pend, void* new_tets,
    void* active_next, cudaStream_t stream);
void launch_delaunay_flip_fixup(int n_run, const void* new_tets, const void* flipped, const void* redirect,
    void* tet_opp, void* pend, cudaStream_t stream);
void launch_delaunay_relocate_flip(int n_pts, const void* flipped, const void* new_tets, const void* tet_v,
    const void* points, void* pt_tet, cudaStream_t stream);
void launch_delaunay_compact(int n_tets, const void* alive, const void* new_index, const void* tet_v,
    const void* tet_opp, void* out_tets, void* out_nbr, cudaStream_t stream);
void launch_mesh_bvh_build(const void* codes, const void* tris, int n_leaves, void* child, void* parent,
    void* visits, void* box, cudaStream_t stream);
void launch_closest_point_on_mesh(const void* points, int n_points, const void* tris, const void* tri_index,
    int n_leaves, const void* child, const void* box, float max_dist, void* dist, void* closest, void* face,
    cudaStream_t stream);
void launch_closest_hit_on_mesh(const void* origins, const void* directions, int n_rays, const void* tris,
    const void* tri_index, int n_leaves, const void* child, const void* box, float tmin, float tmax,
    bool cull_backface, void* t, void* face, cudaStream_t stream);
void launch_connected_components(const void* edges, int64_t n_edges, bool edges_int64, int n_nodes, void* parent,
    void* labels, cudaStream_t stream);
void launch_edge_collapse_checks(const void* verts, const void* faces, const void* offsets, void* cursor,
    void* fan, const void* edges, const void* positions, int n_corners, int n_edges, float cos_threshold,
    void* flips, void* skinny, void* link_ok, cudaStream_t stream);
void launch_min_cut_init(int n, int K, const void* nbr, const void* cap, void* r, void* rev,
    cudaStream_t stream);
void launch_min_cut_global_relabel(int n, int K, const void* nbr, const void* rev, const void* r, const void* rt,
    float tol, int big, void* h, void* lists, void* counts, cudaStream_t stream);
void launch_min_cut_rebuild_active(int n, const void* e, const void* h, float tol, int big, void* list,
    void* count, void* queued, cudaStream_t stream);
void launch_min_cut_iterate(int n, int K, const void* nbr, const void* rev, void* r, void* e, void* rt, void* h,
    void* inc, void* hn, float tol, int big, const void* list, const void* count, void* list_out,
    void* count_out, void* queued, void* active, cudaStream_t stream);
void launch_cublas_gemm_int8_kernel(const void* A_ptr, const void* B_ptr, void* C_ptr, int64_t M, int64_t N,
    int64_t K, void* workspace_ptr, int64_t workspace_size, cudaStream_t stream);
void launch_quantize_int8_rowwise_kernel(const void* input, void* output, void* scales, int64_t num_rows,
    int64_t num_cols, int input_dtype_code, bool stochastic, uint64_t seed, cudaStream_t stream);
void launch_quantize_int4_rowwise_kernel(const void* input, void* output, void* scales, int64_t M, int64_t K,
    int input_dtype_code, bool stochastic, uint64_t seed, cudaStream_t stream);
void launch_quantize_int4_rowwise_convrot64_kernel(const void* input, void* output, void* scales, int64_t M,
    int64_t K, int group_size, int input_dtype_code, bool stochastic, uint64_t seed, cudaStream_t stream);
void launch_quantize_int4_rowwise_convrot64_to_int8_kernel(const void* input, void* output, void* scales,
    int64_t M, int64_t K, int group_size, int input_dtype_code, bool stochastic, uint64_t seed,
    cudaStream_t stream);
void launch_dequantize_int4_convrot64_kernel(const void* input, const void* scales, void* output, int64_t M,
    int64_t K, int64_t scale_size, int group_size, int output_dtype_code, cudaStream_t stream);
void launch_int4_linear_kernel(const void* act, const void* weight, const void* x_scales,
    const void* weight_scales, const void* bias, void* output, int64_t M, int64_t N, int64_t K, bool has_bias,
    int output_dtype_code, int bias_dtype_code, cudaStream_t stream);
void launch_unpack_int4_to_int8_kernel(const void* input, void* output, int64_t rows, int64_t K_half,
    cudaStream_t stream);
void launch_int4_weight_int8_act_gemv_dequant_kernel(const void* input, const void* weight, const void* x_scales,
    const void* weight_scales, const void* bias, void* output, int64_t num_rows, int64_t num_cols, int64_t K,
    int64_t weight_scale_size, bool has_bias, int output_dtype_code, int bias_dtype_code, cudaStream_t stream);
void launch_int4_weight_int8_act_gemm_dequant_chunked_kernel(const void* input, const void* weight,
    const void* x_scales, const void* weight_scales, const void* bias, void* output, void* weight_workspace,
    void* acc_workspace, void* cublas_workspace, int64_t cublas_workspace_size, int64_t num_rows,
    int64_t num_cols, int64_t K, int64_t weight_scale_size, int64_t chunk_cols, bool allow_sm80_cutlass,
    bool has_bias, int output_dtype_code, int bias_dtype_code, cudaStream_t stream);
bool launch_cutlass_fp16_linear(const void* A, const void* B, const void* bias, void* D, int64_t M, int64_t N,
    int64_t K, cudaStream_t stream);
bool launch_cutlass_fp16_linear_residual(const void* A, const void* B, const void* bias, const void* rscale,
    const void* resid, void* D, int64_t M, int64_t N, int64_t K, cudaStream_t stream);
bool launch_cutlass_int8_dequant_residual(const void* A, const void* B, const void* xs, const void* ws,
    const void* bias, const void* rscale, const void* resid, void* D, int64_t M, int64_t N, int64_t K,
    int out_dtype_code, cudaStream_t stream);
bool launch_cutlass_int8_dequant(const void* A, const void* B, const void* xs, const void* ws, const void* bias,
    void* D, int64_t M, int64_t N, int64_t K, int out_dtype_code, cudaStream_t stream);
int cutlass_int8_selected_config(int64_t M, int64_t N, int64_t K);
bool launch_cutlass_int8_dequant_config(const void* A, const void* B, const void* xs, const void* ws, void* D,
    int64_t M, int64_t N, int64_t K, int out_dtype_code, int config, cudaStream_t stream);
bool launch_cutlass_turing_int8_dequant(const void* A, const void* B, const void* xs, const void* ws,
    const void* bias, void* D, int64_t M, int64_t N, int64_t K, int out_dtype_code, bool scalar_weight_scale,
    cudaStream_t stream);
bool launch_cutlass_int4_dequant(const void* A, const void* B, const void* xs, const void* ws, const void* bias,
    void* D, int64_t M, int64_t N, int64_t K, int out_dtype_code, cudaStream_t stream);
bool launch_cutlass_turing_int4_dequant(const void* A, const void* B, const void* xs, const void* ws,
    const void* bias, void* D, int64_t M, int64_t N, int64_t K, int out_dtype_code, cudaStream_t stream);
void launch_dequant_int4_grouped_to_int8(const void* qw, const void* s_rel, const void* codebook, void* out,
    int64_t N, int64_t K, int64_t G, int64_t bits, cudaStream_t stream);
void launch_dequant_int4_grouped_to_int8_e4m3(const void* qw, const void* s_rel, const void* codebook, void* out,
    int64_t N, int64_t K, int64_t G, int64_t bits, cudaStream_t stream);
bool launch_quantize_w4a8_convrot(const void* rotated, const void* codebook, void* packed, void* s_rel,
    void* s_channel, int64_t N, int64_t K, int in_dtype_code, bool stochastic, uint64_t seed,
    cudaStream_t stream);
bool launch_quantize_wxa8_convrot_fused(const void* weight, const void* codebook, void* packed, void* s_rel,
    void* s_channel, int64_t N, int64_t K, int bits, int G, int in_dtype_code, bool stochastic, uint64_t seed,
    cudaStream_t stream);
void launch_pack_w4a8_mma_inplace(void* data, const void* scales, void* scratch, int64_t N, int64_t K, int bits,
    cudaStream_t stream);
int64_t memmove_flag_count(int64_t nbytes);
void launch_memmove(void* dst, const void* src, int64_t nbytes, void* flags, cudaStream_t stream);
bool launch_w4a8_codebook_gemm_chunked(const void* xq, const void* weight, const void* s_rel,
    const void* codebook, const void* s_channel, const void* xs, const void* bias, void* workspace, void* out,
    int64_t M, int64_t N, int64_t K, int64_t G, int64_t chunk_cols, int64_t bits, bool mma_packed,
    int out_dtype_code, cudaStream_t stream);
bool launch_gated_delta_decode_fused(const void* mixed_qkv, const void* x, const void* w_a, const void* w_b,
    const void* dt_bias, const void* g_decay, void* state, void* out, void* snapshots, const void* z,
    const void* norm_w, float eps, int64_t B, int64_t Hv, int64_t Hk, int64_t S, int64_t DK, int64_t DV,
    int64_t C, int64_t Hd, int64_t key_dim, float scale, int dtype_code, cudaStream_t stream);
bool launch_deltanet_conv_step(const void* proj, void* conv_state, const void* conv_w, const void* conv_b,
    void* conv_out, void* conv_snaps, int64_t B, int64_t C, int64_t S, int64_t KS, int dtype_code,
    cudaStream_t stream);
bool launch_gated_delta_decode_deferred(const void* x, const void* w_a, const void* w_b, const void* dt_bias,
    const void* g_decay, const void* qkv_buf, void* gates_buf, void* sumsq_buf, const void* ctl, void* state,
    void* out, const void* z, const void* norm_w, float eps, int64_t B, int64_t Hv, int64_t Hk, int64_t S,
    int64_t DK, int64_t DV, int64_t C, int64_t Hd, int64_t key_dim, float scale, int64_t ldz, int dtype_code,
    cudaStream_t stream);
bool launch_deltanet_conv_deferred(const void* proj, void* proj_buf, void* conv_state, const void* conv_w,
    const void* conv_b, void* qkv_buf, const void* ctl, int64_t B, int64_t C, int64_t S, int64_t KS, int64_t ldp,
    int dtype_code, cudaStream_t stream);
bool launch_w4a8_codebook_gemv(const void* xq, const void* weight, const void* s_rel, const void* codebook,
    const void* s_channel, const void* xs, const void* bias, void* out, int64_t M, int64_t N, int64_t K,
    int64_t G, int64_t bits, int out_dtype_code, cudaStream_t stream);
bool launch_w4a8_codebook_mma(const void* xq, const void* weight, const void* decode_lut, const void* s_channel,
    const void* xs, const void* bias, const void* residual, const void* residual_scale, void* workspace,
    void* counters, void* out, int64_t M, int64_t N, int64_t K, int64_t G, int64_t bits, int out_dtype_code,
    cudaStream_t stream);
void launch_quantize_int8_rowwise_convrot_kernel(const void* input, void* output, void* scales, int64_t num_rows,
    int64_t num_cols, int group_size, int input_dtype_code, bool stochastic, uint64_t seed,
    cudaStream_t stream);
void launch_rotate_int8_convrot_weight_kernel(const void* input, void* output, int64_t num_rows,
    int64_t num_cols, int group_size, int input_dtype_code, int output_dtype_code, cudaStream_t stream);
void launch_quantize_int8_convrot_staged_kernel(const void* input, void* rotated, void* partial_absmax,
    void* output, void* scales, int64_t num_rows, int64_t num_cols, int group_size, int input_dtype_code,
    int rotated_dtype_code, bool stochastic, uint64_t seed, cudaStream_t stream);
bool launch_quantize_int8_convrot_cluster_kernel(const void* input, const void* act_weight, float act_eps,
    int act_code, void* output, void* scales, int64_t num_rows, int64_t num_cols, int input_dtype_code,
    cudaStream_t stream);
void launch_quantize_int8_rowwise_convrot64_kernel(const void* input, void* output, void* scales,
    int64_t num_rows, int64_t num_cols, int group_size, int input_dtype_code, bool stochastic, int act_code,
    uint64_t seed, const void* act_weight, float act_eps, cudaStream_t stream);
void launch_dequantize_int8_linear_kernel(const void* input, const void* x_scales, const void* weight_scales,
    const void* bias, void* output, int64_t num_rows, int64_t num_cols, int64_t weight_scale_size, bool has_bias,
    int output_dtype_code, int bias_dtype_code, cudaStream_t stream);
void launch_int8_gemv_dequant_kernel(const void* input, const void* weight, const void* x_scales,
    const void* weight_scales, const void* bias, void* output, int64_t num_rows, int64_t num_cols, int64_t K,
    int64_t weight_scale_size, bool has_bias, int output_dtype_code, int bias_dtype_code, const void* residual,
    const void* residual_scale, cudaStream_t stream);
void launch_int8_gemv_convrot_fused_kernel(const void* input, int input_dtype_code, int act_code,
    const void* act_weight, float act_eps, const void* weight, const void* weight_scales, const void* bias,
    bool has_bias, int bias_dtype_code, void* output, int output_dtype_code, int64_t N, int64_t K,
    int64_t weight_scale_size, const void* residual, const void* residual_scale, cudaStream_t stream);
void launch_dequantize_int8_simple_kernel(const void* input, const void* scales, void* output, int64_t total,
    int64_t inner_dim, int scale_mode, int output_dtype_code, cudaStream_t stream);
void launch_dequantize_int8_convrot_kernel(const void* input, const void* scales, void* output, int64_t num_rows,
    int64_t num_cols, int64_t scale_size, int group_size, int output_dtype_code, cudaStream_t stream);
void launch_flash_decode(const void* q, const void* k, const void* v, const int* kv_lengths, void* output,
    float* softmax_lse, float* softmax_lse_accum, float* output_accum, int batch, int query_length, int heads,
    int head_dim, int kv_capacity, int num_splits, int64_t q_batch_stride, int64_t q_row_stride,
    int64_t q_head_stride, int64_t k_batch_stride, int64_t k_row_stride, int64_t k_head_stride,
    cudaStream_t stream);
void launch_flash_decode_gqa(const void* q, const void* k, const void* v, const int* kv_lengths, void* output,
    float* softmax_lse, float* softmax_lse_accum, float* output_accum, int batch, int query_length, int heads,
    int kv_heads, int kv_capacity, int num_splits, bool causal, int64_t q_batch_stride, int64_t q_row_stride,
    int64_t q_head_stride, int64_t k_batch_stride, int64_t k_row_stride, int64_t k_head_stride,
    int64_t o_batch_stride, int64_t o_row_stride, int64_t o_head_stride, cudaStream_t stream);
void launch_flash_decode_tree_merge(const void* out, const float* lse, const void* q, const void* k,
    const void* v, const int* mask, void* merged, int batch, int rows, int heads, int kv_heads,
    int64_t q_batch_stride, int64_t q_head_stride, int64_t q_row_stride, int64_t k_batch_stride,
    int64_t k_head_stride, int64_t k_row_stride, int64_t v_batch_stride, int64_t v_head_stride,
    int64_t v_row_stride, int64_t o_batch_stride, int64_t o_row_stride, int64_t m_batch_stride,
    int64_t m_row_stride, cudaStream_t stream);
}

namespace {
using Wide = int64_t;
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

void argument(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}

cudaStream_t stream(uintptr_t handle) {
    return reinterpret_cast<cudaStream_t>(handle);
}

template<class T> void* ptr(const T& tensor) {
    return tensor.data();
}

template<class T> auto ptr(const std::optional<T>& tensor) {
    return tensor ? tensor->data() : nullptr;
}

template<class T> auto nonempty(const T& tensor) {
    return tensor.size() ? tensor.data() : nullptr;
}

template<class T> Wide count(const T& tensor) {
    return tensor.size();
}

template<class T> Wide dim(const T& tensor, size_t axis) {
    return tensor.shape(axis);
}

template<class T> bool shape(const T& tensor, std::initializer_list<Wide> dims) {
    if (tensor.ndim() != dims.size())
        return false;
    size_t i = 0;
    for (Wide extent : dims) {
        if (dim(tensor, i++) != extent)
            return false;
    }
    return true;
}

template<class A, class B> bool same_shape(const A& a, const B& b) {
    if (a.ndim() != b.ndim()) return false;
    for (size_t axis = 0; axis < a.ndim(); ++axis) {
        if (dim(a, axis) != dim(b, axis)) return false;
    }
    return true;
}

int dtype(const nb::dlpack::dtype d) {
    using Code = nb::dlpack::dtype_code;
    switch (static_cast<Code>(d.code)) {
        case Code::Float:
            if (d.bits == 32) return 0;
            if (d.bits == 16) return 1;
            return d.bits == 8 ? 5 : -1;
        case Code::Bfloat: return d.bits == 16 ? 2 : -1;
        case Code::UInt: return d.bits == 8 ? 3 : -1;
        case Code::Int: return d.bits == 8 ? 4 : -1;
        default: return -1;
    }
}

template<class T> int dtype(const T& tensor) {
    return dtype(tensor.dtype());
}

bool real_type(int code) { return 0 <= code && code <= 2; }
bool half_type(int code) { return code == 1 || code == 2; }
bool fp8_type(int code) { return code == 5 || code == 6; }
bool rotation_group(int n) { return n == 16 || n == 64 || n == 256; }

Wide round_up(Wide n, Wide group) { return (n + group - 1) / group * group; }

void require_lt() {
    auto& lt = comfy::CublasLtRuntime::instance();
    if (!lt.is_available())
        throw std::runtime_error("cuBLASLt not available: " + lt.error_message());
}

void launch_status(const char* label) {
    if (auto error = cudaGetLastError(); error != cudaSuccess)
        throw std::runtime_error(std::string(label) + " kernel launch failed: " + cudaGetErrorString(error));
}

template<class T> constexpr bool buffer_param =
    std::is_same_v<T, void*> || std::is_same_v<T, const void*>;

template<class T> using PythonArg =
    std::conditional_t<buffer_param<T>, Array,
        std::conditional_t<std::is_same_v<T, cudaStream_t>, uintptr_t, T>>;

template<class T> T native_arg(const PythonArg<T>& arg) {
    if constexpr (buffer_param<T>) return arg.data();
    else if constexpr (std::is_same_v<T, cudaStream_t>) return stream(arg);
    else return arg;
}

template<auto Launch> struct Direct;
template<class R, class... Args, R (*Launch)(Args...)>
struct Direct<Launch> {
    static R run(PythonArg<Args>... args) { return Launch(native_arg<Args>(args)...); }
};

template<auto Launch> constexpr auto launch_adapter = &Direct<Launch>::run;

template<class T> bool packed_matrix(const T& a) {
    return a.ndim() == 2 && a.stride(1) == 1 && a.stride(0) == dim(a, 1);
}

template<class T> bool linear_vector(const std::optional<T>& a) {
    return !a || a->stride(0) == 1;
}

int floating_dtype(const Array& tensor, const char* message) {
    const auto code = dtype(tensor);
    require(real_type(code), message);
    return code;
}

void quantize_per_tensor_fp8(Array input, Array scale, Array output, int input_dtype_code, int output_dtype_code,
    int64_t numel, uintptr_t stream_ptr) {
    require(real_type(input_dtype_code), "Unsupported input dtype for quantize_per_tensor_fp8");
    require(fp8_type(output_dtype_code), "Unsupported output dtype for quantize_per_tensor_fp8");
    launch_quantize_fp8_kernel(ptr(input), ptr(output), ptr(scale), numel,
                               input_dtype_code, output_dtype_code, stream(stream_ptr));
}

void dequantize_per_tensor_fp8(Array input, Array scale, Array output, int input_dtype_code,
    int output_dtype_code, int64_t numel, uintptr_t stream_ptr) {
    require(fp8_type(input_dtype_code),
            "Unsupported input dtype code for dequantize_per_tensor_fp8 (must be 5 or 6)");
    require(real_type(output_dtype_code),
            "Unsupported output dtype for dequantize_per_tensor_fp8 (must be float32, float16, or bfloat16)");
    launch_dequantize_fp8_kernel(ptr(input), ptr(output), ptr(scale), numel,
                                 input_dtype_code, output_dtype_code, stream(stream_ptr));
}

void stochastic_round_fp8(Array rng_and_output, Array input, int output_dtype_code, int64_t numel,
    uintptr_t stream_ptr) {
    require(dtype(rng_and_output) == 3, "stochastic_round_fp8 requires uint8 RNG storage");
    const int code = floating_dtype(input, "Unsupported input dtype for stochastic_round_fp8");
    require(fp8_type(output_dtype_code), "Unsupported output dtype for stochastic_round_fp8");
    launch_stochastic_round_fp8_kernel(ptr(rng_and_output), ptr(input), numel, 3,
                                       code, output_dtype_code, stream(stream_ptr));
}

void cublas_gemm_blockwise_fp4(Ranked<2, uint8_t> b, Ranked<2, uint8_t> block_scale_b, Ranked<2, uint8_t> a,
    Ranked<2, uint8_t> block_scale_a, Array out, int out_dtype_code, Array bias, Array workspace,
    bool accumulate, Gpu<float> alpha, uintptr_t stream_ptr) {
    require_lt();
    require(dim(a, 1) == dim(b, 1), "Matrix dimensions do not match");
    require(real_type(out_dtype_code), "Invalid output dtype code");
    launch_cublas_gemm_blockwise_fp4_kernel(
        ptr(b), ptr(block_scale_b), ptr(a), ptr(block_scale_a), ptr(out), nonempty(bias),
        dim(a, 0), dim(b, 0), 2 * dim(a, 1), alpha.data(), out_dtype_code,
        ptr(workspace), accumulate, stream(stream_ptr));
}

void cublas_gemm_int8(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Ranked<2, int32_t> c, Array workspace,
    uintptr_t stream_ptr) {
    require_lt();
    require(dim(a, 1) == dim(b, 1), "Matrix K dimensions do not match");
    require(shape(c, {dim(a, 0), dim(b, 0)}), "Output matrix C shape does not match");
    launch_cublas_gemm_int8_kernel(ptr(a), ptr(b), ptr(c), dim(a, 0), dim(b, 0), dim(a, 1),
                                  ptr(workspace), count(workspace), stream(stream_ptr));
}

void quantize_nvfp4(Matrix<> input, Array global_scale, Array output, Array block_scales, float epsilon,
    bool pad_16x, bool hi_first, uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0), cols = dim(input, 1), tile = pad_16x ? 16 : 1;
    const auto code = dtype(input);
    require(real_type(code),
            "Unsupported input dtype for FP4 quantization (must be float32, float16, or bfloat16)");
    launch_quantize_nvfp4_kernel(ptr(input), ptr(global_scale), ptr(output), ptr(block_scales),
        round_up(rows, tile), round_up(cols, tile), rows, cols, epsilon, code, hi_first, stream(stream_ptr));
}

void dequantize_nvfp4(Matrix<> input, Array global_scale, Array block_scales, Matrix<> output,
    int output_dtype_code, bool hi_first, uintptr_t stream_ptr) {
    require(real_type(output_dtype_code),
            "Unsupported output dtype for FP4 dequantization (must be float32, float16, or bfloat16)");
    launch_dequantize_nvfp4_kernel(ptr(input), ptr(global_scale), ptr(block_scales), ptr(output),
        dim(output, 0), dim(output, 1), output_dtype_code, hi_first, stream(stream_ptr));
}

void quantize_mxfp8(Matrix<> input, Array output, Array block_scales, bool pad_32x, uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0), cols = dim(input, 1), tile = pad_32x ? 32 : 1;
    const auto code = dtype(input);
    require(real_type(code),
            "Unsupported input dtype for MXFP8 quantization (must be float32, float16, or bfloat16)");
    launch_quantize_mxfp8_kernel(ptr(input), ptr(output), ptr(block_scales),
        round_up(rows, tile), round_up(cols, tile), rows, cols, code, stream(stream_ptr));
}

void quantize_int8_rowwise(Matrix<> input, Ranked<2, int8_t> output, Ranked<2, float> scales, bool stochastic,
    uint64_t seed, uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0), cols = dim(input, 1);
    require(shape(output, {rows, cols}), "INT8 rowwise quantization output shape mismatch");
    require(shape(scales, {rows, 1}), "INT8 rowwise quantization scale shape mismatch");
    const auto code = dtype(input);
    require(real_type(code), "Unsupported input dtype for INT8 rowwise quantization");
    launch_quantize_int8_rowwise_kernel(ptr(input), output.data(), scales.data(), rows, cols,
                                       code, stochastic, seed, stream(stream_ptr));
}

void quantize_int4_rowwise(Matrix<> input, Ranked<2, int8_t> output, Ranked<2, float> scales, bool stochastic,
    uint64_t seed, uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0), cols = dim(input, 1);
    require(cols % 64 == 0, "INT4 rowwise quantization requires K divisible by 64");
    require(shape(output, {rows, cols / 2}), "INT4 rowwise quantization output shape mismatch");
    require(shape(scales, {rows, 1}), "INT4 rowwise quantization scale shape mismatch");
    const auto code = dtype(input);
    require(real_type(code), "Unsupported input dtype for INT4 rowwise quantization");
    launch_quantize_int4_rowwise_kernel(ptr(input), output.data(), scales.data(), rows, cols,
                                       code, stochastic, seed, stream(stream_ptr));
}

void quantize_int4_rowwise_convrot64(Matrix<> input, Ranked<2, int8_t> output, Ranked<2, float> scales,
    int group_size, bool stochastic, uint64_t seed, uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0), cols = dim(input, 1);
    require(rotation_group(group_size), "INT4 ConvRot quantization requires group_size 16, 64, or 256");
    require(cols % group_size == 0, "INT4 ConvRot quantization requires K divisible by group_size");
    require(shape(output, {rows, cols / 2}), "INT4 ConvRot quantization output shape mismatch");
    require(shape(scales, {rows, 1}), "INT4 ConvRot quantization scale shape mismatch");
    const auto code = dtype(input);
    require(real_type(code), "Unsupported input dtype for INT4 ConvRot quantization");
    launch_quantize_int4_rowwise_convrot64_kernel(ptr(input), output.data(), scales.data(), rows, cols,
                                                 group_size, code, stochastic, seed, stream(stream_ptr));
}

void quantize_int4_rowwise_convrot64_to_int8(Matrix<> input, Ranked<2, int8_t> output, Ranked<2, float> scales,
    int group_size, bool stochastic, uint64_t seed, uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0), cols = dim(input, 1);
    require(shape(output, {rows, cols}), "INT4 ConvRot fallback activation output shape mismatch");
    require(shape(scales, {rows, 1}), "INT4 ConvRot fallback activation scales must have shape [M, 1]");
    require(group_size == 256 && cols % 256 == 0,
            "INT4 ConvRot fallback activation quantization requires group_size 256 and divisible K");
    const auto code = dtype(input);
    require(real_type(code), "Unsupported input dtype for INT4 ConvRot fallback activation quantization");
    launch_quantize_int4_rowwise_convrot64_to_int8_kernel(ptr(input), output.data(), scales.data(), rows, cols,
                                                         group_size, code, stochastic, seed, stream(stream_ptr));
}

void dequantize_int4_convrot64(Ranked<2, int8_t> input, Ranked<1, float> scales, Matrix<> output, int group_size,
    uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0), cols = 2 * dim(input, 1);
    require(rotation_group(group_size), "INT4 ConvRot dequantization requires group_size 16, 64, or 256");
    require(cols % group_size == 0, "INT4 ConvRot dequantization requires K divisible by group_size");
    require(shape(output, {rows, cols}), "INT4 ConvRot dequantization output shape mismatch");
    require(count(scales) == 1 || count(scales) == rows,
            "INT4 ConvRot dequantization scale must be scalar or per-row");
    auto code = dtype(output);
    require(real_type(code), "Unsupported output dtype for INT4 ConvRot dequantization");
    launch_dequantize_int4_convrot64_kernel(input.data(), scales.data(), ptr(output), rows, cols,
                                            count(scales), group_size, code, stream(stream_ptr));
}

void int4_linear(Ranked<2, int8_t> act, Ranked<2, int8_t> weight, Gpu<float> x_scales, Gpu<float> weight_scales,
    Array bias, Matrix<> output, int output_dtype_code, uintptr_t stream_ptr) {
    const Wide m = dim(act, 0), n = dim(weight, 0), k = 2 * dim(act, 1);
    require(2 * dim(weight, 1) == k, "INT4 linear K dimensions do not match");
    require(k % 64 == 0, "INT4 linear requires K divisible by 64");
    require(count(x_scales) == m, "INT4 linear x_scales must have one value per row");
    require(count(weight_scales) == n, "INT4 linear weight_scales must have one value per output channel");
    require(shape(output, {m, n}), "INT4 linear output shape mismatch");
    require(dtype(output) == output_dtype_code, "INT4 linear output dtype code mismatch");
    require(real_type(output_dtype_code), "Unsupported output dtype for INT4 linear");
    const bool biased = count(bias) != 0;
    require(!biased || count(bias) == n, "INT4 linear bias shape mismatch");
    const int bias_code = biased ? floating_dtype(bias, "Unsupported bias dtype for INT4 linear") : output_dtype_code;
    launch_int4_linear_kernel(act.data(), weight.data(), x_scales.data(), weight_scales.data(),
        nonempty(bias), ptr(output), m, n, k, biased, output_dtype_code, bias_code, stream(stream_ptr));
}

void unpack_int4_to_int8(Ranked<2, int8_t> input, Ranked<2, int8_t> output, uintptr_t stream_ptr) {
    require(shape(output, {dim(input, 0), 2 * dim(input, 1)}), "unpack_int4_to_int8 output shape mismatch");
    launch_unpack_int4_to_int8_kernel(input.data(), output.data(), dim(input, 0), dim(input, 1), stream(stream_ptr));
}

struct GemmShape {
    Wide m, n, k;
};

template<class A, class B, class D>
GemmShape gemm_shape(const char* label, const A& a, const B& b, const D& d) {
    const GemmShape dims{dim(a, 0), dim(b, 0), dim(a, 1)};
    if (dim(b, 1) != dims.k)
        throw std::runtime_error(std::string(label) + ": K mismatch");
    if (!shape(d, {dims.m, dims.n}))
        throw std::runtime_error(std::string(label) + ": D shape mismatch");
    return dims;
}

template<class T>
GemmShape checked_cutlass(const char* label, const Matrix<T>& a, const Matrix<T>& b,
                          const Array& bias, const Matrix<>& d, int code,
                          const Gpu<float>& xs, const Gpu<float>& ws) {
    const auto dims = gemm_shape(label, a, b, d);
    const auto error = [label](const char* reason) { return std::string(label) + ": " + reason; };
    if (count(xs) != dims.m) throw std::runtime_error(error("xs must be a length-M vector"));
    if (count(ws) != dims.n) throw std::runtime_error(error("ws must be a length-N vector"));
    if (count(bias) && (count(bias) != dims.n || dtype(bias) != code))
        throw std::runtime_error(error("bias must be empty or a length-N vector in the output dtype"));
    if (!real_type(code))
        throw std::runtime_error(error("out_dtype_code must be 0 (fp32), 1 (fp16), or 2 (bf16)"));
    if (dtype(d) != code)
        throw std::runtime_error(error("output dtype does not match out_dtype_code (0=fp32, 1=fp16, 2=bf16)"));
    return dims;
}

GemmShape fp16_gemm(const char* label, const Matrix<>& a, const Matrix<>& b,
                    const Array& bias, const Matrix<>& d) {
    const auto dims = gemm_shape(label, a, b, d);
    if (dtype(a) != 1 || dtype(b) != 1 || dtype(d) != 1)
        throw std::runtime_error(std::string(label) + ": all tensors must be fp16");
    if (count(bias) && (count(bias) != dims.n || dtype(bias) != 1))
        throw std::runtime_error(std::string(label) + ": bias must be empty or a length-N fp16 vector");
    return dims;
}

template<class X>
void activation_scale(const X& x, Wide m, const char* label) {
    if (!shape(x, {m, 1}))
        throw std::runtime_error(std::string(label) + " activation scale shape mismatch");
}

int channel_bias(const Array& bias, Wide n, int code, const char* label) {
    if (!nonempty(bias)) return code;
    if (bias.ndim() == 0 || dim(bias, 0) != n)
        throw std::runtime_error(std::string(label) + " bias shape mismatch");
    const int bias_code = dtype(bias);
    if (!real_type(bias_code))
        throw std::runtime_error(std::string("Unsupported bias dtype for ") + label);
    return bias_code;
}

struct Event {
    cudaEvent_t handle{};
    Event() { cudaEventCreate(&handle); }
    ~Event() { if (handle) cudaEventDestroy(handle); }
};

bool cutlass_int8_dequant(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Gpu<float> xs, Gpu<float> ws, Array bias,
    Matrix<> d, int out_dtype_code, uintptr_t stream_ptr) {
    const auto [m, n, k] = checked_cutlass("cutlass_int8_dequant", a, b, bias, d, out_dtype_code, xs, ws);
    return launch_cutlass_int8_dequant(a.data(), b.data(), xs.data(), ws.data(), nonempty(bias),
                                      ptr(d), m, n, k, out_dtype_code, stream(stream_ptr));
}

bool cutlass_fp16_linear(Matrix<> a, Matrix<> b, Array bias, Matrix<> d, uintptr_t stream_ptr) {
    const auto [m, n, k] = fp16_gemm("cutlass_fp16_linear", a, b, bias, d);
    return launch_cutlass_fp16_linear(ptr(a), ptr(b), nonempty(bias), ptr(d), m, n, k, stream(stream_ptr));
}

bool cutlass_fp16_linear_residual(Matrix<> a, Matrix<> b, Array bias, Array rscale, Matrix<> resid, Matrix<> d,
    uintptr_t stream_ptr) {
    const auto [m, n, k] = fp16_gemm("cutlass_fp16_linear_residual", a, b, bias, d);
    require(shape(resid, {m, n}) && dtype(resid) == 1,
            "cutlass_fp16_linear_residual: residual must be [M, N] fp16");
    require(count(rscale) == n && dtype(rscale) == 1,
            "cutlass_fp16_linear_residual: rscale must be a length-N fp16 vector");
    return launch_cutlass_fp16_linear_residual(ptr(a), ptr(b), nonempty(bias), ptr(rscale),
                                               ptr(resid), ptr(d), m, n, k, stream(stream_ptr));
}

bool cutlass_int8_dequant_residual(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Gpu<float> xs, Gpu<float> ws,
    Array bias, Array rscale, Matrix<> resid, Matrix<> d, int out_dtype_code, uintptr_t stream_ptr) {
    const auto [m, n, k] = checked_cutlass("cutlass_int8_dequant_residual", a, b, bias, d, out_dtype_code, xs, ws);
    require(shape(resid, {m, n}) && dtype(resid) == out_dtype_code,
            "cutlass_int8_dequant_residual: residual must be [M, N] in the output dtype");
    require(count(rscale) == n && dtype(rscale) == out_dtype_code,
            "cutlass_int8_dequant_residual: rscale must be a length-N vector in the output dtype");
    return launch_cutlass_int8_dequant_residual(a.data(), b.data(), xs.data(), ws.data(), nonempty(bias),
        ptr(rscale), ptr(resid), ptr(d), m, n, k, out_dtype_code, stream(stream_ptr));
}

bool cutlass_int8_dequant_config(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Gpu<float> xs, Gpu<float> ws,
    Matrix<> d, int out_dtype_code, int config, uintptr_t stream_ptr) {
    const auto [m, n, k] = gemm_shape("cutlass_int8_dequant_config", a, b, d);
    return launch_cutlass_int8_dequant_config(a.data(), b.data(), xs.data(), ws.data(),
                                             ptr(d), m, n, k, out_dtype_code, config, stream(stream_ptr));
}

float benchmark_cutlass_int8_dequant_config(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Gpu<float> xs,
    Gpu<float> ws, Matrix<> d, int out_dtype_code, int config, int iterations, uintptr_t stream_ptr) {
    require(iterations > 0, "benchmark_cutlass_int8_dequant_config: iterations must be positive");
    const auto [m, n, k] = gemm_shape("benchmark_cutlass_int8_dequant_config", a, b, d);
    const auto queue = stream(stream_ptr);
    const Event start, end;
    cudaEventRecord(start.handle, queue);
    for (int i = 0; i < iterations; ++i) {
        if (!launch_cutlass_int8_dequant_config(a.data(), b.data(), xs.data(), ws.data(), ptr(d),
                                               m, n, k, out_dtype_code, config, queue))
            return -1.f;
    }
    cudaEventRecord(end.handle, queue);
    cudaEventSynchronize(end.handle);
    float elapsed = 0.f;
    cudaEventElapsedTime(&elapsed, start.handle, end.handle);
    return elapsed;
}

bool cutlass_turing_int8_dequant(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Gpu<float> xs, Gpu<float> ws,
    Array bias, Matrix<> d, int out_dtype_code, uintptr_t stream_ptr) {
    const auto [m, n, k] = gemm_shape("cutlass_turing_int8_dequant", a, b, d);
    require(count(xs) == m, "cutlass_turing_int8_dequant: xs shape mismatch");
    require(count(ws) == 1 || count(ws) == n, "cutlass_turing_int8_dequant: ws shape mismatch");
    return launch_cutlass_turing_int8_dequant(a.data(), b.data(), xs.data(), ws.data(), nonempty(bias),
        ptr(d), m, n, k, out_dtype_code, count(ws) == 1, stream(stream_ptr));
}

bool cutlass_int4_dequant(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Gpu<float> xs, Gpu<float> ws, Array bias,
    Matrix<> d, int out_dtype_code, uintptr_t stream_ptr) {
    const auto [m, n, width] = gemm_shape("cutlass_int4_dequant", a, b, d);
    require(count(xs) == m, "cutlass_int4_dequant: xs shape mismatch");
    require(count(ws) == n, "cutlass_int4_dequant: ws shape mismatch");
    require(real_type(out_dtype_code) && dtype(d) == out_dtype_code,
            "cutlass_int4_dequant: output dtype does not match out_dtype_code (0=fp32, 1=fp16, 2=bf16)");
    require(!count(bias) || (count(bias) == n && dtype(bias) == out_dtype_code),
            "cutlass_int4_dequant: bias must be empty or a length-N vector in the output dtype");
    require(width % 32 == 0, "cutlass_int4_dequant: K must be divisible by 64");
    return launch_cutlass_int4_dequant(a.data(), b.data(), xs.data(), ws.data(), nonempty(bias),
                                      ptr(d), m, n, 2 * width, out_dtype_code, stream(stream_ptr));
}

bool cutlass_turing_int4_dequant(Ranked<2, int8_t> a, Ranked<2, int8_t> b, Gpu<float> xs, Gpu<float> ws,
    Array bias, Matrix<> d, int out_dtype_code, uintptr_t stream_ptr) {
    const auto [m, n, width] = gemm_shape("cutlass_turing_int4_dequant", a, b, d);
    require(count(xs) == m, "cutlass_turing_int4_dequant: xs shape mismatch");
    require(count(ws) == n, "cutlass_turing_int4_dequant: ws shape mismatch");
    return launch_cutlass_turing_int4_dequant(a.data(), b.data(), xs.data(), ws.data(), nonempty(bias),
                                             ptr(d), m, n, 2 * width, out_dtype_code, stream(stream_ptr));
}

void int4_weight_int8_act_gemv_dequant(Ranked<2, int8_t> input, Ranked<2, int8_t> weight,
    Ranked<2, float> x_scales, Gpu<float> weight_scales, Array bias, Matrix<> output, int output_dtype_code,
    uintptr_t stream_ptr) {
    const Wide m = dim(input, 0), n = dim(weight, 0), k = dim(input, 1);
    require(2 * dim(weight, 1) == k, "packed INT4 weight GEMV weight K mismatch");
    activation_scale(x_scales, m, "packed INT4 weight GEMV");
    require(shape(output, {m, n}), "packed INT4 weight GEMV output shape mismatch");
    require(real_type(output_dtype_code), "Invalid packed INT4 weight GEMV output dtype code");
    const int bias_code = channel_bias(bias, n, output_dtype_code, "packed INT4 weight GEMV");
    const auto* add = nonempty(bias);
    launch_int4_weight_int8_act_gemv_dequant_kernel(input.data(), weight.data(), x_scales.data(),
        weight_scales.data(), add, ptr(output), m, n, k, count(weight_scales), add != nullptr,
        output_dtype_code, bias_code, stream(stream_ptr));
}

void int4_weight_int8_act_gemm_dequant_chunked(Ranked<2, int8_t> input, Ranked<2, int8_t> weight,
    Ranked<2, float> x_scales, Gpu<float> weight_scales, Array bias, Matrix<> output,
    Ranked<2, int8_t> weight_workspace, Ranked<2, int32_t> acc_workspace, Gpu<uint8_t> cublas_workspace,
    int64_t chunk_cols, bool allow_sm80_cutlass, int output_dtype_code, uintptr_t stream_ptr) {
    const Wide m = dim(input, 0), n = dim(weight, 0), k = dim(input, 1);
    require(2 * dim(weight, 1) == k, "chunked INT4 weight GEMM weight K mismatch");
    activation_scale(x_scales, m, "chunked INT4 weight GEMM");
    require(shape(output, {m, n}), "chunked INT4 weight GEMM output shape mismatch");
    require(chunk_cols > 0 && chunk_cols <= n, "chunked INT4 weight GEMM invalid chunk_cols");
    require(dim(weight_workspace, 0) >= chunk_cols && dim(weight_workspace, 1) == k,
            "chunked INT4 weight GEMM weight workspace shape mismatch");
    require(dim(acc_workspace, 0) == m && dim(acc_workspace, 1) >= chunk_cols,
            "chunked INT4 weight GEMM accumulator workspace shape mismatch");
    require(count(weight_scales) == 1 || count(weight_scales) == n,
            "chunked INT4 weight GEMM weight scale shape mismatch");
    require(real_type(output_dtype_code), "Invalid chunked INT4 weight GEMM output dtype code");
    const int bias_code = channel_bias(bias, n, output_dtype_code, "chunked INT4 weight GEMM");
    const auto* add = nonempty(bias);
    launch_int4_weight_int8_act_gemm_dequant_chunked_kernel(input.data(), weight.data(), x_scales.data(),
        weight_scales.data(), add, ptr(output), weight_workspace.data(), acc_workspace.data(),
        cublas_workspace.data(), count(cublas_workspace), m, n, k, count(weight_scales), chunk_cols,
        allow_sm80_cutlass, add != nullptr, output_dtype_code, bias_code, stream(stream_ptr));
}

void dequantize_int8_linear(Ranked<2, int32_t> input, Ranked<2, float> x_scales, Gpu<float> weight_scales,
    Array bias, Matrix<> output, int output_dtype_code, uintptr_t stream_ptr) {
    const Wide m = dim(input, 0), n = dim(input, 1);
    activation_scale(x_scales, m, "INT8 linear");
    require(shape(output, {m, n}), "INT8 linear output shape mismatch");
    require(real_type(output_dtype_code), "Invalid INT8 linear output dtype code");
    const int bias_code = channel_bias(bias, n, output_dtype_code, "INT8 linear");
    const auto* add = nonempty(bias);
    launch_dequantize_int8_linear_kernel(input.data(), x_scales.data(), weight_scales.data(),
        add, ptr(output), m, n, count(weight_scales), add != nullptr, output_dtype_code, bias_code, stream(stream_ptr));
}

void quantize_int8_rowwise_convrot(Matrix<> input, Ranked<2, int8_t> output, Ranked<2, float> scales,
    int64_t group_size, bool stochastic, uint64_t seed, uintptr_t stream_ptr) {
    const Wide m = dim(input, 0), k = dim(input, 1);
    require(same_shape(input, output), "INT8 rowwise convrot output shape mismatch");
    require(shape(scales, {m, 1}), "INT8 rowwise convrot scale shape mismatch");
    const int code = dtype(input);
    require(real_type(code), "Unsupported input dtype for INT8 rowwise convrot quantization");
    launch_quantize_int8_rowwise_convrot_kernel(ptr(input), output.data(), scales.data(), m, k,
                                                group_size, code, stochastic, seed, stream(stream_ptr));
}

void rotate_int8_convrot_weight(Matrix<> input, Matrix<> output, int64_t group_size, uintptr_t stream_ptr) {
    require(same_shape(input, output), "ConvRot rotate output shape mismatch");
    const int src = dtype(input), dst = dtype(output);
    require(real_type(src) && real_type(dst), "Unsupported dtype for ConvRot rotate");
    launch_rotate_int8_convrot_weight_kernel(ptr(input), ptr(output), dim(input, 0), dim(input, 1),
                                            group_size, src, dst, stream(stream_ptr));
}

void quantize_int8_convrot_staged(Matrix<> input, Matrix<> rotated, Ranked<2, float> partial_absmax,
    Ranked<2, int8_t> output, Ranked<2, float> scales, int64_t group_size, bool stochastic, uint64_t seed,
    uintptr_t stream_ptr) {
    const Wide m = dim(input, 0), k = dim(input, 1);
    require(same_shape(input, rotated), "ConvRot staged rotated shape mismatch");
    require(same_shape(input, output), "ConvRot staged output shape mismatch");
    require(shape(scales, {m, 1}), "ConvRot staged scale shape mismatch");
    require(shape(partial_absmax, {m, group_size > 0 ? k / group_size : 0}),
            "ConvRot staged partial absmax shape mismatch");
    const int src = dtype(input), tmp = dtype(rotated);
    require(real_type(src) && real_type(tmp), "Unsupported dtype for ConvRot staged quantization");
    launch_quantize_int8_convrot_staged_kernel(ptr(input), ptr(rotated), partial_absmax.data(),
        output.data(), scales.data(), m, k, group_size, src, tmp, stochastic, seed, stream(stream_ptr));
}

void quantize_int8_rowwise_convrot64(Matrix<> input, Ranked<2, int8_t> output, Ranked<2, float> scales,
    int64_t group_size, bool stochastic, int64_t act_code, uint64_t seed, Array act_weight, double act_eps,
    uintptr_t stream_ptr) {
    const Wide m = dim(input, 0), k = dim(output, 1);
    require(dim(output, 0) == m && dim(input, 1) == k * comfy::input_act_width(act_code),
            "INT8 rowwise convrot64 output shape mismatch");
    require(shape(scales, {m, 1}), "INT8 rowwise convrot64 scale shape mismatch");
    const int code = dtype(input);
    require(real_type(code), "Unsupported input dtype for INT8 rowwise convrot64 quantization");
    const auto* norm = nonempty(act_weight);
    if (act_code == comfy::kActRmsNorm) {
        require(norm && count(act_weight) == k, "INT8 rowwise convrot64 rms_norm weight must have K elements");
        require(dtype(act_weight) == code, "INT8 rowwise convrot64 rms_norm weight dtype must match the input");
    }
    launch_quantize_int8_rowwise_convrot64_kernel(ptr(input), output.data(), scales.data(), m, k,
        group_size, code, stochastic, act_code, seed, norm, act_eps, stream(stream_ptr));
}

void dequantize_int8_simple(Gpu<int8_t> input, Gpu<float> scale, Array output, int64_t inner_dim, int scale_mode,
    uintptr_t stream_ptr) {
    const Wide nelem = count(input), scales = count(scale);
    require(count(output) == nelem, "INT8 simple dequantization output shape mismatch");
    require(scale_mode != 0 || scales == 1, "INT8 simple dequantization scalar scale shape mismatch");
    require(scale_mode != 1 || scales == nelem, "INT8 simple dequantization elementwise scale shape mismatch");
    require(scale_mode != 2 || (inner_dim > 0 && nelem % inner_dim == 0 && scales == nelem / inner_dim),
            "INT8 simple dequantization rowwise scale shape mismatch");
    launch_dequantize_int8_simple_kernel(input.data(), scale.data(), ptr(output), nelem, inner_dim, scale_mode,
        floating_dtype(output, "Unsupported output dtype for INT8 simple dequantization"), stream(stream_ptr));
}

void dequantize_int8_convrot_weight(Ranked<2, int8_t> input, Gpu<float> scale, Matrix<> output,
    int64_t group_size, uintptr_t stream_ptr) {
    const Wide rows = dim(input, 0);
    require(same_shape(input, output), "INT8 convrot dequant output shape mismatch");
    require(count(scale) == 1 || count(scale) == rows, "INT8 convrot dequant scale must be scalar or per-row");
    const int code = dtype(output);
    require(real_type(code), "Unsupported output dtype for INT8 convrot dequantization");
    launch_dequantize_int8_convrot_kernel(input.data(), scale.data(), ptr(output), rows, dim(input, 1),
                                          count(scale), group_size, code, stream(stream_ptr));
}

int packed_bits(Wide bytes, Wide n, Wide k) {
    if (bytes == n * k * 9 / 16) return 4;
    if (bytes == n * k * 13 / 16) return 6;
    return 0;
}

void wxa8_group(Wide k, Wide g, const char* label) {
    if (k % 16)
        throw std::runtime_error(std::string(label) + ": K must be a multiple of 16");
    if (g < 4 || (16 % g && g % 16))
        throw std::runtime_error(std::string(label) + ": G must be >=4 and divide 16 or be a multiple of 16");
}

int canonical_bits(Wide width, Wide k, Wide g, bool lookup, const char* label) {
    const auto bits = k > 0 ? width * 8 / k : 0;
    if ((bits != 4 && bits != 6) || width * 8 != k * bits)
        throw std::runtime_error(std::string(label) + ": packed width must be K/2 (4-bit) or 3K/4 (6-bit)");
    if (bits == 6) {
        if (k % 32 || g < 16 || g % 16)
            throw std::runtime_error(std::string(label) + ": 6-bit storage needs K % 32 == 0 and G a multiple of 16");
        if (lookup)
            throw std::runtime_error(std::string(label) + ": 6-bit storage has no codebook");
    }
    return bits;
}

using Codebook = std::optional<Ranked<1, float>>;
using VectorBias = std::optional<Ranked<1>>;

template<auto Launch, class Scale>
void grouped_decode(const Matrix<int8_t>& weight, const Scale& scales, const Codebook& lut,
                    const Matrix<int8_t>& out, Wide group, uintptr_t handle) {
    const Wide n = dim(weight, 0), k = dim(out, 1);
    const int bits = canonical_bits(dim(weight, 1), k, group, bool(lut), "dequant_int4_grouped");
    wxa8_group(k, group, "dequant_int4_grouped");
    require(k % group == 0, "dequant_int4_grouped: K must be divisible by G");
    require(shape(scales, {n, k / group}), "dequant_int4_grouped: s_rel must have shape [N, K/G]");
    require(dim(out, 0) == n, "dequant_int4_grouped: out must be [N, K]");
    require(!lut || count(*lut) == 16, "dequant_int4_grouped: codebook must be [16]");
    Launch(weight.data(), scales.data(), ptr(lut), out.data(), n, k, group, bits, stream(handle));
}

template<class W, class S, class XS>
int wxa8_operands(GemmShape dims, const W& w, const S& rel, const XS& xs,
                  const Ranked<1, float>& channel, const Codebook& lut, const VectorBias& bias,
                  const Matrix<>& out, Wide g, int code, bool tiled) {
    const auto [m, n, k] = dims;
    wxa8_group(k, g, "w4a8_codebook_gemm");
    int bits = 0;
    if (tiled) {
        require(n > 0 && n % 16 == 0 && k > 0 && k % 256 == 0 && g == 16 &&
                w.ndim() == 1 && w.stride(0) == 1 && !count(rel),
                "w4a8_codebook_gemm: invalid packed storage geometry");
        bits = packed_bits(count(w), n, k);
        require(bits != 0, "w4a8_codebook_gemm: invalid packed weight size");
    } else {
        require(packed_matrix(w) && dim(w, 0) == n && packed_matrix(rel),
                "w4a8_codebook_gemm: canonical weight and scales must be contiguous matrices");
        bits = canonical_bits(dim(w, 1), k, g, bool(lut), "w4a8_codebook_gemm");
        require(shape(rel, {n, k / g}), "w4a8_codebook_gemm: s_rel must be [N, K/G]");
    }
    require(k % g == 0, "w4a8_codebook_gemm: K must be divisible by G");
    require(count(xs) == m, "w4a8_codebook_gemm: xs must have M values");
    require(count(channel) == n, "w4a8_codebook_gemm: s_channel must be [N]");
    require(!lut || count(*lut) == 16, "w4a8_codebook_gemm: codebook must be [16]");
    require(!bias || (count(*bias) == n && dtype(*bias) == code),
            "w4a8_codebook_gemm: bias must be [N] in the output dtype");
    require(real_type(code), "w4a8_codebook_gemm: out_dtype_code must be 0 (fp32), 1 (fp16), or 2 (bf16)");
    require(dtype(out) == code,
            "w4a8_codebook_gemm: out dtype does not match out_dtype_code (0=fp32, 1=fp16, 2=bf16)");
    require(shape(out, {m, n}), "w4a8_codebook_gemm: out must be [M, N]");
    return bits;
}

void wxa8_workspace(const Matrix<int8_t>& workspace, Wide m, Wide k, Wide chunk) {
    require(chunk <= 0 || (dim(workspace, 1) == k && dim(workspace, 0) >= std::min(chunk, m)),
            "w4a8_codebook_gemm: workspace must be [>=min(chunk_cols,N), K] int8");
}

void gemv_residual(const Optional& residual, const Optional& scale, Wide n, int code) {
    if (residual) {
        require(count(*residual) == n && dtype(*residual) == code,
                "INT8 GEMV residual must have N elements in the output dtype");
        require(scale && count(*scale) == n && dtype(*scale) == code,
                "INT8 GEMV residual scale must have N elements in the output dtype");
    }
}

void dequant_int4_grouped_to_int8(Ranked<2, int8_t> qw, Ranked<2, float> s_rel, std::optional<Ranked<1, float>> codebook,
    Ranked<2, int8_t> out, int64_t G, uintptr_t stream_ptr) {
    grouped_decode<launch_dequant_int4_grouped_to_int8>(qw, s_rel, codebook, out, G, stream_ptr);
}

void dequant_int4_grouped_to_int8_e4m3(Ranked<2, int8_t> qw, Ranked<2, uint8_t> s_rel, std::optional<Ranked<1, float>> codebook,
    Ranked<2, int8_t> out, int64_t G, uintptr_t stream_ptr) {
    grouped_decode<launch_dequant_int4_grouped_to_int8_e4m3>(qw, s_rel, codebook, out, G, stream_ptr);
}

void quantize_w4a8_convrot(Matrix<> rotated, Ranked<1, float> codebook, Ranked<2, int8_t> packed,
    Ranked<2, uint8_t> s_rel, Ranked<1, float> s_channel, bool stochastic, uint64_t seed, uintptr_t stream_ptr) {
    const Wide n = dim(rotated, 0), k = dim(rotated, 1);
    const int code = dtype(rotated);
    require(real_type(code), "quantize_w4a8_convrot: rotated must be fp32/fp16/bf16");
    require(n > 0, "quantize_w4a8_convrot: N must be positive");
    require(k > 0 && k % 16 == 0, "quantize_w4a8_convrot: K must be a positive multiple of 16");
    require(shape(packed, {n, k / 2}), "quantize_w4a8_convrot: packed must be [N, K/2]");
    require(shape(s_rel, {n, k / 16}), "quantize_w4a8_convrot: s_rel must be [N, K/16]");
    require(count(s_channel) == n, "quantize_w4a8_convrot: s_channel must be [N]");
    require(count(codebook) == 16, "quantize_w4a8_convrot: codebook must be [16]");
    require(launch_quantize_w4a8_convrot(ptr(rotated), codebook.data(), packed.data(), s_rel.data(),
                                        s_channel.data(), n, k, code, stochastic, seed, stream(stream_ptr)),
            "quantize_w4a8_convrot: launch failed (group scales exceed shared memory, or invalid launch config)");
}

bool quantize_wxa8_convrot_fused(Matrix<> weight, Gpu<float> codebook, Ranked<2, int8_t> packed,
    Ranked<2, uint8_t> s_rel, Ranked<1, float> s_channel, int64_t bits, int64_t group_size, bool stochastic,
    uint64_t seed, uintptr_t stream_ptr) {
    const Wide n = dim(weight, 0), k = dim(weight, 1);
    const int code = dtype(weight);
    require(real_type(code), "quantize_wxa8_convrot_fused: weight must be fp32/fp16/bf16");
    require(n > 0, "quantize_wxa8_convrot_fused: N must be positive");
    require((bits == 4 && group_size == 16) ||
            (bits == 6 && (group_size == 16 || group_size == 32 || group_size == 64)),
            "quantize_wxa8_convrot_fused: bits/group_size must be 4/16 or 6/{16,32,64}");
    require(k % 256 == 0 && k % group_size == 0,
            "quantize_wxa8_convrot_fused: K must be a multiple of 256 and of group_size");
    require(shape(packed, {n, k * bits / 8}), "quantize_wxa8_convrot_fused: packed must be [N, K*bits/8]");
    require(shape(s_rel, {n, k / group_size}), "quantize_wxa8_convrot_fused: s_rel must be [N, K/group_size]");
    require(count(s_channel) == n, "quantize_wxa8_convrot_fused: s_channel must be [N]");
    require(bits != 4 || count(codebook) == 16, "quantize_wxa8_convrot_fused: codebook must be [16] at 4 bits");
    return launch_quantize_wxa8_convrot_fused(ptr(weight), bits == 4 ? codebook.data() : nullptr,
        packed.data(), s_rel.data(), s_channel.data(), n, k, bits, group_size, code, stochastic, seed, stream(stream_ptr));
}

void pack_w4a8_mma_inplace(Ranked<1, int8_t> data, Ranked<2, uint8_t> scales, Ranked<1, uint8_t> scratch,
    uintptr_t stream_ptr) {
    const Wide n = dim(scales, 0), k = 16 * dim(scales, 1);
    const int bits = packed_bits(count(data), n, k);
    require(bits && n > 0 && n % 16 == 0 && k > 0 && k % 256 == 0 && packed_matrix(scales) &&
            data.stride(0) == 1 && scratch.stride(0) == 1 && count(scratch) >= 2 * k * bits,
            "pack_w4a8_mma_inplace: invalid storage or scratch geometry");
    launch_pack_w4a8_mma_inplace(data.data(), scales.data(), scratch.data(), n, k, bits, stream(stream_ptr));
}

void memmove_bytes(Ranked<1, uint8_t> dst, Ranked<1, uint8_t> src, Ranked<1, int32_t> flags,
    uintptr_t stream_ptr) {
    const Wide bytes = count(dst);
    require(count(src) == bytes && bytes % 16 == 0 && src.stride(0) == 1 && dst.stride(0) == 1 &&
            reinterpret_cast<uintptr_t>(dst.data()) % 16 == 0 && reinterpret_cast<uintptr_t>(src.data()) % 16 == 0 &&
            flags.stride(0) == 1 && count(flags) >= memmove_flag_count(bytes),
            "memmove: ranges must be equal, 16-byte aligned multiples of 16 bytes with enough flags");
    launch_memmove(dst.data(), src.data(), bytes, flags.data(), stream(stream_ptr));
}

bool w4a8_codebook_gemm_chunked(Ranked<2, int8_t> xq, Gpu<int8_t> weight, Gpu<uint8_t> s_rel, std::optional<Ranked<1, float>> codebook, Ranked<1, float> s_channel, Ranked<1, float> xs, std::optional<Ranked<1>> bias,
    Ranked<2, int8_t> workspace, Matrix<> out, int64_t G, int64_t chunk_cols, int out_dtype_code,
    uintptr_t stream_ptr, bool mma_packed) {
    const Wide m = dim(xq, 0), n = count(s_channel), k = dim(xq, 1);
    const auto bits = wxa8_operands({m, n, k}, weight, s_rel, xs, s_channel, codebook, bias, out,
                                   G, out_dtype_code, mma_packed);
    wxa8_workspace(workspace, n, k, chunk_cols);
    return launch_w4a8_codebook_gemm_chunked(xq.data(), weight.data(), s_rel.data(), ptr(codebook),
        s_channel.data(), xs.data(), ptr(bias), workspace.data(), ptr(out), m, n, k, G, chunk_cols, bits,
        mma_packed, out_dtype_code, stream(stream_ptr));
}

bool w4a8_codebook_linear_chunked(Matrix<> input, Ranked<2, int8_t> xq, Ranked<2, float> xs, Gpu<int8_t> weight, Gpu<uint8_t> s_rel, std::optional<Ranked<1, float>> codebook, Ranked<1, float> s_channel, std::optional<Ranked<1>> bias,
    Ranked<2, int8_t> workspace, Matrix<> out, int64_t convrot_group_size, int64_t G, int64_t chunk_cols,
    int out_dtype_code, uintptr_t stream_ptr, bool mma_packed) {
    const Wide m = dim(input, 0), n = count(s_channel), k = dim(input, 1);
    require(shape(xq, {m, k}), "w4a8_codebook_linear: xq must be [M, K]");
    require(shape(xs, {m, 1}), "w4a8_codebook_linear: xs must be [M, 1]");
    require(packed_matrix(input) && packed_matrix(xq) && packed_matrix(xs),
            "w4a8_codebook_linear: input, xq, and xs must be contiguous");
    require(s_channel.stride(0) == 1 && packed_matrix(workspace) && packed_matrix(out) &&
            linear_vector(codebook) && linear_vector(bias),
            "w4a8_codebook_linear: weight metadata, workspace, and out must be contiguous");
    const int code = dtype(input);
    require(real_type(code), "w4a8_codebook_linear: input must be fp32, fp16, or bf16");
    const auto bits = wxa8_operands({m, n, k}, weight, s_rel, xs, s_channel, codebook, bias, out,
                                   G, out_dtype_code, mma_packed);
    wxa8_workspace(workspace, n, k, chunk_cols);
    const auto queue = stream(stream_ptr);
    launch_quantize_int8_rowwise_convrot_kernel(ptr(input), xq.data(), xs.data(), m, k,
                                                convrot_group_size, code, false, 0, queue);
    return launch_w4a8_codebook_gemm_chunked(xq.data(), weight.data(), s_rel.data(), ptr(codebook),
        s_channel.data(), xs.data(), ptr(bias), workspace.data(), ptr(out), m, n, k, G, chunk_cols, bits,
        mma_packed, out_dtype_code, queue);
}

bool w4a8_codebook_gemv(Matrix<> input, Ranked<2, int8_t> xq, Ranked<2, float> xs, Ranked<2, int8_t> weight, Ranked<2, uint8_t> s_rel, std::optional<Ranked<1, float>> codebook, Ranked<1, float> s_channel, std::optional<Ranked<1>> bias,
    Matrix<> out, int64_t convrot_group_size, int64_t G, int out_dtype_code, uintptr_t stream_ptr) {
    const Wide m = dim(input, 0), n = dim(weight, 0), k = dim(input, 1);
    require(shape(xq, {m, k}) && shape(xs, {m, 1}), "w4a8_codebook_gemv: xq must be [M, K] and xs [M, 1]");
    require(packed_matrix(input) && packed_matrix(xq) && packed_matrix(xs),
            "w4a8_codebook_gemv: input, xq, and xs must be contiguous");
    require(packed_matrix(weight) && packed_matrix(s_rel) && packed_matrix(out) &&
            s_channel.stride(0) == 1 && linear_vector(codebook) && linear_vector(bias),
            "w4a8_codebook_gemv: weight metadata and out must be contiguous");
    require(G >= 16 && G % 16 == 0, "w4a8_codebook_gemv: G must be a multiple of 16");
    const auto bits = wxa8_operands({m, n, k}, weight, s_rel, xs, s_channel, codebook, bias, out,
                                   G, out_dtype_code, false);
    const int code = dtype(input);
    require(real_type(code), "w4a8_codebook_gemv: input must be fp32, fp16, or bf16");
    const auto queue = stream(stream_ptr);
    launch_quantize_int8_rowwise_convrot_kernel(ptr(input), xq.data(), xs.data(), m, k,
                                                convrot_group_size, code, false, 0, queue);
    return launch_w4a8_codebook_gemv(xq.data(), weight.data(), s_rel.data(), ptr(codebook), s_channel.data(),
        xs.data(), ptr(bias), ptr(out), m, n, k, G, bits, out_dtype_code, queue);
}

bool w4a8_codebook_mma_linear(Matrix<> input, std::optional<Matrix<>> rotated, std::optional<Ranked<2, float>> partial_absmax, Optional act_weight, double act_eps, int64_t act_code, Ranked<2, int8_t> xq, Ranked<1, int8_t> weight, std::optional<Ranked<2, int8_t>> decode_lut, Ranked<1, float> s_channel, Ranked<2, float> xs, std::optional<Ranked<1, float>> bias, std::optional<Matrix<>> residual, std::optional<Ranked<1>> residual_scale,
    Ranked<2, int32_t> workspace, Ranked<1, int32_t> counters, Matrix<> out, int64_t convrot_group_size,
    int64_t G, int out_dtype_code, uintptr_t stream_ptr) {
    const Wide m = dim(xq, 0), n = count(s_channel), k = dim(xq, 1);
    const Wide width = k * comfy::input_act_width(act_code);
    const int code = dtype(input);
    require(m <= 8 && convrot_group_size > 0 && k % convrot_group_size == 0 && G != 0 && k % G == 0 &&
            n % 16 == 0 && shape(input, {m, width}) && shape(xs, {m, 1}),
            "w4a8_codebook_mma_linear shape mismatch or M > 8");
    const int bits = packed_bits(count(weight), n, k);
    require(bits != 0, "w4a8_codebook_mma_linear weight is not a 4- or 6-bit record stream");
    require(act_code == comfy::kActNone || act_code == comfy::kActSwiGLU || act_code == comfy::kActRmsNorm,
            "w4a8_codebook_mma_linear act_code must be none, swiglu, or rms_norm");
    const bool with_norm = act_weight && count(*act_weight) > 0;
    require(act_code != comfy::kActRmsNorm ||
            (with_norm && count(*act_weight) == k && act_weight->stride(0) == 1 && dtype(*act_weight) == code),
            "w4a8_codebook_mma_linear rms_norm weight must be K contiguous elements in the input dtype");
    require(bool(rotated) == bool(partial_absmax) &&
            (!rotated || (shape(*rotated, {m, k}) && packed_matrix(*rotated) && dtype(*rotated) == code &&
             shape(*partial_absmax, {m, k / convrot_group_size}) && packed_matrix(*partial_absmax))),
            "w4a8_codebook_mma_linear staged scratch mismatch");
    require(bits != 4 || (decode_lut && shape(*decode_lut, {256, 16}) && packed_matrix(*decode_lut)),
            "w4a8_codebook_mma_linear decode LUT must be contiguous [256, 16]");
    require((!bias || count(*bias) == n) && shape(workspace, {m, n}) && count(counters) == n / 16 &&
            counters.stride(0) == 1 && shape(out, {m, n}) && dtype(out) == out_dtype_code,
            "w4a8_codebook_mma_linear workspace, counters, output, or bias mismatch");
    require(bool(residual) == bool(residual_scale) &&
            (!residual || (shape(*residual, {m, n}) && packed_matrix(*residual) && dtype(*residual) == out_dtype_code &&
             count(*residual_scale) == n && linear_vector(residual_scale) && dtype(*residual_scale) == out_dtype_code)),
            "w4a8_codebook_mma_linear residual must be [M, N] contiguous with a [N] scale, both in the output dtype");
    require(packed_matrix(input) && packed_matrix(xq) && packed_matrix(xs) && packed_matrix(workspace) &&
            packed_matrix(out) && weight.stride(0) == 1 && s_channel.stride(0) == 1,
            "w4a8_codebook_mma_linear requires contiguous tensors");
    require(real_type(code), "w4a8_codebook_mma_linear input must be fp32, fp16, or bf16");
    const auto queue = stream(stream_ptr);
    if (!launch_quantize_int8_convrot_cluster_kernel(ptr(input), with_norm ? ptr(act_weight) : nullptr,
                                                     act_eps, act_code, xq.data(), xs.data(), m, k, code, queue)) {
        require(act_code == comfy::kActNone && rotated,
            "w4a8_codebook_mma_linear: fused activation quantizer unsupported here (needs sm_90+ and K % 256 == 0); apply the activation eagerly");
        launch_quantize_int8_convrot_staged_kernel(ptr(input), ptr(rotated), ptr(partial_absmax), xq.data(),
                                                  xs.data(), m, k, convrot_group_size, code, code, false, 0, queue);
    }
    return launch_w4a8_codebook_mma(xq.data(), weight.data(), ptr(decode_lut), s_channel.data(), xs.data(),
        ptr(bias), ptr(residual), ptr(residual_scale), workspace.data(), counters.data(), ptr(out),
        m, n, k, G, bits, out_dtype_code, queue);
}

void int8_gemv_dequant(Ranked<2, int8_t> input, Ranked<2, int8_t> weight, Ranked<2, float> x_scales,
    Gpu<float> weight_scales, Array bias, Matrix<> output, int output_dtype_code, uintptr_t stream_ptr,
    Optional residual, Optional residual_scale) {
    const Wide m = dim(input, 0), n = dim(weight, 0), k = dim(input, 1);
    require(m == 1 || m == 2, "INT8 GEMV dequant expects M == 1 or M == 2");
    require(dim(weight, 1) == k, "INT8 GEMV weight K mismatch");
    activation_scale(x_scales, m, "INT8 GEMV");
    require(shape(output, {m, n}), "INT8 GEMV output shape mismatch");
    require(real_type(output_dtype_code), "Invalid INT8 GEMV output dtype code");
    const int bias_code = channel_bias(bias, n, output_dtype_code, "INT8 GEMV");
    gemv_residual(residual, residual_scale, n, output_dtype_code);
    const auto* add = nonempty(bias);
    launch_int8_gemv_dequant_kernel(input.data(), weight.data(), x_scales.data(), weight_scales.data(),
        add, ptr(output), m, n, k, count(weight_scales), add != nullptr, output_dtype_code, bias_code,
        ptr(residual), residual ? ptr(residual_scale) : nullptr, stream(stream_ptr));
}

void int8_linear_m1(Matrix<> input, Array q_scratch, Array x_scales, Ranked<2, int8_t> weight,
    Gpu<float> weight_scales, Array bias, Matrix<> output, int output_dtype_code, bool convrot, int group_size,
    int act_code, Array act_weight, float act_eps, uintptr_t stream_ptr, Optional residual,
    Optional residual_scale) {
    const Wide n = dim(weight, 0), k = dim(weight, 1);
    require(dim(input, 0) == 1, "INT8 M=1 linear expects input M == 1");
    require(!act_code || convrot, "INT8 M=1 linear input activation requires convrot");
    require(dim(input, 1) == k * comfy::input_act_width(act_code), "INT8 M=1 linear weight K mismatch");
    if (!convrot) {
        require(shape(q_scratch, {1, k}) && q_scratch.dtype() == nb::dtype<int8_t>(),
                "INT8 M=1 linear q scratch shape mismatch");
        require(shape(x_scales, {1, 1}) && x_scales.dtype() == nb::dtype<float>(),
                "INT8 M=1 linear activation scale shape mismatch");
    }
    require(shape(output, {1, n}), "INT8 M=1 linear output shape mismatch");
    require(real_type(output_dtype_code), "Invalid INT8 M=1 linear output dtype code");
    require(!convrot || (group_size == 256 && k % 256 == 0),
            "INT8 M=1 ConvRot linear requires group_size 256 and K divisible by 256");
    const int code = dtype(input);
    require(real_type(code), "Unsupported input dtype for INT8 M=1 linear");
    const int bias_code = channel_bias(bias, n, output_dtype_code, "INT8 M=1 linear");
    gemv_residual(residual, residual_scale, n, output_dtype_code);
    require(!residual || k % 4 == 0, "INT8 M=1 linear fused residual requires K divisible by 4");
    const auto queue = stream(stream_ptr);
    const auto* add = nonempty(bias);
    const auto* rscale = residual ? ptr(residual_scale) : nullptr;
    if (convrot) {
        const auto* norm = nonempty(act_weight);
        require(!norm || (act_weight.ndim() && dim(act_weight, 0) == k), "INT8 M=1 linear act weight shape mismatch");
        require(!norm || dtype(act_weight) == code, "INT8 M=1 linear act weight must match the input dtype");
        launch_int8_gemv_convrot_fused_kernel(ptr(input), code, act_code, norm, act_eps, weight.data(),
            weight_scales.data(), add, add != nullptr, bias_code, ptr(output), output_dtype_code, n, k,
            count(weight_scales), ptr(residual), rscale, queue);
    } else {
        launch_quantize_int8_rowwise_kernel(ptr(input), ptr(q_scratch), ptr(x_scales), 1, k, code, false, 0, queue);
        launch_int8_gemv_dequant_kernel(ptr(q_scratch), weight.data(), ptr(x_scales), weight_scales.data(),
            add, ptr(output), 1, n, k, count(weight_scales), add != nullptr, output_dtype_code, bias_code,
            ptr(residual), rscale, queue);
    }
}

template<size_t... Axes>
auto strides(const Array& a, bool present, std::index_sequence<Axes...>) {
    return std::make_tuple((present ? a.stride(Axes) : Wide(0))...);
}

template<size_t N> auto strides(const Array& a, bool present = true) {
    return strides(a, present, std::make_index_sequence<N>{});
}

bool rotary_shape(const Array& f, const Array& x, Wide rot) {
    if (f.ndim() != 6 || dim(f, 3) != rot / 2 || dim(f, 4) != 2 || dim(f, 5) != 2)
        return false;
    for (size_t axis = 0; axis < 3; ++axis) {
        if (dim(f, axis) != 1 && dim(f, axis) != dim(x, axis))
            return false;
    }
    return true;
}

bool rope_scale(const Array& a, Wide d) { return shape(a, {d}); }

void launch_normalized_rope(const Array& q, const Array& k, const Array& f, const Array& qs,
                            const Array& ks, const Array& qo, const Array& ko, Wide rot,
                            float eps, bool paired, bool split_half, uintptr_t handle) {
    std::apply(launch_rms_rope_kernel, std::tuple_cat(
        std::make_tuple(ptr(q), paired ? ptr(k) : nullptr, ptr(f), ptr(qs), paired ? ptr(ks) : nullptr,
            ptr(qo), paired ? ptr(ko) : nullptr, dim(q, 0), dim(q, 1), dim(q, 2), dim(q, 3), rot,
            dim(f, 0), dim(f, 1), dim(f, 2)),
        strides<4>(q), strides<4>(k, paired), strides<4>(qo), strides<4>(ko, paired), strides<6>(f),
        std::make_tuple(qs.stride(0), paired ? ks.stride(0) : 0, eps, dtype(q), dtype(f), dtype(qs),
                        paired, split_half, stream(handle))));
}

int svd_dtype(const Array& a) {
    const int code = dtype(a);
    require(code >= 0, "svdquant: unsupported dtype");
    return code;
}

void apply_rope(Array xq, Array freqs, Array xq_out, nb::object xk_obj, nb::object xk_out_obj,
    uintptr_t stream_ptr, bool split_half) {
    require(xq.ndim() == 4 && freqs.ndim() == 6, "apply_rope requires a 4D input and 6D freqs");
    const Wide d = dim(xq, 3);
    require(d > 0 && d % 2 == 0, "apply_rope requires a positive, even head dimension");
    require(rotary_shape(freqs, xq, d), "apply_rope freqs shape is not broadcastable to input");
    require(same_shape(xq_out, xq), "Output shape must match input shape");
    const bool paired = !xk_obj.is_none();
    require(paired == !xk_out_obj.is_none(), "xk and xk_out must both be provided or both be None");
    Array k, ko;
    const int code = dtype(xq), freq_code = dtype(freqs);
    if (paired) {
        k = nb::cast<Array>(xk_obj);
        ko = nb::cast<Array>(xk_out_obj);
        require(same_shape(k, xq), "xk shape must match xq shape");
        require(same_shape(ko, xq), "xk_out shape must match xq shape");
        require(dtype(k) == code && dtype(ko) == code, "apply_rope inputs and outputs must share dtype");
    }
    require(half_type(code) && dtype(xq_out) == code, "apply_rope inputs and outputs must share an FP16/BF16 dtype");
    require(real_type(freq_code), "apply_rope frequencies must be FP32, FP16, or BF16");
    std::apply(launch_apply_rope_kernel, std::tuple_cat(
        std::make_tuple(ptr(xq), paired ? ptr(k) : nullptr, ptr(freqs), ptr(xq_out), paired ? ptr(ko) : nullptr,
                        dim(xq, 0), dim(xq, 1), dim(xq, 2), d, dim(freqs, 0), dim(freqs, 1), dim(freqs, 2)),
        strides<4>(xq), strides<4>(k, paired), strides<4>(xq_out), strides<4>(ko, paired), strides<6>(freqs),
        std::make_tuple(code, freq_code, paired, split_half, stream(stream_ptr))));
}

void rms_rope(Array q, Array k, Array freqs, Array q_scale, Array k_scale, Array q_out, Array k_out,
    float epsilon, uintptr_t stream_ptr, bool split_half, int64_t rot_dim) {
    require(q.ndim() == 4 && k.ndim() == 4 && q_out.ndim() == 4 && k_out.ndim() == 4,
            "rms_rope Q/K inputs and outputs must be 4D BHND or BNHD tensors");
    require(same_shape(q, k) && same_shape(q, q_out) && same_shape(q, k_out),
            "rms_rope Q/K input and output shapes must match");
    const Wide d = dim(q, 3), rot = rot_dim > 0 ? rot_dim : d;
    require(d >= 32 && d % 32 == 0, "native rms_rope requires head_dim to be a positive multiple of 32");
    require(rot <= d && rot % 2 == 0, "rms_rope rot_dim must be an even value <= head_dim");
    require(rotary_shape(freqs, q, rot), "rms_rope freqs shape must broadcast to Q/K");
    require(rope_scale(q_scale, d) && rope_scale(k_scale, d),
            "rms_rope scales must be 1D tensors of length head_dim");
    const int code = dtype(q), weights = dtype(q_scale);
    require(half_type(code) && dtype(k) == code && dtype(q_out) == code && dtype(k_out) == code,
            "rms_rope Q/K inputs and outputs must share an FP16/BF16 dtype");
    require(dtype(freqs) >= 0 && weights >= 0 && dtype(k_scale) == weights,
            "rms_rope frequencies/scales must be FP32, FP16, or BF16; scale dtypes must match");
    launch_normalized_rope(q, k, freqs, q_scale, k_scale, q_out, k_out, rot, epsilon, true, split_half, stream_ptr);
}

void rms_rope1(Array q, Array freqs, Array q_scale, Array q_out, float epsilon, uintptr_t stream_ptr,
    bool split_half) {
    require(q.ndim() == 4 && q_out.ndim() == 4, "rms_rope1 input and output must be 4D BHND or BNHD tensors");
    require(same_shape(q, q_out), "rms_rope1 output shape must match input shape");
    const Wide d = dim(q, 3);
    require(d >= 32 && d % 32 == 0, "native rms_rope1 requires head_dim to be a positive multiple of 32");
    require(rotary_shape(freqs, q, d), "rms_rope1 freqs shape must broadcast to input");
    require(rope_scale(q_scale, d), "rms_rope1 scale must be a 1D tensor of length head_dim");
    require(half_type(dtype(q)) && dtype(q_out) == dtype(q), "rms_rope1 input/output must share an FP16/BF16 dtype");
    require(dtype(freqs) >= 0 && dtype(q_scale) >= 0, "rms_rope1 frequencies and scale must be FP32, FP16, or BF16");
    launch_normalized_rope(q, {}, freqs, q_scale, {}, q_out, {}, d, epsilon, false, split_half, stream_ptr);
}

void svdquant_quantize_w4a4(Array x, Array smooth, Array lora_down, Array q_x, Array ascales, Array lora_act,
    bool act_unsigned, uintptr_t stream_ptr) {
    launch_svdquant_quantize_w4a4_kernel(ptr(x), ptr(smooth), ptr(lora_down), ptr(q_x), ptr(ascales), ptr(lora_act),
        dim(x, 0), dim(q_x, 0), dim(x, 1), dim(lora_down, 1), svd_dtype(x), act_unsigned, stream(stream_ptr));
}

void svdquant_scaled_mm_w4a4(Array act, Array wgt, Array ascales, Array wscales, Array lora_act_in,
    Array lora_up, Array bias, Array out, bool act_unsigned, bool fast_accum, bool shared_scale, bool fuse_lora,
    uintptr_t stream_ptr) {
    const Wide tiles = dim(wgt, 0), k = 2 * dim(act, 1);
    const bool tiled = wgt.ndim() == 4;
    const int code = svd_dtype(out);
    require(!fuse_lora || svd_dtype(lora_act_in) == code,
            "svdquant_scaled_mm_w4a4: fused LoRA-up requires lora_act_in dtype to match output/lora_up dtype");
    if (tiled) {
        require(shape(wgt, {tiles, k / 64, 32, 128}),
                "svdquant_scaled_mm_w4a4: tile-packed weight must have shape (N/128, K/64, 32, 128)");
        require(shape(wscales, {tiles, k / 64, 128}),
                "svdquant_scaled_mm_w4a4: tile-packed wscales must have shape (N/128, K/64, 128)");
    }
    launch_svdquant_scaled_mm_w4a4_kernel(ptr(act), ptr(wgt), ptr(ascales), ptr(wscales), ptr(lora_act_in),
        ptr(lora_up), nonempty(bias), ptr(out), dim(act, 0), tiled ? tiles * 128 : tiles, k, dim(lora_act_in, 1),
        act_unsigned, code, tiled, fast_accum, shared_scale, fuse_lora, stream(stream_ptr));
}

void awq_w4a16(Array x, Array qweight, Array wscales, Array wzeros, Array out, int group_size,
    uintptr_t stream_ptr) {
    const auto code = svd_dtype(x);
    require(half_type(code), "awq_w4a16: only fp16 (1) and bf16 (2) activations supported");
    launch_awq_w4a16_kernel(ptr(x), ptr(qweight), ptr(wscales), ptr(wzeros), ptr(out),
        dim(x, 0), dim(qweight, 0), dim(x, 1), group_size, code, stream(stream_ptr));
}

void na3d(Array q, Array k, Array v, Array out, int64_t batch, int64_t t_size, int64_t h_size, int64_t w_size,
    int64_t num_heads, int64_t head_dim, int64_t kt, int64_t kh, int64_t kw, int causal_t, int causal_h,
    int causal_w, float scale, int dtype_code, uintptr_t stream_ptr) {
    launch_na3d_kernel(ptr(q), ptr(k), ptr(v), ptr(out), batch, t_size, h_size, w_size, num_heads,
                      head_dim, kt, kh, kw, causal_t, causal_h, causal_w, scale, dtype_code, stream(stream_ptr));
}

void adaln(Array x, Array scale, Array shift, Array out, int64_t N, int64_t D, int64_t scale_group,
    int64_t shift_group, float eps, int dtype_code, uintptr_t stream_ptr) {
    launch_adaln_kernel(ptr(x), ptr(scale), ptr(shift), ptr(out), N, D, scale_group, shift_group,
                       eps, dtype_code, true, stream(stream_ptr));
}

void rms_adaln(Array x, Array scale, Array shift, Array out, int64_t N, int64_t D, int64_t scale_group,
    int64_t shift_group, float eps, int dtype_code, uintptr_t stream_ptr) {
    launch_adaln_kernel(ptr(x), ptr(scale), ptr(shift), ptr(out), N, D, scale_group, shift_group,
                       eps, dtype_code, false, stream(stream_ptr));
}

bool cutlass_fp16_conv3d(Array x, Array w, Array bias, Array residual, Array out, int64_t N, int64_t D,
    int64_t H, int64_t W, int64_t C, int64_t K, int64_t T, int64_t R, int64_t S, int64_t sd, int64_t sh,
    int64_t sw, uintptr_t stream_ptr, int64_t config, int64_t xs_w, int64_t xs_h, int64_t xs_d, int64_t xs_n,
    int64_t os_w, int64_t os_h, int64_t os_d, int64_t os_n) {
    for (Wide pitch : {xs_w, xs_h, xs_d, xs_n, os_w, os_h, os_d, os_n})
        argument(pitch >= 0 && pitch <= INT32_MAX, "cutlass_fp16_conv3d: stride out of range");
    argument(sd > 0 && sh > 0 && sw > 0, "cutlass_fp16_conv3d: strides must be positive");
    argument(D >= T && H >= R && W >= S, "cutlass_fp16_conv3d: input smaller than the filter");
    const Wide z = 1 + (D - T) / sd, p = 1 + (H - R) / sh, q = 1 + (W - S) / sw;
    const Wide outputs = N * z * p * q * K;
    const bool full = count(residual) == outputs;
    argument(count(x) == N * D * H * W * C && count(w) == K * T * R * S * C &&
             count(bias) == K && count(out) == outputs && (full || count(residual) == K),
             "cutlass_fp16_conv3d: tensor sizes do not match the given shape");
    return launch_cutlass_fp16_conv3d(ptr(x), ptr(w), ptr(bias), ptr(residual), full, ptr(out), N, D, H, W, C,
        K, T, R, S, z, p, q, sd, sh, sw, config, xs_w, xs_h, xs_d, xs_n, os_w, os_h, os_d, os_n, stream(stream_ptr));
}

void group_norm_silu_pad3d(Array x, Array weight, Array bias, Array out, Array workspace, Array stats, int64_t B,
    int64_t C, int64_t T, int64_t H, int64_t W, int64_t num_groups, float eps, int64_t left, int64_t right,
    int64_t top, int64_t bottom, int64_t front, bool silu, bool zero_pad, int64_t row_stride, int dtype_code,
    uintptr_t stream_ptr) {
    const bool norm = count(weight) != 0, given = count(stats) != 0;
    argument(row_stride >= W * C, "group_norm_silu_pad3d: row stride is shorter than a row");
    argument(!norm || (count(weight) == C && count(bias) == C),
             "group_norm_silu_pad3d: weight and bias must have C elements");
    argument(!given || count(stats) == 2 * B * T * num_groups,
             "group_norm_silu_pad3d: stats must hold B*T*num_groups (mean, rstd) pairs");
    argument(count(x) == B * C * T * H * W &&
             count(out) == B * C * (T + front) * (H + top + bottom) * (W + left + right),
             "group_norm_silu_pad3d: x/out sizes do not match the given shape");
    argument(!norm || given || count(workspace) >= 2 * B * T * (((H * W + 1023) / 1024) * C + num_groups),
             "group_norm_silu_pad3d: workspace too small");
    launch_group_norm_silu_pad3d(ptr(x), norm ? ptr(weight) : nullptr, norm ? ptr(bias) : nullptr,
        ptr(out), nonempty(workspace), nonempty(stats), B, C, T, H, W, num_groups, eps,
        left, right, top, bottom, front, silu, zero_pad, row_stride, dtype_code, stream(stream_ptr));
}

void group_norm_stats3d(Array x, Array workspace, Array stats, int64_t B, int64_t C, int64_t T, int64_t H,
    int64_t W, int64_t num_groups, float eps, int64_t row_stride, int dtype_code, uintptr_t stream_ptr) {
    argument(count(x) == B * C * T * H * W && row_stride >= W * C,
             "group_norm_stats3d: x size or row stride does not match the given shape");
    argument(count(workspace) >= 2 * B * T * ((H * W + 1023) / 1024) * C,
             "group_norm_stats3d: workspace too small");
    argument(count(stats) == 2 * B * T * num_groups,
             "group_norm_stats3d: stats must hold B*T*num_groups (mean, rstd) pairs");
    launch_group_norm_stats3d(ptr(x), ptr(workspace), ptr(stats), B, C, T, H, W,
                             num_groups, eps, row_stride, dtype_code, stream(stream_ptr));
}

struct AttentionShape {
    int b, hq, hk, q, k, d;

    AttentionShape(const Array& query, const Array& key)
        : b(dim(query, 0)), hq(dim(query, 1)), hk(dim(key, 1)), q(dim(query, 2)),
          k(dim(key, 2)), d(dim(query, 3)) {}
};

struct SageMask {
    const void* values = nullptr;
    Wide b = 0, h = 0, q = 0, k = 0;
    int code = -1;
    const float* tile_bias = nullptr;
};

int mask_dtype(const Array& a) {
    return a.dtype().code == uint8_t(nb::dlpack::dtype_code::Bool) ? 3 : dtype(a);
}

void prepared_mask(const Array& a, Wide batch, Wide heads, Wide keys) {
    const Wide width = round_up(((keys + 127) / 128) * 129, 4);
    require(a.ndim() == 3 && (dim(a, 0) == 1 || dim(a, 0) == batch) &&
            (dim(a, 1) == 1 || dim(a, 1) == heads) && dim(a, 2) == width &&
            a.dtype() == nb::dtype<float>() && a.stride(2) == 1 &&
            reinterpret_cast<uintptr_t>(a.data()) % 8 == 0 &&
            (dim(a, 1) <= 1 || a.stride(1) == width) &&
            (dim(a, 0) <= 1 || a.stride(0) == dim(a, 1) * width),
            "sage_sdpa: incompatible prepared key mask");
}

SageMask sage_mask(const Optional& maybe, const AttentionShape& a, int tile, int device) {
    require(tile == 64 || tile == 128, "sage_sdpa: cta_k must be 64 or 128");
    const bool packed = maybe && maybe->ndim() == 3;
    require(tile != 128 || (a.d != 64 && (!maybe || packed)),
            "sage_sdpa: cta_k 128 requires unmasked head_dim 128/256 or a prepared key mask");
    if (!maybe) return {};
    const auto& mask = *maybe;
    require(mask.device_id() == device, "sage_sdpa: attention mask must be on the input device");
    if (packed) {
        require((a.d == 64 || a.d == 128 || a.d == 256) && tile == (a.d == 64 ? 64 : 128),
                "sage_sdpa: incompatible head dimension or tile size for prepared mask");
        prepared_mask(mask, a.b, a.hq, a.k);
        return {ptr(mask), dim(mask, 0) == 1 ? 0 : mask.stride(0), dim(mask, 1) == 1 ? 0 : mask.stride(1),
                0, 1, 0, static_cast<const float*>(mask.data()) + round_up(a.k, 128)};
    }
    require(shape(mask, {a.b, a.hq, a.q, a.k}), "sage_sdpa: attention mask must be expanded to [B,H_q,Lq,Lk]");
    const int code = mask_dtype(mask);
    require(code >= 0 && code <= 3, "sage_sdpa: attention mask must be bool, float16, bfloat16, or float32");
    return {ptr(mask), mask.stride(0), mask.stride(1), mask.stride(2), mask.stride(3), code, nullptr};
}

void sage_pack(const AttentionShape& a, const Array& q, const Array& k, const Array& v,
               const Array& qi, const Array& ki, const Array& vi, const Array& qs,
               const Array& ks, const Array& vs, int tile, int code, uintptr_t anchors, cudaStream_t queue) {
    launch_quant_qk_per_thread_int8(ptr(q), ptr(qi), ptr(qs), ptr(k), ptr(ki), ptr(ks),
        a.b, a.hq, a.q, a.hk, a.k, a.d, 128, a.d == 256 ? 16 : 32, tile, tile,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        code, reinterpret_cast<void*>(anchors), queue);
    launch_quant_v_int8_kernel(ptr(v), ptr(vi), ptr(vs), a.b, a.hk, a.k, a.d, round_up(a.k, tile),
                               v.stride(0), v.stride(1), v.stride(2), code, queue);
}

bool packed_head(const Array& a, Wide length, Wide width) {
    return a.stride(3) == 1 && a.stride(2) == width && a.stride(1) == length * width;
}

void sage_packed_attention(const AttentionShape& a, const SageMask& mask,
                           const Array& q, const Array& k, const Array& v, const Array& out,
                           const Array& qs, const Array& ks, const Array& vs,
                           int tile, float scale, int code, cudaStream_t queue) {
    const Wide padded = round_up(a.k, tile);
    const Wide q_head = Wide(a.q) * a.d, k_head = Wide(a.k) * a.d, v_head = padded * a.d;
    launch_sage_attn_kernel(ptr(q), ptr(k), ptr(v), ptr(out), ptr(qs), ptr(ks), ptr(vs),
        mask.values, mask.b, mask.h, mask.q, mask.k, mask.code, tile, a.b, a.q, a.k, a.hq, a.hk, a.d,
        a.hq * q_head, a.d, q_head, a.hk * k_head, a.d, k_head, a.hk * v_head, v_head, padded,
        a.hq * q_head, a.d, q_head, scale, code, queue, mask.tile_bias);
}

void quant_v_int8(Array v, Array out, Array scale, int padded_n, int input_dtype_code, uintptr_t stream_ptr) {
    require(v.ndim() == 4, "quant_v_int8: v must be 4D [B,H,N,D]");
    launch_quant_v_int8_kernel(ptr(v), ptr(out), ptr(scale), dim(v, 0), dim(v, 1), dim(v, 2),
        dim(v, 3), padded_n, v.stride(0), v.stride(1), v.stride(2), input_dtype_code, stream(stream_ptr));
}

void quant_qk_per_thread_int8(Array q, Array q_int8, Array q_scale, Array k, Array k_int8, Array k_scale,
    int BLKQ, int WARPQ, int BLKK, int WARPK, int input_dtype_code, uintptr_t stream_ptr,
    uintptr_t anchor_indices_ptr) {
    require(q.ndim() == 4 && k.ndim() == 4, "quant_qk_per_thread_int8: q and k must be 4D [B,H,L,D]");
    const AttentionShape a(q, k);
    launch_quant_qk_per_thread_int8(ptr(q), ptr(q_int8), ptr(q_scale), ptr(k), ptr(k_int8), ptr(k_scale),
        a.b, a.hq, a.q, a.hk, a.k, a.d, BLKQ, WARPQ, BLKK, WARPK,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), input_dtype_code,
        reinterpret_cast<void*>(anchor_indices_ptr), stream(stream_ptr));
}

void sage_prepare_key_mask(Array mask, Array packed, uintptr_t stream_ptr) {
    require(mask.ndim() == 4 && dim(mask, 2) == 1 && dim(mask, 3) > 0 && mask.device_id() == packed.device_id(),
            "sage_prepare_key_mask: expected [B,H,1,K] on the output device");
    const Wide b = dim(mask, 0), h = dim(mask, 1), k = dim(mask, 3);
    prepared_mask(packed, b, h, k);
    require(dim(packed, 0) == b && dim(packed, 1) == h,
            "sage_prepare_key_mask: output batch/head dimensions must match");
    launch_sage_prepare_key_mask(ptr(mask), static_cast<float*>(packed.data()), b, h, k,
        mask.stride(0), mask.stride(1), mask.stride(3), mask_dtype(mask), stream(stream_ptr));
}

void sage_sdpa_quantize(Array q, Array k, Array v, Array q_int8, Array q_scale, Array k_int8, Array k_scale,
    Array v_int8, Array v_scale, int cta_k, int input_dtype_code, uintptr_t stream_ptr,
    uintptr_t anchor_indices_ptr) {
    require(q.ndim() == 4 && k.ndim() == 4 && v.ndim() == 4, "sage_sdpa_quantize: q, k, and v must be 4D [B,H,L,D]");
    require(cta_k == 64 || cta_k == 128, "sage_sdpa_quantize: cta_k must be 64 or 128");
    require(real_type(input_dtype_code), "sage_sdpa_quantize: input_dtype_code must be 0 (fp32), 1 (fp16), or 2 (bf16)");
    require(anchor_indices_ptr != 0, "sage_sdpa_quantize: anchor_indices scratch is required");
    const AttentionShape a(q, k);
    require(cta_k != 128 || a.d != 64, "sage_sdpa_quantize: cta_k 128 is unsupported for head_dim 64");
    require(shape(k, {a.b, a.hk, a.k, a.d}) && same_shape(k, v),
            "sage_sdpa_quantize: incompatible q, k, and v shapes");
    require(same_shape(q, q_int8) && same_shape(k, k_int8) &&
            shape(v_int8, {Wide(a.b) * a.hk * a.d, round_up(a.k, cta_k)}),
            "sage_sdpa_quantize: incompatible INT8 output shapes");
    sage_pack(a, q, k, v, q_int8, k_int8, v_int8, q_scale, k_scale, v_scale,
              cta_k, input_dtype_code, anchor_indices_ptr, stream(stream_ptr));
    launch_status("sage_sdpa_quantize");
}

void sage_sdpa_prequantized(Array q_int8, Array k_int8, Array v_int8, Array o, Array q_scale, Array k_scale,
    Array v_scale, int cta_k, float sm_scale, int output_dtype_code, uintptr_t stream_ptr, Optional attn_mask) {
    require(q_int8.ndim() == 4 && k_int8.ndim() == 4 && v_int8.ndim() == 2 && o.ndim() == 4,
            "sage_sdpa_prequantized: q/k/o must be 4D and packed v must be 2D");
    require(half_type(output_dtype_code), "sage_sdpa_prequantized: output_dtype_code must be 1 (fp16) or 2 (bf16)");
    const AttentionShape a(q_int8, k_int8);
    const auto mask = sage_mask(attn_mask, a, cta_k, q_int8.device_id());
    const Wide padded = round_up(a.k, cta_k);
    require(shape(k_int8, {a.b, a.hk, a.k, a.d}) && same_shape(o, q_int8) &&
            shape(v_int8, {Wide(a.b) * a.hk * a.d, padded}),
            "sage_sdpa_prequantized: incompatible quantized tensor shapes");
    require(packed_head(q_int8, a.q, a.d) && packed_head(k_int8, a.k, a.d) &&
            packed_head(o, a.q, a.d) && packed_matrix(v_int8),
            "sage_sdpa_prequantized: quantized tensors and output must be contiguous");
    sage_packed_attention(a, mask, q_int8, k_int8, v_int8, o, q_scale, k_scale, v_scale,
                          cta_k, sm_scale, output_dtype_code, stream(stream_ptr));
    launch_status("sage_sdpa_prequantized");
}

void sage_attn(Array q, Array k, Array v, Array o, Array q_scale, Array k_scale, Array v_scale, float sm_scale,
    int output_dtype_code, uintptr_t stream_ptr) {
    require(q.ndim() == 4 && k.ndim() == 4 && v.ndim() == 4 && o.ndim() == 4, "sage_attn: q, k, v, o must be 4D");
    require(half_type(output_dtype_code), "sage_attn: output_dtype_code must be 1 (fp16) or 2 (bf16)");
    const AttentionShape a(q, k);
    const Wide padded = dim(v, 3);
    require(padded >= round_up(a.k, 64) && padded % 64 == 0,
            "sage_attn: packed V sequence extent must cover K and be a multiple of 64");
    for (const Array* tensor : {&q, &k, &v, &o}) {
        if (tensor->stride(2) > INT_MAX)
            throw std::overflow_error("sage_attn: within-head strides exceed int32 range");
    }
    launch_sage_attn_kernel(ptr(q), ptr(k), ptr(v), ptr(o), ptr(q_scale), ptr(k_scale), ptr(v_scale),
        nullptr, 0, 0, 0, 0, -1, 64, a.b, a.q, a.k, a.hq, a.hk, a.d,
        q.stride(0), q.stride(2), q.stride(1), k.stride(0), k.stride(2), k.stride(1),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(2), o.stride(1),
        sm_scale, output_dtype_code, stream(stream_ptr));
}

void sage_sdpa(Array q, Array k, Array v, Array o, Array q_int8, Array q_scale, Array k_int8, Array k_scale,
    Array v_int8, Array v_scale, float sm_scale, int input_dtype_code, int output_dtype_code,
    uintptr_t stream_ptr, uintptr_t anchor_indices_ptr, Optional attn_mask, int cta_k) {
    require(q.ndim() == 4 && k.ndim() == 4 && v.ndim() == 4 && o.ndim() == 4,
            "sage_sdpa: q, k, v, o must be 4D [B,H,L,D]");
    const AttentionShape a(q, k);
    const auto mask = sage_mask(attn_mask, a, cta_k, q.device_id());
    require(real_type(input_dtype_code), "sage_sdpa: input_dtype_code must be 0 (fp32), 1 (fp16), or 2 (bf16)");
    require(half_type(output_dtype_code), "sage_sdpa: output_dtype_code must be 1 (fp16) or 2 (bf16)");
    require(anchor_indices_ptr != 0, "sage_sdpa: anchor_indices scratch is required");
    const auto queue = stream(stream_ptr);
    sage_pack(a, q, k, v, q_int8, k_int8, v_int8, q_scale, k_scale, v_scale,
              cta_k, input_dtype_code, anchor_indices_ptr, queue);
    sage_packed_attention(a, mask, q_int8, k_int8, v_int8, o, q_scale, k_scale, v_scale,
                          cta_k, sm_scale, output_dtype_code, queue);
    launch_status("sage_sdpa");
}

template<class A>
void contiguous(const A& a, const char* operation, const char* name) {
    Wide step = 1;
    for (size_t i = a.ndim(); i > 0;) {
        --i;
        const Wide extent = dim(a, i);
        if (extent > 1 && a.stride(i) != step)
            throw std::runtime_error(std::string(operation) + ": " + name + " must be contiguous");
        step *= extent;
    }
}

using SolPlan = std::array<Wide, 48>;

int make_sol_plan(SolPlan& plan, Wide b, Wide t, Wide h, Wide aug) {
    return sol_attn_plan(b, t, h, aug, plan.data(), plan.size());
}

void sol_workspace(const Array& ws, Wide b, Wide t, Wide h, Wide aug, const char* operation) {
    SolPlan plan;
    const auto n = make_sol_plan(plan, b, t, h, aug);
    if (n <= 0 || n > int(plan.size()) || count(ws) < plan[n - 1])
        throw std::runtime_error(std::string(operation) + ": workspace too small for this shape");
}

void sol_elements(const Array& a, Wide size, const char* operation, const char* name) {
    if (count(a) != size)
        throw std::runtime_error(std::string(operation) + ": " + name + " must have " + std::to_string(size)
                                 + " elements, got " + std::to_string(count(a)));
}

void sol_block_layout(const Optional& lengths, Wide t, const char* operation) {
    if (lengths && (!shape(*lengths, {(t + 63) / 64}) || lengths->stride(0) != 1 ||
                    lengths->dtype() != nb::dtype<int32_t>()))
        throw std::runtime_error(std::string(operation)
            + ": block_len must be a contiguous 1-D int32 array of ceil(T/64) elements");
}

void sol_staging(const Array& a, const char* name) {
    // CUDA stages each row in 16-byte vectors of eight elements.
    bool aligned = a.stride(3) == 1 && reinterpret_cast<uintptr_t>(a.data()) % 16 == 0;
    for (size_t axis = 0; axis < 3; ++axis)
        aligned = aligned && (dim(a, axis) <= 1 || a.stride(axis) % 8 == 0);
    if (!aligned)
        throw std::runtime_error(std::string("sol_attn: ") + name
            + " must have a contiguous last dim, a 16-byte aligned base and leading strides that are multiples of 8");
}

nb::dict sol_attn_plan_py(int64_t batch, int64_t seq_len, int64_t num_heads, int64_t token_aug) {
    SolPlan plan;
    const int n = make_sol_plan(plan, batch, seq_len, num_heads, token_aug);
    require(n <= int(plan.size()), "sol_attn_plan: Plan grew past the binding's buffer");
    nb::dict offsets;
    for (int i = 0; i < n && sol_attn_plan_names[i]; ++i)
        offsets[sol_attn_plan_names[i]] = plan[i];
    return offsets;
}

void sol_attn(Array q, Array k, Array v, Array out, Array workspace, int64_t batch, int64_t seq_len,
    int64_t num_heads, int64_t head_dim, float tau, float scale, int64_t sink_start, int64_t sink_end,
    int64_t sink_q_start, int64_t sink_q_end, uintptr_t stream_ptr, Optional key_bias, Optional threshold,
    Optional block_len, bool tail, int64_t token_aug) {
    require(!threshold || count(*threshold) == batch * num_heads * ((seq_len + 63) / 64),
            "sol_attn: threshold must have B*H*ceil(T/64) elements");
    sol_block_layout(block_len, seq_len, "sol_attn");
    const int code = dtype(q);
    require(half_type(code), "sol_attn: q must be bfloat16 or float16");
    for (const auto& [a, name] : std::initializer_list<std::pair<Array*, const char*>>{
             {&q, "q"}, {&k, "k"}, {&v, "v"}, {&out, "out"}}) {
        if (!shape(*a, {batch, seq_len, num_heads, head_dim}) || dtype(*a) != code)
            throw std::runtime_error(std::string("sol_attn: ") + name
                + " must be a (B, T, H, D) array of q's dtype (bfloat16 or float16)");
    }
    sol_staging(q, "q");
    sol_staging(k, "k");
    sol_staging(v, "v");
    contiguous(out, "sol_attn", "out");
    sol_workspace(workspace, batch, seq_len, num_heads, token_aug, "sol_attn");
    if (key_bias) sol_elements(*key_bias, batch * seq_len, "sol_attn", "key_bias");
    std::apply(launch_sol_attn, std::tuple_cat(
        std::make_tuple(ptr(q), ptr(k), ptr(v), ptr(out), ptr(workspace), batch, seq_len, num_heads, head_dim,
                        code == 1 ? 1 : 0, tau, scale, ptr(key_bias), ptr(threshold), ptr(block_len), int(tail),
                        sink_start, sink_end, sink_q_start, sink_q_end),
        strides<3>(q), strides<3>(k), strides<3>(v), std::make_tuple(token_aug, stream(stream_ptr))));
}

void sol_producer_begin_py(Array workspace, int64_t batch, int64_t seq_len, int64_t num_heads,
    uintptr_t stream_ptr, int64_t token_aug) {
    sol_producer_begin(ptr(workspace), batch, seq_len, num_heads, token_aug, stream(stream_ptr));
}

void sol_producer_chunk_py(Array workspace, Array qkv, Array fab, Array qw, Array kw, Array kmean, Array vscale,
    float rope_eps, int64_t rot_dim, int64_t t0, int64_t m, int64_t batch, int64_t seq_len, int64_t num_heads,
    uintptr_t stream_ptr, Optional block_len, int64_t token_aug) {
    require(batch == 1, "sol_producer_chunk: the producer path is B=1 only");
    require(rot_dim > 0 && rot_dim <= 128 && rot_dim % 8 == 0,
            "sol_producer_chunk: rot_dim must be a multiple of 8 in (0, 128]");
    require(t0 >= 0 && m >= 0 && t0 + m <= seq_len && (!m || t0 % 64 == 0),
            "sol_producer_chunk: chunk [t0, t0 + m) must lie in [0, seq_len] with a 64-aligned start");
    constexpr auto label = "sol_producer_chunk";
    sol_block_layout(block_len, seq_len, label);
    sol_workspace(workspace, batch, seq_len, num_heads, token_aug, label);
    sol_elements(qkv, m * 3 * num_heads * 128, label, "qkv");
    sol_elements(fab, seq_len * rot_dim * 2, label, "fab");
    sol_elements(qw, 128, label, "qw");
    sol_elements(kw, 128, label, "kw");
    sol_elements(kmean, batch * num_heads * 128, label, "kmean");
    sol_elements(vscale, batch * num_heads * 128, label, "vscale");
    sol_producer_chunk(ptr(workspace), ptr(qkv), ptr(fab), ptr(qw), ptr(kw), ptr(kmean), ptr(vscale),
        ptr(block_len), rope_eps, rot_dim, t0, m, batch, seq_len, num_heads, token_aug, stream(stream_ptr));
}

void sol_attn_core_py(Array workspace, Array out, Array vscale, Array kmean_next, Array vamax_out, int64_t batch,
    int64_t seq_len, int64_t num_heads, float tau, float scale, int64_t sink_start, int64_t sink_end,
    int64_t sink_q_start, int64_t sink_q_end, uintptr_t stream_ptr, Optional threshold, Optional block_len,
    bool tail, int64_t token_aug) {
    const Wide stats = batch * num_heads * 128;
    require(count(vscale) == stats && count(kmean_next) == stats && count(vamax_out) == stats,
            "sol_attn_core: vscale/kmean_next/vamax_out must have B*H*128 elements");
    require(!threshold || count(*threshold) == batch * num_heads * ((seq_len + 63) / 64),
            "sol_attn_core: threshold must have B*H*ceil(T/64) elements");
    constexpr auto label = "sol_attn_core";
    sol_block_layout(block_len, seq_len, label);
    sol_workspace(workspace, batch, seq_len, num_heads, token_aug, label);
    sol_elements(out, batch * seq_len * num_heads * 128, label, "out");
    launch_sol_attn_core(ptr(workspace), ptr(out), ptr(vscale), ptr(kmean_next), ptr(vamax_out),
        ptr(block_len), tail, batch, seq_len, num_heads, tau, scale, ptr(threshold),
        sink_start, sink_end, sink_q_start, sink_q_end, token_aug, stream(stream_ptr));
}

template<class... A> bool same_dtype(int code, const A&... tensors) {
    return ((dtype(tensors) == code) && ...);
}

template<class K, class V>
bool matching_kv(const K& k, const V& v) {
    return k.stride(3) == 1 && v.stride(3) == 1 &&
           k.stride(0) == v.stride(0) && k.stride(1) == v.stride(1) && k.stride(2) == v.stride(2);
}

void flash_scratch(Wide rows, Wide d, int splits, const Gpu<float>& lse, const Gpu<float>& part_lse,
                   const Gpu<float>& part_out) {
    require(count(lse) == rows && splits >= 1 && splits <= 32 &&
            (splits == 1 || (count(part_lse) == rows * splits && count(part_out) == rows * d * splits)),
            "Invalid Flash Attention split workspace");
}

void flash_attention_decode(Ranked<3> q, Ranked<4> k, Ranked<4> v, Ranked<1, int32_t> kv_lengths,
    Ranked<3> output, Gpu<float> softmax_lse, Gpu<float> softmax_lse_accum, Gpu<float> output_accum,
    int num_splits, uintptr_t stream_ptr) {
    const Wide b = dim(k, 0), cap = dim(k, 1), h = dim(k, 2), d = dim(q, 2);
    const Wide rows = b > 0 ? dim(q, 0) / b : 0;
    require(b > 0 && cap > 0 && h > 0 && rows > 0 && dim(q, 0) == b * rows &&
            dim(q, 1) == h && (d == 64 || d == 128 || d == 256), "Invalid Flash Attention decode dimensions");
    require(dim(k, 3) == d && shape(v, {b, cap, h, d}), "Flash Attention k/v shape mismatch");
    require(same_shape(output, q) && count(kv_lengths) == b, "Flash Attention output or length shape mismatch");
    require(same_dtype(2, q, k, v, output), "Flash Attention tensors must have bfloat16 dtype");
    flash_scratch(b * h * rows, d, num_splits, softmax_lse, softmax_lse_accum, output_accum);
    require(matching_kv(k, v) && q.stride(2) == 1 && output.stride(2) == 1,
            "Unsupported Flash Attention tensor strides");
    launch_flash_decode(ptr(q), ptr(k), ptr(v), kv_lengths.data(), ptr(output), softmax_lse.data(),
        num_splits > 1 ? softmax_lse_accum.data() : nullptr, num_splits > 1 ? output_accum.data() : nullptr,
        b, rows, h, d, cap, num_splits, rows * q.stride(0), q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2), stream(stream_ptr));
}

void flash_attention_decode_gqa(Ranked<4> q, Ranked<4> k, Ranked<4> v, Ranked<1, int32_t> kv_lengths,
    Ranked<3> output, Gpu<float> softmax_lse, Gpu<float> softmax_lse_accum, Gpu<float> output_accum,
    int num_splits, bool causal, uintptr_t stream_ptr) {
    constexpr Wide d = 256;
    const Wide b = dim(q, 0), h = dim(q, 1), rows = dim(q, 2), hk = dim(k, 1), cap = dim(k, 2);
    require(b > 0 && h > 0 && rows > 0 && rows <= 64 && hk > 0 && h % hk == 0 && cap > 0 && dim(q, 3) == d,
            "Invalid Flash Attention GQA decode dimensions");
    require(shape(k, {b, hk, cap, d}) && same_shape(k, v), "Flash Attention GQA k/v shape mismatch");
    require(shape(output, {b, rows, h * d}) && count(kv_lengths) == b,
            "Flash Attention GQA output or length shape mismatch");
    require(same_dtype(2, q, k, v, output), "Flash Attention tensors must have bfloat16 dtype");
    flash_scratch(b * h * rows, d, num_splits, softmax_lse, softmax_lse_accum, output_accum);
    require(matching_kv(k, v) && q.stride(3) == 1 && output.stride(2) == 1 &&
            output.stride(1) == h * d && output.stride(0) == rows * h * d,
            "Unsupported Flash Attention tensor strides");

    // A single query token can put its GQA groups on the row axis to reuse each K/V load.
    const bool fold_groups = rows == 1;
    const Wide groups = h / hk;
    launch_flash_decode_gqa(ptr(q), ptr(k), ptr(v), kv_lengths.data(), ptr(output), softmax_lse.data(),
        num_splits > 1 ? softmax_lse_accum.data() : nullptr, num_splits > 1 ? output_accum.data() : nullptr,
        b, fold_groups ? groups : rows, fold_groups ? hk : h, hk, cap, num_splits, causal && !fold_groups,
        q.stride(0), q.stride(fold_groups ? 1 : 2), q.stride(1) * (fold_groups ? groups : 1),
        k.stride(0), k.stride(2), k.stride(1), output.stride(0), fold_groups ? d : output.stride(1),
        fold_groups ? groups * d : d, stream(stream_ptr));
}

void flash_attention_decode_tree_merge(Ranked<3> out, Ranked<3, float> lse, Ranked<4> q, Ranked<4> k,
    Ranked<4> v, Ranked<1, int32_t> mask, Ranked<3> merged, uintptr_t stream_ptr) {
    constexpr Wide d = 256;
    const Wide b = dim(q, 0), h = dim(q, 1), rows = dim(q, 2), hk = dim(k, 1);
    require(b > 0 && h > 0 && rows > 0 && rows <= 8 && hk > 0 && h % hk == 0 && dim(q, 3) == d &&
            shape(k, {b, hk, rows, d}) && same_shape(k, v) && count(mask) == rows, "Tree merge shape mismatch");
    require(shape(out, {b, rows, h * d}) && same_shape(out, merged) && shape(lse, {b, h, rows}),
            "Tree merge output or lse shape mismatch");
    require(same_dtype(2, q, k, v, out, merged), "Tree merge tensors must have bfloat16 dtype");
    require(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 && out.stride(2) == 1 &&
            merged.stride(2) == 1 && out.stride(1) == h * d && merged.stride(1) == h * d,
            "Unsupported tree merge strides");
    contiguous(mask, "flash_attention_decode_tree_merge", "mask");
    launch_flash_decode_tree_merge(ptr(out), lse.data(), ptr(q), ptr(k), ptr(v), mask.data(), ptr(merged),
        b, rows, h, hk, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(1),
        merged.stride(0), merged.stride(1), stream(stream_ptr));
}

template<class A>
Wide row_pitch(const A& a, const char* op, const char* name) {
    const Wide rows = dim(a, 1), cols = dim(a, 2);
    const Wide pitch = rows > 1 ? a.stride(1) : cols;
    if ((cols > 1 && a.stride(2) != 1) || pitch < cols || (dim(a, 0) > 1 && a.stride(0) != pitch * rows))
        throw std::runtime_error(std::string(op) + ": " + name + " rows must be contiguous with a uniform row stride");
    return pitch;
}

struct DeltaShape {
    Wide b, s, h, dk, dv, hidden, mixed;
};

bool delta_operands(const DeltaShape& a, const Ranked<3>& x, const Matrix<>& wa, const Matrix<>& wb,
                    const Ranked<1, float>& dt, const Ranked<1, float>& decay, const Ranked<4, float>& state,
                    const Ranked<4>& out, const Ranked<3>& z, const Ranked<1>& norm, Wide heads, Wide key_dim) {
    return shape(x, {a.b, a.s, a.hidden}) && shape(wa, {a.h, a.hidden}) && same_shape(wa, wb) &&
           shape(dt, {a.h}) && shape(decay, {a.h}) && dim(state, 0) == a.b &&
           shape(out, {a.b, a.s, a.h, a.dv}) && shape(z, {a.b, a.s, a.h * a.dv}) && shape(norm, {a.dv}) &&
           heads > 0 && a.h % heads == 0 && key_dim == heads * a.dk && a.mixed >= 2 * key_dim + a.h * a.dv;
}

bool gated_delta_decode_fused(Ranked<3> mixed_qkv, Ranked<3> x, Matrix<> w_a, Matrix<> w_b, Ranked<1, float> dt_bias, Ranked<1, float> g_decay, Ranked<4, float> state, Ranked<4> out, std::optional<Ranked<5, float>> snapshots,
    Ranked<3> z, Ranked<1> norm_w, double eps, int64_t key_dim, int64_t num_key_heads, double scale,
    uintptr_t stream_ptr) {
    constexpr auto label = "gated_delta_decode_fused";
    const DeltaShape a{dim(mixed_qkv, 0), dim(mixed_qkv, 2), dim(state, 1), dim(state, 2),
                       dim(state, 3), dim(x, 2), dim(mixed_qkv, 1)};
    const int code = dtype(mixed_qkv);
    require(real_type(code) && same_dtype(code, x, w_a, w_b, out, z, norm_w),
            "gated_delta_decode_fused: mixed_qkv, x, w_a, w_b, z, norm_w and out must share a fp32/fp16/bf16 dtype");
    require(delta_operands(a, x, w_a, w_b, dt_bias, g_decay, state, out, z, norm_w, num_key_heads, key_dim),
            "gated_delta_decode_fused: shape mismatch");
    contiguous(mixed_qkv, label, "mixed_qkv");
    contiguous(x, label, "x");
    contiguous(w_a, label, "w_a");
    contiguous(w_b, label, "w_b");
    contiguous(dt_bias, label, "dt_bias");
    contiguous(g_decay, label, "g_decay");
    contiguous(state, label, "state");
    contiguous(out, label, "out");
    contiguous(z, label, "z");
    contiguous(norm_w, label, "norm_w");
    void* snapshot_ptr = nullptr;
    if (snapshots && a.s > 1) {
        const Wide saved = dim(*snapshots, 0);
        require(saved >= a.s - 1 && shape(*snapshots, {saved, a.b, a.h, a.dk, a.dv}),
                "gated_delta_decode_fused: snapshot shape mismatch");
        contiguous(*snapshots, label, "snapshots");
        snapshot_ptr = ptr(snapshots);
    }
    return launch_gated_delta_decode_fused(ptr(mixed_qkv), ptr(x), ptr(w_a), ptr(w_b), dt_bias.data(),
        g_decay.data(), state.data(), ptr(out), snapshot_ptr, ptr(z), ptr(norm_w), eps, a.b, a.h,
        num_key_heads, a.s, a.dk, a.dv, a.mixed, a.hidden, key_dim, scale, code, stream(stream_ptr));
}

bool deltanet_conv_step(Ranked<3> proj, Ranked<3> conv_state, Matrix<> conv_w, std::optional<Ranked<1>> conv_b, Ranked<3> conv_out, std::optional<Ranked<4>> conv_snaps,
    uintptr_t stream_ptr) {
    constexpr auto label = "deltanet_conv_step";
    const Wide b = dim(proj, 0), s = dim(proj, 1), c = dim(proj, 2), ks = dim(conv_w, 1);
    const int code = dtype(proj);
    require(real_type(code) && same_dtype(code, conv_state, conv_w, conv_out) && (!conv_b || dtype(*conv_b) == code),
            "deltanet_conv_step: all tensors must share a fp32/fp16/bf16 dtype");
    require(shape(conv_state, {b, c, ks - 1}) && dim(conv_w, 0) == c && shape(conv_out, {b, c, s}) &&
            (!conv_b || count(*conv_b) == c), "deltanet_conv_step: shape mismatch");
    contiguous(proj, label, "proj");
    contiguous(conv_state, label, "conv_state");
    contiguous(conv_w, label, "conv_w");
    contiguous(conv_out, label, "conv_out");
    if (conv_b) contiguous(*conv_b, label, "conv_b");
    void* snapshot_ptr = nullptr;
    if (conv_snaps && s > 1) {
        const Wide saved = dim(*conv_snaps, 0);
        require(saved >= s - 1 && shape(*conv_snaps, {saved, b, c, ks - 1}) && dtype(*conv_snaps) == code,
                "deltanet_conv_step: snapshots must be [>=S-1, B, C, KS-1] in the activation dtype");
        contiguous(*conv_snaps, label, "conv_snaps");
        snapshot_ptr = ptr(conv_snaps);
    }
    return launch_deltanet_conv_step(ptr(proj), ptr(conv_state), ptr(conv_w), ptr(conv_b), ptr(conv_out),
                                    snapshot_ptr, b, c, s, ks, code, stream(stream_ptr));
}

bool gated_delta_decode_deferred(Ranked<3> x, Matrix<> w_a, Matrix<> w_b, Ranked<1, float> dt_bias,
    Ranked<1, float> g_decay, Ranked<4> qkv_buf, Ranked<5, float> gates_buf, Ranked<5, float> sumsq_buf,
    Ranked<1, int32_t> ctl, Ranked<4, float> state, Ranked<4> out, Ranked<3> z, Ranked<1> norm_w, double eps,
    int64_t key_dim, int64_t num_key_heads, double scale, uintptr_t stream_ptr) {
    constexpr auto label = "gated_delta_decode_deferred";
    const DeltaShape a{dim(x, 0), dim(x, 1), dim(state, 1), dim(state, 2), dim(state, 3), dim(x, 2), dim(qkv_buf, 2)};
    const int code = dtype(x);
    require(real_type(code) && same_dtype(code, qkv_buf, w_a, w_b, out, z, norm_w),
            "gated_delta_decode_deferred: x, w_a, w_b, qkv_buf, z, norm_w and out must share a fp32/fp16/bf16 dtype");
    require(delta_operands(a, x, w_a, w_b, dt_bias, g_decay, state, out, z, norm_w, num_key_heads, key_dim) &&
            shape(qkv_buf, {2, a.b, a.mixed, 8}) && shape(gates_buf, {2, a.b, 8, a.h, 2}) &&
            shape(sumsq_buf, {2, a.b, 8, num_key_heads, 2}) && count(ctl) == 26,
            "gated_delta_decode_deferred: shape mismatch");
    contiguous(x, label, "x");
    contiguous(w_a, label, "w_a");
    contiguous(w_b, label, "w_b");
    contiguous(dt_bias, label, "dt_bias");
    contiguous(g_decay, label, "g_decay");
    contiguous(qkv_buf, label, "qkv_buf");
    contiguous(gates_buf, label, "gates_buf");
    contiguous(sumsq_buf, label, "sumsq_buf");
    contiguous(ctl, label, "ctl");
    contiguous(state, label, "state");
    contiguous(out, label, "out");
    const Wide pitch = row_pitch(z, label, "z");
    contiguous(norm_w, label, "norm_w");
    return launch_gated_delta_decode_deferred(ptr(x), ptr(w_a), ptr(w_b), dt_bias.data(), g_decay.data(),
        ptr(qkv_buf), gates_buf.data(), sumsq_buf.data(), ctl.data(), state.data(), ptr(out), ptr(z), ptr(norm_w),
        eps, a.b, a.h, num_key_heads, a.s, a.dk, a.dv, a.mixed, a.hidden, key_dim, scale, pitch, code, stream(stream_ptr));
}

bool deltanet_conv_deferred(Ranked<3> proj, Ranked<4> proj_buf, Ranked<3> conv_state, Matrix<> conv_w, std::optional<Ranked<1>> conv_b,
    Ranked<4> qkv_buf, Ranked<1, int32_t> ctl, uintptr_t stream_ptr) {
    constexpr auto label = "deltanet_conv_deferred";
    const Wide b = dim(proj, 0), s = dim(proj, 1), c = dim(proj, 2), ks = dim(conv_w, 1);
    const int code = dtype(proj);
    require(real_type(code) && same_dtype(code, conv_state, conv_w, qkv_buf, proj_buf) &&
            (!conv_b || dtype(*conv_b) == code),
            "deltanet_conv_deferred: all tensors must share a fp32/fp16/bf16 dtype");
    require(shape(conv_state, {b, c, ks - 1}) && dim(conv_w, 0) == c && shape(proj_buf, {2, b, 8, c}) &&
            shape(qkv_buf, {2, b, c, 8}) && count(ctl) == 26 && (!conv_b || count(*conv_b) == c),
            "deltanet_conv_deferred: shape mismatch");
    const Wide pitch = row_pitch(proj, label, "proj");
    contiguous(proj_buf, label, "proj_buf");
    contiguous(conv_state, label, "conv_state");
    contiguous(conv_w, label, "conv_w");
    contiguous(qkv_buf, label, "qkv_buf");
    contiguous(ctl, label, "ctl");
    if (conv_b) contiguous(*conv_b, label, "conv_b");
    return launch_deltanet_conv_deferred(ptr(proj), ptr(proj_buf), ptr(conv_state), ptr(conv_w),
        ptr(conv_b), ptr(qkv_buf), ctl.data(), b, c, s, ks, pitch, code, stream(stream_ptr));
}
}

void register_int8_decode(nb::module_&);

NB_MODULE(_C, m) {
    using nb::arg;
    register_int8_decode(m);
    m.def("quantize_per_tensor_fp8", &quantize_per_tensor_fp8, arg("input"), arg("scale"), arg("output"),
        arg("input_dtype_code"), arg("output_dtype_code"), arg("numel"), arg("stream_ptr"));
    m.def("dequantize_per_tensor_fp8", &dequantize_per_tensor_fp8, arg("input"), arg("scale"), arg("output"),
        arg("input_dtype_code"), arg("output_dtype_code"), arg("numel"), arg("stream_ptr"));
    m.def("stochastic_round_fp8", &stochastic_round_fp8, arg("rng_and_output"), arg("input"),
        arg("output_dtype_code"), arg("numel"), arg("stream_ptr"));
    m.def("cublas_gemm_blockwise_fp4", &cublas_gemm_blockwise_fp4, arg("b"), arg("block_scale_b"), arg("a"),
        arg("block_scale_a"), arg("out"), arg("out_dtype_code"), arg("bias"), arg("workspace"),
        arg("accumulate"), arg("alpha"), arg("stream_ptr"));
    m.def("cublas_gemm_int8", &cublas_gemm_int8, arg("a"), arg("b"), arg("c"), arg("workspace"),
        arg("stream_ptr"));
    m.def("quantize_int8_rowwise", &quantize_int8_rowwise, arg("input"), arg("output"), arg("scales"),
        arg("stochastic"), arg("seed"), arg("stream_ptr"));
    m.def("quantize_int4_rowwise", &quantize_int4_rowwise, arg("input"), arg("output"), arg("scales"),
        arg("stochastic"), arg("seed"), arg("stream_ptr"));
    m.def("quantize_int4_rowwise_convrot64", &quantize_int4_rowwise_convrot64, arg("input"), arg("output"),
        arg("scales"), arg("group_size"), arg("stochastic"), arg("seed"), arg("stream_ptr"));
    m.def("quantize_int4_rowwise_convrot64_to_int8", &quantize_int4_rowwise_convrot64_to_int8, arg("input"),
        arg("output"), arg("scales"), arg("group_size"), arg("stochastic"), arg("seed"), arg("stream_ptr"));
    m.def("dequantize_int4_convrot64", &dequantize_int4_convrot64, arg("input"), arg("scales"), arg("output"),
        arg("group_size"), arg("stream_ptr"));
    m.def("int4_linear", &int4_linear, arg("act"), arg("weight"), arg("x_scales"), arg("weight_scales"),
        arg("bias"), arg("output"), arg("output_dtype_code"), arg("stream_ptr"));
    m.def("unpack_int4_to_int8", &unpack_int4_to_int8, arg("input"), arg("output"), arg("stream_ptr"));
    m.def("int4_weight_int8_act_gemv_dequant", &int4_weight_int8_act_gemv_dequant, arg("input"), arg("weight"),
        arg("x_scales"), arg("weight_scales"), arg("bias"), arg("output"), arg("output_dtype_code"),
        arg("stream_ptr"));
    m.def("int4_weight_int8_act_gemm_dequant_chunked", &int4_weight_int8_act_gemm_dequant_chunked, arg("input"),
        arg("weight"), arg("x_scales"), arg("weight_scales"), arg("bias"), arg("output"),
        arg("weight_workspace"), arg("acc_workspace"), arg("cublas_workspace"), arg("chunk_cols"),
        arg("allow_sm80_cutlass"), arg("output_dtype_code"), arg("stream_ptr"));
    m.def("cutlass_int8_dequant", &cutlass_int8_dequant, arg("a"), arg("b"), arg("xs"), arg("ws"), arg("bias"),
        arg("d"), arg("out_dtype_code"), arg("stream_ptr"));
    m.def("cutlass_fp16_linear", &cutlass_fp16_linear, arg("a"), arg("b"), arg("bias"), arg("d"),
        arg("stream_ptr"));
    m.def("cutlass_fp16_linear_residual", &cutlass_fp16_linear_residual, arg("a"), arg("b"), arg("bias"),
        arg("rscale"), arg("resid"), arg("d"), arg("stream_ptr"));
    m.def("cutlass_int8_dequant_residual", &cutlass_int8_dequant_residual, arg("a"), arg("b"), arg("xs"),
        arg("ws"), arg("bias"), arg("rscale"), arg("resid"), arg("d"), arg("out_dtype_code"),
        arg("stream_ptr"));
    m.def("cutlass_int8_selected_config", &cutlass_int8_selected_config, arg("m"), arg("n"), arg("k"));
    m.def("cutlass_int8_dequant_config", &cutlass_int8_dequant_config, arg("a"), arg("b"), arg("xs"), arg("ws"),
        arg("d"), arg("out_dtype_code"), arg("config"), arg("stream_ptr"));
    m.def("benchmark_cutlass_int8_dequant_config", &benchmark_cutlass_int8_dequant_config, arg("a"), arg("b"),
        arg("xs"), arg("ws"), arg("d"), arg("out_dtype_code"), arg("config"), arg("iterations"),
        arg("stream_ptr"));
    m.def("cutlass_turing_int8_dequant", &cutlass_turing_int8_dequant, arg("a"), arg("b"), arg("xs"), arg("ws"),
        arg("bias"), arg("d"), arg("out_dtype_code"), arg("stream_ptr"));
    m.def("cutlass_int4_dequant", &cutlass_int4_dequant, arg("a"), arg("b"), arg("xs"), arg("ws"), arg("bias"),
        arg("d"), arg("out_dtype_code"), arg("stream_ptr"));
    m.def("cutlass_turing_int4_dequant", &cutlass_turing_int4_dequant, arg("a"), arg("b"), arg("xs"), arg("ws"),
        arg("bias"), arg("d"), arg("out_dtype_code"), arg("stream_ptr"));
    m.def("dequant_int4_grouped_to_int8", &dequant_int4_grouped_to_int8, arg("qw"), arg("s_rel"),
        arg("codebook").none(), arg("out"), arg("g"), arg("stream_ptr"));
    m.def("dequant_int4_grouped_to_int8_e4m3", &dequant_int4_grouped_to_int8_e4m3, arg("qw"), arg("s_rel"),
        arg("codebook").none(), arg("out"), arg("g"), arg("stream_ptr"));
    m.def("quantize_w4a8_convrot", &quantize_w4a8_convrot, arg("rotated"), arg("codebook"), arg("packed"),
        arg("s_rel"), arg("s_channel"), arg("stochastic"), arg("seed"), arg("stream_ptr"));
    m.def("quantize_wxa8_convrot_fused", &quantize_wxa8_convrot_fused, arg("weight"), arg("codebook"),
        arg("packed"), arg("s_rel"), arg("s_channel"), arg("bits"), arg("group_size"), arg("stochastic"),
        arg("seed"), arg("stream_ptr"));
    m.def("pack_w4a8_mma_inplace", &pack_w4a8_mma_inplace, arg("data"), arg("scales"), arg("scratch"),
        arg("stream_ptr"));
    m.def("memmove", &memmove_bytes, arg("dst"), arg("src"), arg("flags"), arg("stream_ptr"));
    m.def("w4a8_codebook_gemm_chunked", &w4a8_codebook_gemm_chunked, arg("xq"), arg("weight"), arg("s_rel"),
        arg("codebook").none(), arg("s_channel"), arg("xs"), arg("bias").none(), arg("workspace"), arg("out"),
        arg("g"), arg("chunk_cols"), arg("out_dtype_code"), arg("stream_ptr"), arg("mma_packed") = false);
    m.def("w4a8_codebook_mma_linear", &w4a8_codebook_mma_linear, arg("input"), arg("rotated").none(),
        arg("partial_absmax").none(), arg("act_weight").none(), arg("act_eps"), arg("act_code"), arg("xq"),
        arg("weight"), arg("decode_lut").none(), arg("s_channel"), arg("xs"), arg("bias").none(),
        arg("residual").none(), arg("residual_scale").none(), arg("workspace"), arg("counters"), arg("out"),
        arg("convrot_group_size"), arg("g"), arg("out_dtype_code"), arg("stream_ptr"));
    m.def("w4a8_codebook_linear_chunked", &w4a8_codebook_linear_chunked, arg("input"), arg("xq"), arg("xs"),
        arg("weight"), arg("s_rel"), arg("codebook").none(), arg("s_channel"), arg("bias").none(),
        arg("workspace"), arg("out"), arg("convrot_group_size"), arg("g"), arg("chunk_cols"),
        arg("out_dtype_code"), arg("stream_ptr"), arg("mma_packed") = false);
    m.def("w4a8_codebook_gemv", &w4a8_codebook_gemv, arg("input"), arg("xq"), arg("xs"), arg("weight"),
        arg("s_rel"), arg("codebook").none(), arg("s_channel"), arg("bias").none(), arg("out"),
        arg("convrot_group_size"), arg("g"), arg("out_dtype_code"), arg("stream_ptr"));
    m.def("quantize_int8_rowwise_convrot", &quantize_int8_rowwise_convrot, arg("input"), arg("output"),
        arg("scales"), arg("group_size"), arg("stochastic"), arg("seed"), arg("stream_ptr"));
    m.def("rotate_int8_convrot_weight", &rotate_int8_convrot_weight, arg("input"), arg("output"),
        arg("group_size"), arg("stream_ptr"));
    m.def("quantize_int8_convrot_staged", &quantize_int8_convrot_staged, arg("input"), arg("rotated"),
        arg("partial_absmax"), arg("output"), arg("scales"), arg("group_size"), arg("stochastic"), arg("seed"),
        arg("stream_ptr"));
    m.def("quantize_int8_rowwise_convrot64", &quantize_int8_rowwise_convrot64, arg("input"), arg("output"),
        arg("scales"), arg("group_size"), arg("stochastic"), arg("act_code"), arg("seed"), arg("act_weight"),
        arg("act_eps"), arg("stream_ptr"));
    m.def("dequantize_int8_linear", &dequantize_int8_linear, arg("input"), arg("x_scales"), arg("weight_scales"),
        arg("bias"), arg("output"), arg("output_dtype_code"), arg("stream_ptr"));
    m.def("int8_gemv_dequant", &int8_gemv_dequant, arg("input"), arg("weight"), arg("x_scales"),
        arg("weight_scales"), arg("bias"), arg("output"), arg("output_dtype_code"), arg("stream_ptr"),
        arg("residual") = nb::none(), arg("residual_scale") = nb::none());
    m.def("int8_linear_m1", &int8_linear_m1, arg("input"), arg("q_scratch"), arg("x_scales"), arg("weight"),
        arg("weight_scales"), arg("bias"), arg("output"), arg("output_dtype_code"), arg("convrot"),
        arg("group_size"), arg("act_code"), arg("act_weight"), arg("act_eps"), arg("stream_ptr"),
        arg("residual") = nb::none(), arg("residual_scale") = nb::none());
    m.def("dequantize_int8_simple", &dequantize_int8_simple, arg("input"), arg("scale"), arg("output"),
        arg("inner_dim"), arg("scale_mode"), arg("stream_ptr"));
    m.def("dequantize_int8_convrot_weight", &dequantize_int8_convrot_weight, arg("input"), arg("scale"),
        arg("output"), arg("group_size"), arg("stream_ptr"));
    m.def("apply_rope", &apply_rope, arg("xq"), arg("freqs"), arg("xq_out"), arg("xk") = nullptr,
        arg("xk_out") = nullptr, arg("stream_ptr"), arg("split_half") = false);
    m.def("rms_rope", &rms_rope, arg("q"), arg("k"), arg("freqs"), arg("q_scale"), arg("k_scale"), arg("q_out"),
        arg("k_out"), arg("epsilon"), arg("stream_ptr"), arg("split_half") = false, arg("rot_dim") = 0);
    m.def("rms_rope1", &rms_rope1, arg("q"), arg("freqs"), arg("q_scale"), arg("q_out"), arg("epsilon"),
        arg("stream_ptr"), arg("split_half") = false);
    m.def("quantize_nvfp4", &quantize_nvfp4, arg("input"), arg("global_scale"), arg("output"),
        arg("block_scales"), arg("epsilon"), arg("pad_16x") = false, arg("hi_first") = true, arg("stream_ptr"));
    m.def("dequantize_nvfp4", &dequantize_nvfp4, arg("input"), arg("global_scale"), arg("block_scales"),
        arg("output"), arg("output_dtype_code"), arg("hi_first") = true, arg("stream_ptr"));
    m.def("quantize_mxfp8", &quantize_mxfp8, arg("input"), arg("output"), arg("block_scales"),
        arg("pad_32x") = false, arg("stream_ptr"));
    m.def("_quant_v_int8", &quant_v_int8, arg("v"), arg("out"), arg("scale"), arg("padded_n"),
        arg("input_dtype_code"), arg("stream_ptr"));
    m.def("_quant_qk_per_thread_int8", &quant_qk_per_thread_int8, arg("q"), arg("q_int8"), arg("q_scale"),
        arg("k"), arg("k_int8"), arg("k_scale"), arg("blk_q"), arg("warp_q"), arg("blk_k"), arg("warp_k"),
        arg("input_dtype_code"), arg("stream_ptr"), arg("anchor_indices_ptr"));
    m.def("_sage_attn", &sage_attn, arg("q"), arg("k"), arg("v"), arg("o"), arg("q_scale"), arg("k_scale"),
        arg("v_scale"), arg("sm_scale"), arg("output_dtype_code"), arg("stream_ptr"));
    m.def("sage_prepare_key_mask", &sage_prepare_key_mask, arg("mask"), arg("packed"), arg("stream_ptr"));
    m.def("sage_sdpa_quantize", &sage_sdpa_quantize, arg("q"), arg("k"), arg("v"), arg("q_int8"), arg("q_scale"),
        arg("k_int8"), arg("k_scale"), arg("v_int8"), arg("v_scale"), arg("cta_k"), arg("input_dtype_code"),
        arg("stream_ptr"), arg("anchor_indices_ptr"));
    m.def("sage_sdpa_prequantized", &sage_sdpa_prequantized, arg("q_int8"), arg("k_int8"), arg("v_int8"),
        arg("o"), arg("q_scale"), arg("k_scale"), arg("v_scale"), arg("cta_k"), arg("sm_scale"),
        arg("output_dtype_code"), arg("stream_ptr"), arg("attn_mask"));
    m.def("sage_sdpa", &sage_sdpa, arg("q"), arg("k"), arg("v"), arg("o"), arg("q_int8"), arg("q_scale"),
        arg("k_int8"), arg("k_scale"), arg("v_int8"), arg("v_scale"), arg("sm_scale"), arg("input_dtype_code"),
        arg("output_dtype_code"), arg("stream_ptr"), arg("anchor_indices_ptr"), arg("attn_mask"), arg("cta_k"));
    m.def("svdquant_quantize_w4a4", &svdquant_quantize_w4a4, arg("x"), arg("smooth"), arg("lora_down"),
        arg("q_x"), arg("ascales"), arg("lora_act"), arg("act_unsigned"), arg("stream_ptr"));
    m.def("svdquant_scaled_mm_w4a4", &svdquant_scaled_mm_w4a4, arg("act"), arg("wgt"), arg("ascales"),
        arg("wscales"), arg("lora_act_in"), arg("lora_up"), arg("bias"), arg("out"), arg("act_unsigned"),
        arg("fast_accum"), arg("shared_scale"), arg("fuse_lora"), arg("stream_ptr"));
    m.def("awq_w4a16", &awq_w4a16, arg("x"), arg("qweight"), arg("wscales"), arg("wzeros"), arg("out"),
        arg("group_size"), arg("stream_ptr"));
    m.def("na3d", &na3d, arg("q"), arg("k"), arg("v"), arg("out"), arg("batch"), arg("t_size"), arg("h_size"),
        arg("w_size"), arg("num_heads"), arg("head_dim"), arg("kt"), arg("kh"), arg("kw"), arg("causal_t"),
        arg("causal_h"), arg("causal_w"), arg("scale"), arg("dtype_code"), arg("stream_ptr"));
    m.def("gated_delta_decode_fused", &gated_delta_decode_fused, arg("mixed_qkv"), arg("x"), arg("w_a"),
        arg("w_b"), arg("dt_bias"), arg("g_decay"), arg("state"), arg("out"), arg("snapshots") = nb::none(),
        arg("z"), arg("norm_w"), arg("eps"), arg("key_dim"), arg("num_key_heads"), arg("scale"),
        arg("stream_ptr"));
    m.def("deltanet_conv_step", &deltanet_conv_step, arg("proj"), arg("conv_state"), arg("conv_w"),
        arg("conv_b") = nb::none(), arg("conv_out"), arg("conv_snaps") = nb::none(), arg("stream_ptr"));
    m.def("gated_delta_decode_deferred", &gated_delta_decode_deferred, arg("x"), arg("w_a"), arg("w_b"),
        arg("dt_bias"), arg("g_decay"), arg("qkv_buf"), arg("gates_buf"), arg("sumsq_buf"), arg("ctl"),
        arg("state"), arg("out"), arg("z"), arg("norm_w"), arg("eps"), arg("key_dim"), arg("num_key_heads"),
        arg("scale"), arg("stream_ptr"));
    m.def("deltanet_conv_deferred", &deltanet_conv_deferred, arg("proj"), arg("proj_buf"), arg("conv_state"),
        arg("conv_w"), arg("conv_b") = nb::none(), arg("qkv_buf"), arg("ctl"), arg("stream_ptr"));
    m.def("sol_attn_plan", &sol_attn_plan_py, arg("batch"), arg("seq_len"), arg("num_heads"),
        arg("token_aug") = 0);
    m.def("sol_attn", &sol_attn, arg("q"), arg("k"), arg("v"), arg("out"), arg("workspace"), arg("batch"),
        arg("seq_len"), arg("num_heads"), arg("head_dim"), arg("tau"), arg("scale"), arg("sink_start"),
        arg("sink_end"), arg("sink_q_start"), arg("sink_q_end"), arg("stream_ptr"), arg("key_bias") = nb::none(),
        arg("threshold") = nb::none(), arg("block_len") = nb::none(), arg("tail") = true, arg("token_aug") = 0);
    m.def("sol_producer_begin", &sol_producer_begin_py, arg("workspace"), arg("batch"), arg("seq_len"),
        arg("num_heads"), arg("stream_ptr"), arg("token_aug") = 0);
    m.def("sol_producer_chunk", &sol_producer_chunk_py, arg("workspace"), arg("qkv"), arg("fab"), arg("qw"),
        arg("kw"), arg("kmean"), arg("vscale"), arg("rope_eps"), arg("rot_dim"), arg("t0"), arg("m"),
        arg("batch"), arg("seq_len"), arg("num_heads"), arg("stream_ptr"), arg("block_len") = nb::none(),
        arg("token_aug") = 0);
    m.def("sol_attn_core", &sol_attn_core_py, arg("workspace"), arg("out"), arg("vscale"), arg("kmean_next"),
        arg("vamax_out"), arg("batch"), arg("seq_len"), arg("num_heads"), arg("tau"), arg("scale"),
        arg("sink_start"), arg("sink_end"), arg("sink_q_start"), arg("sink_q_end"), arg("stream_ptr"),
        arg("threshold") = nb::none(), arg("block_len") = nb::none(), arg("tail") = true, arg("token_aug") = 0);
    m.def("flash_attention_decode", &flash_attention_decode, arg("q"), arg("k"), arg("v"), arg("kv_lengths"),
        arg("output"), arg("softmax_lse"), arg("softmax_lse_accum"), arg("output_accum"), arg("num_splits"),
        arg("stream_ptr"));
    m.def("flash_attention_decode_gqa", &flash_attention_decode_gqa, arg("q"), arg("k"), arg("v"),
        arg("kv_lengths"), arg("output"), arg("softmax_lse"), arg("softmax_lse_accum"), arg("output_accum"),
        arg("num_splits"), arg("causal"), arg("stream_ptr"));
    m.def("flash_attention_decode_tree_merge", &flash_attention_decode_tree_merge, arg("out"), arg("lse"),
        arg("q"), arg("k"), arg("v"), arg("mask"), arg("merged"), arg("stream_ptr"));
    m.def("cutlass_fp16_conv3d", &cutlass_fp16_conv3d, arg("x"), arg("w"), arg("bias"), arg("residual"),
        arg("out"), arg("N"), arg("D"), arg("H"), arg("W"), arg("C"), arg("K"), arg("T"), arg("R"), arg("S"),
        arg("sd"), arg("sh"), arg("sw"), arg("stream_ptr"), arg("config") = -1, arg("xs_w") = 0, arg("xs_h") = 0,
        arg("xs_d") = 0, arg("xs_n") = 0, arg("os_w") = 0, arg("os_h") = 0, arg("os_d") = 0, arg("os_n") = 0);
    m.def("group_norm_silu_pad3d", &group_norm_silu_pad3d, arg("x"), arg("weight"), arg("bias"), arg("out"),
        arg("workspace"), arg("stats"), arg("B"), arg("C"), arg("T"), arg("H"), arg("W"), arg("num_groups"),
        arg("eps"), arg("left"), arg("right"), arg("top"), arg("bottom"), arg("front"), arg("silu"),
        arg("zero_pad"), arg("row_stride"), arg("dtype_code"), arg("stream_ptr"));
    m.def("group_norm_stats3d", &group_norm_stats3d, arg("x"), arg("workspace"), arg("stats"), arg("B"),
        arg("C"), arg("T"), arg("H"), arg("W"), arg("num_groups"), arg("eps"), arg("row_stride"),
        arg("dtype_code"), arg("stream_ptr"));
    m.def("adaln", &adaln, arg("x"), arg("scale"), arg("shift"), arg("out"), arg("N"), arg("D"),
        arg("scale_group"), arg("shift_group"), arg("eps"), arg("dtype_code"), arg("stream_ptr"));
    m.def("rms_adaln", &rms_adaln, arg("x"), arg("scale"), arg("shift"), arg("out"), arg("N"), arg("D"),
        arg("scale_group"), arg("shift_group"), arg("eps"), arg("dtype_code"), arg("stream_ptr"));
    m.def("delaunay_vote", launch_adapter<launch_delaunay_vote>, arg("pt_tet"), arg("pt_prio"), arg("n_pts"),
        arg("vote"), arg("stream_ptr"));
    m.def("delaunay_split", launch_adapter<launch_delaunay_split>, arg("n_tets"), arg("vote"), arg("split_rank"),
        arg("prio_to_pt"), arg("tet_v"), arg("tet_opp"), arg("alive"), arg("pt_tet"), arg("active"),
        arg("stream_ptr"));
    m.def("delaunay_relocate_split", launch_adapter<launch_delaunay_relocate_split>, arg("n_pts"), arg("vote"),
        arg("split_rank"), arg("base_new"), arg("tet_v"), arg("points"), arg("pt_tet"), arg("stream_ptr"));
    m.def("delaunay_flip_detect", launch_adapter<launch_delaunay_flip_detect>, arg("n_active"),
        arg("active_list"), arg("active_flag"), arg("tet_v"), arg("tet_opp"), arg("points"), arg("cand_info"),
        arg("cand_n"), arg("cand_m"), arg("owner"), arg("retry"), arg("stream_ptr"));
    m.def("delaunay_flip_decide", launch_adapter<launch_delaunay_flip_decide>, arg("n_cand"), arg("active_list"),
        arg("cand_info"), arg("cand_n"), arg("cand_m"), arg("owner"), arg("exec"), arg("active_next"),
        arg("stream_ptr"));
    m.def("delaunay_flip_execute", launch_adapter<launch_delaunay_flip_execute>, arg("n_cand"),
        arg("active_list"), arg("exec"), arg("cand_n"), arg("cand_m"), arg("slot_rank"), arg("run_rank"),
        arg("base_new"), arg("points"), arg("tet_v"), arg("tet_opp"), arg("alive"), arg("flipped"),
        arg("redirect"), arg("pend"), arg("new_tets"), arg("active_next"), arg("stream_ptr"));
    m.def("delaunay_flip_fixup", launch_adapter<launch_delaunay_flip_fixup>, arg("n_run"), arg("new_tets"),
        arg("flipped"), arg("redirect"), arg("tet_opp"), arg("pend"), arg("stream_ptr"));
    m.def("delaunay_relocate_flip", launch_adapter<launch_delaunay_relocate_flip>, arg("n_pts"), arg("flipped"),
        arg("new_tets"), arg("tet_v"), arg("points"), arg("pt_tet"), arg("stream_ptr"));
    m.def("delaunay_compact", launch_adapter<launch_delaunay_compact>, arg("n_tets"), arg("alive"),
        arg("new_index"), arg("tet_v"), arg("tet_opp"), arg("out_tets"), arg("out_nbr"), arg("stream_ptr"));
    m.def("mesh_bvh_build", launch_adapter<launch_mesh_bvh_build>, arg("codes"), arg("tris"), arg("n_leaves"),
        arg("child"), arg("parent"), arg("visits"), arg("box"), arg("stream_ptr"));
    m.def("closest_point_on_mesh", launch_adapter<launch_closest_point_on_mesh>, arg("points"), arg("n_points"),
        arg("tris"), arg("tri_index"), arg("n_leaves"), arg("child"), arg("box"), arg("max_dist"), arg("dist"),
        arg("closest"), arg("face"), arg("stream_ptr"));
    m.def("closest_hit_on_mesh", launch_adapter<launch_closest_hit_on_mesh>, arg("origins"), arg("directions"),
        arg("n_rays"), arg("tris"), arg("tri_index"), arg("n_leaves"), arg("child"), arg("box"), arg("tmin"),
        arg("tmax"), arg("cull_backface"), arg("t"), arg("face"), arg("stream_ptr"));
    m.def("connected_components", launch_adapter<launch_connected_components>, arg("edges"), arg("n_edges"),
        arg("edges_int64"), arg("n_nodes"), arg("parent"), arg("labels"), arg("stream_ptr"));
    m.def("edge_collapse_checks", launch_adapter<launch_edge_collapse_checks>, arg("verts"), arg("faces"),
        arg("offsets"), arg("cursor"), arg("fan"), arg("edges"), arg("positions"), arg("n_corners"),
        arg("n_edges"), arg("cos_threshold"), arg("flips"), arg("skinny"), arg("link_ok"), arg("stream_ptr"));
    m.def("min_cut_init", launch_adapter<launch_min_cut_init>, arg("n"), arg("K"), arg("nbr"), arg("cap"),
        arg("r"), arg("rev"), arg("stream_ptr"));
    m.def("min_cut_global_relabel", launch_adapter<launch_min_cut_global_relabel>, arg("n"), arg("K"),
        arg("nbr"), arg("rev"), arg("r"), arg("rt"), arg("tol"), arg("big"), arg("h"), arg("lists"),
        arg("counts"), arg("stream_ptr"));
    m.def("min_cut_rebuild_active", launch_adapter<launch_min_cut_rebuild_active>, arg("n"), arg("e"), arg("h"),
        arg("tol"), arg("big"), arg("list"), arg("count"), arg("queued"), arg("stream_ptr"));
    m.def("min_cut_iterate", launch_adapter<launch_min_cut_iterate>, arg("n"), arg("K"), arg("nbr"), arg("rev"),
        arg("r"), arg("e"), arg("rt"), arg("h"), arg("inc"), arg("hn"), arg("tol"), arg("big"), arg("list"),
        arg("count"), arg("list_out"), arg("count_out"), arg("queued"), arg("active"), arg("stream_ptr"));
}
