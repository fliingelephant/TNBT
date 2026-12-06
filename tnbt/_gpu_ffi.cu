#include <atomic>
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <math.h>
#include <stdint.h>
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

__device__ inline double fast_rsqrt_f64(double x) {
    // Hardware ~22-bit approx + 2 FMA Newton-Raphson steps -> full 53-bit IEEE-754 double.
    double y;
    asm("rsqrt.approx.f64 %0, %1;" : "=d"(y) : "d"(x));
    y = fma(0.5 * y, fma(-x, y * y, 1.0), y);
    y = fma(0.5 * y, fma(-x, y * y, 1.0), y);
    return y;
}

__device__ inline double fast_rcp_f64(double x) {
    // Hardware ~22-bit approx + 2 FMA Newton-Raphson steps -> full 53-bit IEEE-754 double.
    // Valid for normal x (e.g. x >= 1.0 && x < 1e200).
    double y;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
    y = fma(y, fma(-x, y, 1.0), y);
    y = fma(y, fma(-x, y, 1.0), y);
    return y;
}

__device__ __forceinline__ double warp_reduce_max(double val) {
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_down_sync(0xffffffff, val, off);
        if (o > val) val = o;
    }
    return val;
}

__device__ __forceinline__ void givens_rotate_pair(
    double c, double sr, double si,
    double& pr, double& pi, double& qr, double& qi) {
    double npr = fma(c, pr, fma(sr, qr, -si * qi));
    double npi = fma(c, pi, fma(sr, qi,  si * qr));
    double nqr = fma(c, qr, -fma(sr, pr,  si * pi));
    double nqi = fma(c, qi, -fma(sr, pi, -si * pr));
    pr = npr; pi = npi; qr = nqr; qi = nqi;
}

// ============================================================================
// 1. Multi-Warp Parallel One-Sided Jacobi SVD (C128, 1 <= M <= 32, 1 <= N <= 32)
//    - 1 warp per disjoint row pair, 1 lane per column, ZERO inner loops.
//    - 100% bank-conflict-free SMEM, 0 local-memory spills, zero squaring.
//    - Outputs unitary U (M x M) and nonnegative descending S (M).
// ============================================================================
__global__ void svd_left_z128_kernel(
    const cuDoubleComplex* __restrict__ A_in,
    cuDoubleComplex* __restrict__ U_out,
    double* __restrict__ S_out,
    int M, int N)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = nthreads >> 5;

    __shared__ double Ar[32][32];
    __shared__ double Ai[32][32];
    __shared__ double Wr[32][32]; // W = U^H (row-major -> 100% bank-conflict-free)
    __shared__ double Wi[32][32];
    __shared__ double wmax[16];
    __shared__ double row_max[32];
    __shared__ double row_floor[32];
    __shared__ double d_arr[32];
    __shared__ int perm[32];

    const cuDoubleComplex* Ab = A_in + (size_t)b * M * N;
    int total = M * N;
    int any_bad = 0;
    double lmax = 0.0;
    for (int e = tid; e < total; e += nthreads) {
        cuDoubleComplex z = Ab[e];
        if (!isfinite(z.x) || !isfinite(z.y)) {
            any_bad = 1;
        } else {
            double mx = fmax(fabs(z.x), fabs(z.y));
            if (mx > lmax) lmax = mx;
        }
    }
    if (__syncthreads_or(any_bad)) {
        cuDoubleComplex* Ub = U_out + (size_t)b * M * M;
        double* Sb = S_out + (size_t)b * M;
        for (int e = tid; e < M; e += nthreads) Sb[e] = NAN;
        for (int e = tid; e < M * M; e += nthreads) Ub[e] = make_cuDoubleComplex(NAN, NAN);
        return;
    }
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_down_sync(0xffffffff, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) wmax[warp] = lmax;
    __syncthreads();
    double scale = wmax[0];
    for (int w = 1; w < nwarps; ++w) if (wmax[w] > scale) scale = wmax[w];
    __syncthreads();

    double pre = (scale > 0.0 && scale < 1e-300) ? 1e300 : 1.0;
    double sc_eff = scale * pre;
    for (int i = warp; i < M; i += nwarps) {
        double rmax = 0.0;
        if (lane < N) {
            cuDoubleComplex z = Ab[i * N + lane];
            double xr = (scale > 0.0) ? ((z.x * pre) / sc_eff) : 0.0;
            double xi = (scale > 0.0) ? ((z.y * pre) / sc_eff) : 0.0;
            Ar[i][lane] = xr;
            Ai[i][lane] = xi;
            rmax = fmax(fabs(xr), fabs(xi));
        }
        if (lane < M) {
            Wr[i][lane] = (i == lane) ? 1.0 : 0.0;
            Wi[i][lane] = 0.0;
        }
        for (int off = 16; off > 0; off >>= 1) {
            double o = __shfl_down_sync(0xffffffff, rmax, off);
            if (o > rmax) rmax = o;
        }
        if (lane == 0) {
            row_max[i] = rmax;
            row_floor[i] = 0.0;
        }
    }
    __syncthreads();

    if (scale > 0.0 && M > 1) {
        int M_even = (M + 1) & ~1;
        int ring = M_even - 1;
        // Above complex dot-product roundoff floor (~sqrt(2N)*eps) so converged
        // matrices exit in ~5-9 sweeps rather than chasing FP64 roundoff noise.
        double tol = fmax(2.0, 2.0 * sqrt((double)(2 * N))) * 2.220446049250313e-16;
        double tol2 = tol * tol;
        // Per-row roundoff-floor guard: skip rows that canceled to FP64 roundoff
        // of their own mixing scale while preserving unmixed graded/subnormal rows.
        int dim_max = (M > N) ? M : N;
        double noise_tol = fmax(4.0, 4.0 * sqrt((double)(2 * dim_max))) * 2.220446049250313e-16;

        for (int sweep = 0; sweep < 30; ++sweep) {
            int sweep_rot = 0;
            for (int r = 0; r < ring; ++r) {
                int p, q;
                if (warp == 0) {
                    p = 0;
                    q = 1 + r;
                } else {
                    int a = r + warp;
                    if (a >= ring) a -= ring;
                    int b_idx = r + ring - warp;
                    if (b_idx >= ring) b_idx -= ring;
                    p = 1 + a;
                    q = 1 + b_idx;
                }
                if (p < M && q < M) {
                    double rm_p = row_max[p];
                    double rm_q = row_max[q];
                    if (rm_p > noise_tol * row_floor[p] && rm_q > noise_tol * row_floor[q]) {
                        double apr = (lane < N) ? Ar[p][lane] : 0.0;
                        double api = (lane < N) ? Ai[p][lane] : 0.0;
                        double aqr = (lane < N) ? Ar[q][lane] : 0.0;
                        double aqi = (lane < N) ? Ai[q][lane] : 0.0;

                        double ps = fmax(rm_p, rm_q);
                        double pre_pq = (ps < 1e-300) ? 1e300 : 1.0;
                        double inv_ps = fast_rcp_f64(ps * pre_pq);
                        double pr_s = (apr * pre_pq) * inv_ps;
                        double pi_s = (api * pre_pq) * inv_ps;
                        double qr_s = (aqr * pre_pq) * inv_ps;
                        double qi_s = (aqi * pre_pq) * inv_ps;

                        double app   = fma(pr_s, pr_s, pi_s * pi_s);
                        double aqq   = fma(qr_s, qr_s, qi_s * qi_s);
                        double apq_r = fma(pr_s, qr_s, pi_s * qi_s);
                        double apq_i = fma(pi_s, qr_s, -pr_s * qi_s);

                        for (int off = 16; off > 0; off >>= 1) {
                            app   += __shfl_xor_sync(0xffffffff, app, off);
                            aqq   += __shfl_xor_sync(0xffffffff, aqq, off);
                            apq_r += __shfl_xor_sync(0xffffffff, apq_r, off);
                            apq_i += __shfl_xor_sync(0xffffffff, apq_i, off);
                        }

                        double prod = app * aqq;
                        double apq2 = fma(apq_r, apq_r, apq_i * apq_i);
                        if (prod > 1e-270 && apq2 > tol2 * prod) {
                            sweep_rot = 1;
                            double inv_apq = fast_rsqrt_f64(apq2);
                            double er = apq_r * inv_apq;
                            double ei = apq_i * inv_apq;
                            double tau = 0.5 * (app - aqq) * inv_apq;
                            double atau = fabs(tau);
                            double t;
                            if (atau > 1e8) {
                                t = (atau < 1e200) ? (0.5 * copysign(fast_rcp_f64(atau), tau)) : (0.5 / tau);
                            } else {
                                double u2 = fma(atau, atau, 1.0);
                                double denom = atau + u2 * fast_rsqrt_f64(u2);
                                t = copysign(fast_rcp_f64(denom), tau);
                            }
                            double c = fast_rsqrt_f64(fma(t, t, 1.0));
                            double s = t * c;
                            double sr = s * er, si = s * ei;

                            double nrm_p = 0.0, nrm_q = 0.0;
                            if (lane < N) {
                                double npr = fma(c, apr, fma(sr, aqr, -si * aqi));
                                double npi = fma(c, api, fma(sr, aqi,  si * aqr));
                                double nqr = fma(c, aqr, -fma(sr, apr,  si * api));
                                double nqi = fma(c, aqi, -fma(sr, api, -si * apr));
                                Ar[p][lane] = npr;
                                Ai[p][lane] = npi;
                                Ar[q][lane] = nqr;
                                Ai[q][lane] = nqi;
                                nrm_p = fmax(fabs(npr), fabs(npi));
                                nrm_q = fmax(fabs(nqr), fabs(nqi));
                            }
                            for (int off = 16; off > 0; off >>= 1) {
                                double op = __shfl_down_sync(0xffffffff, nrm_p, off);
                                if (op > nrm_p) nrm_p = op;
                                double oq = __shfl_down_sync(0xffffffff, nrm_q, off);
                                if (oq > nrm_q) nrm_q = oq;
                            }
                            if (lane == 0) {
                                row_max[p] = nrm_p;
                                row_max[q] = nrm_q;
                                double ac = fabs(c), as = fabs(s);
                                double ep = fmax(ac * rm_p, as * rm_q);
                                double eq = fmax(ac * rm_q, as * rm_p);
                                if (ep > row_floor[p]) row_floor[p] = ep;
                                if (eq > row_floor[q]) row_floor[q] = eq;
                            }
                            if (lane < M) {
                                double upr = Wr[p][lane], upi = Wi[p][lane];
                                double uqr = Wr[q][lane], uqi = Wi[q][lane];
                                Wr[p][lane] = fma(c, upr, fma(sr, uqr, -si * uqi));
                                Wi[p][lane] = fma(c, upi, fma(sr, uqi,  si * uqr));
                                Wr[q][lane] = fma(c, uqr, -fma(sr, upr,  si * upi));
                                Wi[q][lane] = fma(c, uqi, -fma(sr, upi, -si * upr));
                            }
                        }
                    }
                }
                __syncthreads();
            }
            if (!__syncthreads_or(sweep_rot)) break;
        }
    }

    // Scale-safe row norms -> singular values
    for (int i = warp; i < M; i += nwarps) {
        double xr = (lane < N) ? Ar[i][lane] : 0.0;
        double xi = (lane < N) ? Ai[i][lane] : 0.0;
        double rm = row_max[i];
        double nrm = 0.0;
        if (rm > 0.0) {
            double p2 = (rm < 1e-300) ? 1e300 : 1.0;
            double inv_rme = fast_rcp_f64(rm * p2);
            double sr = (xr * p2) * inv_rme, si = (xi * p2) * inv_rme;
            double s2 = fma(sr, sr, si * si);
            for (int off = 16; off > 0; off >>= 1)
                s2 += __shfl_xor_sync(0xffffffff, s2, off);
            nrm = rm * (s2 * fast_rsqrt_f64(s2)) * scale;
        }
        if (lane == 0) {
            d_arr[i] = nrm;
            perm[i] = i;
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < M - 1; ++i) {
            int best = i;
            for (int j = i + 1; j < M; ++j)
                if (d_arr[perm[j]] > d_arr[perm[best]]) best = j;
            int tmp = perm[i]; perm[i] = perm[best]; perm[best] = tmp;
        }
    }
    __syncthreads();

    cuDoubleComplex* Ub = U_out + (size_t)b * M * M;
    double* Sb = S_out + (size_t)b * M;
    for (int i = tid; i < M; i += nthreads) Sb[i] = d_arr[perm[i]];
    for (int row = warp; row < M; row += nwarps) {
        if (lane < M) {
            int src = perm[lane];
            Ub[row * M + lane] = make_cuDoubleComplex(Wr[src][row], -Wi[src][row]);
        }
    }
}

// ============================================================================
// 1b. Multi-Warp Parallel One-Sided Jacobi SVD (C128, 1 <= M, N <= 64, max > 32)
//     - 1 warp per disjoint row pair, 2 columns per lane (lane, lane + 32).
//     - Exact dynamic SMEM (Ar/Ai M x N, Wr/Wi M x (M|1)) -> zero wasted padding,
//       0 bank conflicts during Jacobi sweeps, odd W stride for final transpose.
//     - Preserves exact scaling, per-row roundoff-floor early exit, descending
//       singular values, and NaN/Inf isolation of the <= 32 kernel.
// ============================================================================
__global__ __launch_bounds__(1024, 1) void svd_left64_z128_kernel(
    const cuDoubleComplex* __restrict__ A_in,
    cuDoubleComplex* __restrict__ U_out,
    double* __restrict__ S_out,
    int M, int N)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = nthreads >> 5;
    int c1 = lane + 32;

    extern __shared__ double smem[];
    __shared__ double wmax[32];
    __shared__ double row_max[64];
    __shared__ double row_floor[64];
    __shared__ double d_arr[64];
    __shared__ int perm[64];
    __shared__ double s_scale, s_tol2, s_noise_tol;

    int stride_N = N;
    int stride_M = M | 1;
    int off_Ai = M * stride_N;
    int off_Wr = 2 * off_Ai;
    int off_Wi = off_Wr + M * stride_M;

    const cuDoubleComplex* Ab = A_in + (size_t)b * M * N;
    int total = M * N;
    int any_bad = 0;
    double lmax = 0.0;
    for (int e = tid; e < total; e += nthreads) {
        cuDoubleComplex z = Ab[e];
        if (!isfinite(z.x) || !isfinite(z.y)) {
            any_bad = 1;
        } else {
            double mx = fmax(fabs(z.x), fabs(z.y));
            if (mx > lmax) lmax = mx;
        }
    }
    if (__syncthreads_or(any_bad)) {
        cuDoubleComplex* Ub = U_out + (size_t)b * M * M;
        double* Sb = S_out + (size_t)b * M;
        for (int e = tid; e < M; e += nthreads) Sb[e] = NAN;
        for (int e = tid; e < M * M; e += nthreads) Ub[e] = make_cuDoubleComplex(NAN, NAN);
        return;
    }
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_down_sync(0xffffffff, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) wmax[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        double sc = wmax[0];
        for (int w = 1; w < nwarps; ++w) if (wmax[w] > sc) sc = wmax[w];
        s_scale = sc;
        double tol = fmax(2.0, 2.0 * sqrt((double)(2 * N))) * 2.220446049250313e-16;
        s_tol2 = tol * tol;
        int dim_max = (M > N) ? M : N;
        s_noise_tol = fmax(4.0, 4.0 * sqrt((double)(2 * dim_max))) * 2.220446049250313e-16;
    }
    __syncthreads();

    double scale = s_scale;
    double pre = (scale > 0.0 && scale < 1e-300) ? 1e300 : 1.0;
    double sc_eff = scale * pre;
    for (int i = warp; i < M; i += nwarps) {
        double rmax = 0.0;
        int row_a = i * stride_N;
        int row_w = i * stride_M;
        if (lane < N) {
            cuDoubleComplex z = Ab[i * N + lane];
            double xr = (scale > 0.0) ? ((z.x * pre) / sc_eff) : 0.0;
            double xi = (scale > 0.0) ? ((z.y * pre) / sc_eff) : 0.0;
            smem[row_a + lane] = xr;
            smem[off_Ai + row_a + lane] = xi;
            rmax = fmax(fabs(xr), fabs(xi));
        }
        if (c1 < N) {
            cuDoubleComplex z = Ab[i * N + c1];
            double xr = (scale > 0.0) ? ((z.x * pre) / sc_eff) : 0.0;
            double xi = (scale > 0.0) ? ((z.y * pre) / sc_eff) : 0.0;
            smem[row_a + c1] = xr;
            smem[off_Ai + row_a + c1] = xi;
            rmax = fmax(rmax, fmax(fabs(xr), fabs(xi)));
        }
        if (lane < M) {
            smem[off_Wr + row_w + lane] = (i == lane) ? 1.0 : 0.0;
            smem[off_Wi + row_w + lane] = 0.0;
        }
        if (c1 < M) {
            smem[off_Wr + row_w + c1] = (i == c1) ? 1.0 : 0.0;
            smem[off_Wi + row_w + c1] = 0.0;
        }
        for (int off = 16; off > 0; off >>= 1) {
            double o = __shfl_down_sync(0xffffffff, rmax, off);
            if (o > rmax) rmax = o;
        }
        if (lane == 0) {
            row_max[i] = rmax;
            row_floor[i] = 0.0;
        }
    }
    __syncthreads();

    if (scale > 0.0 && M > 1) {
        int M_even = (M + 1) & ~1;
        int npairs = M_even >> 1;
        int ring = M_even - 1;
        bool has_a0 = (lane < N);
        bool has_a1 = (c1 < N);
        bool has_w0 = (lane < M);
        bool has_w1 = (c1 < M);

        for (int sweep = 0; sweep < 40; ++sweep) {
            int sweep_rot = 0;
            for (int r = 0; r < ring; ++r) {
                for (int pair_idx = warp; pair_idx < npairs; pair_idx += nwarps) {
                    int p, q;
                    if (pair_idx == 0) {
                        p = 0;
                        q = 1 + r;
                    } else {
                        int a = r + pair_idx;
                        if (a >= ring) a -= ring;
                        int b_idx = r + ring - pair_idx;
                        if (b_idx >= ring) b_idx -= ring;
                        p = 1 + a;
                        q = 1 + b_idx;
                    }
                    if (p < M && q < M) {
                        double ntol = s_noise_tol;
                        if (row_max[p] > ntol * row_floor[p] && row_max[q] > ntol * row_floor[q]) {
                            int pa = p * stride_N;
                            int qa = q * stride_N;
                            double ps = fmax(row_max[p], row_max[q]);
                            double pre_pq = (ps < 1e-300) ? 1e300 : 1.0;
                            double inv_ps = fast_rcp_f64(ps * pre_pq);

                            double app = 0.0, aqq = 0.0, apq_r = 0.0, apq_i = 0.0;
                            if (has_a0) {
                                double pr = (smem[pa + lane] * pre_pq) * inv_ps;
                                double pi = (smem[off_Ai + pa + lane] * pre_pq) * inv_ps;
                                double qr = (smem[qa + lane] * pre_pq) * inv_ps;
                                double qi = (smem[off_Ai + qa + lane] * pre_pq) * inv_ps;
                                app   = fma(pr, pr, pi * pi);
                                aqq   = fma(qr, qr, qi * qi);
                                apq_r = fma(pr, qr, pi * qi);
                                apq_i = fma(pi, qr, -pr * qi);
                            }
                            if (has_a1) {
                                double pr = (smem[pa + c1] * pre_pq) * inv_ps;
                                double pi = (smem[off_Ai + pa + c1] * pre_pq) * inv_ps;
                                double qr = (smem[qa + c1] * pre_pq) * inv_ps;
                                double qi = (smem[off_Ai + qa + c1] * pre_pq) * inv_ps;
                                app   = fma(pr, pr, fma(pi, pi, app));
                                aqq   = fma(qr, qr, fma(qi, qi, aqq));
                                apq_r = fma(pr, qr, fma(pi, qi, apq_r));
                                apq_i = fma(pi, qr, fma(-pr, qi, apq_i));
                            }

                            for (int off = 16; off > 0; off >>= 1) {
                                app   += __shfl_xor_sync(0xffffffff, app, off);
                                aqq   += __shfl_xor_sync(0xffffffff, aqq, off);
                                apq_r += __shfl_xor_sync(0xffffffff, apq_r, off);
                                apq_i += __shfl_xor_sync(0xffffffff, apq_i, off);
                            }

                            double prod = app * aqq;
                            double apq2 = fma(apq_r, apq_r, apq_i * apq_i);
                            if (prod > 1e-270 && apq2 > s_tol2 * prod) {
                                sweep_rot = 1;
                                double inv_apq = fast_rsqrt_f64(apq2);
                                double er = apq_r * inv_apq;
                                double ei = apq_i * inv_apq;
                                double tau = 0.5 * (app - aqq) * inv_apq;
                                double atau = fabs(tau);
                                double t;
                                if (atau > 1e8) {
                                    t = (atau < 1e200) ? (0.5 * copysign(fast_rcp_f64(atau), tau)) : (0.5 / tau);
                                } else {
                                    double u2 = fma(atau, atau, 1.0);
                                    double denom = atau + u2 * fast_rsqrt_f64(u2);
                                    t = copysign(fast_rcp_f64(denom), tau);
                                }
                                double c = fast_rsqrt_f64(fma(t, t, 1.0));
                                double s = t * c;
                                double sr = s * er, si = s * ei;
                                if (lane == 0) {
                                    double ac = fabs(c), as = fabs(s);
                                    double rm_p = row_max[p], rm_q = row_max[q];
                                    double ep = fmax(ac * rm_p, as * rm_q);
                                    double eq = fmax(ac * rm_q, as * rm_p);
                                    if (ep > row_floor[p]) row_floor[p] = ep;
                                    if (eq > row_floor[q]) row_floor[q] = eq;
                                }

                                double nrm_p = 0.0, nrm_q = 0.0;
                                if (has_a0) {
                                    double pr = smem[pa + lane], pi = smem[off_Ai + pa + lane];
                                    double qr = smem[qa + lane], qi = smem[off_Ai + qa + lane];
                                    givens_rotate_pair(c, sr, si, pr, pi, qr, qi);
                                    smem[pa + lane] = pr;
                                    smem[off_Ai + pa + lane] = pi;
                                    smem[qa + lane] = qr;
                                    smem[off_Ai + qa + lane] = qi;
                                    nrm_p = fmax(fabs(pr), fabs(pi));
                                    nrm_q = fmax(fabs(qr), fabs(qi));
                                }
                                if (has_a1) {
                                    double pr = smem[pa + c1], pi = smem[off_Ai + pa + c1];
                                    double qr = smem[qa + c1], qi = smem[off_Ai + qa + c1];
                                    givens_rotate_pair(c, sr, si, pr, pi, qr, qi);
                                    smem[pa + c1] = pr;
                                    smem[off_Ai + pa + c1] = pi;
                                    smem[qa + c1] = qr;
                                    smem[off_Ai + qa + c1] = qi;
                                    nrm_p = fmax(nrm_p, fmax(fabs(pr), fabs(pi)));
                                    nrm_q = fmax(nrm_q, fmax(fabs(qr), fabs(qi)));
                                }
                                nrm_p = warp_reduce_max(nrm_p);
                                nrm_q = warp_reduce_max(nrm_q);
                                if (lane == 0) {
                                    row_max[p] = nrm_p;
                                    row_max[q] = nrm_q;
                                }
                                int pw = p * stride_M;
                                int qw = q * stride_M;
                                if (has_w0) {
                                    double upr = smem[off_Wr + pw + lane], upi = smem[off_Wi + pw + lane];
                                    double uqr = smem[off_Wr + qw + lane], uqi = smem[off_Wi + qw + lane];
                                    givens_rotate_pair(c, sr, si, upr, upi, uqr, uqi);
                                    smem[off_Wr + pw + lane] = upr;
                                    smem[off_Wi + pw + lane] = upi;
                                    smem[off_Wr + qw + lane] = uqr;
                                    smem[off_Wi + qw + lane] = uqi;
                                }
                                if (has_w1) {
                                    double upr = smem[off_Wr + pw + c1], upi = smem[off_Wi + pw + c1];
                                    double uqr = smem[off_Wr + qw + c1], uqi = smem[off_Wi + qw + c1];
                                    givens_rotate_pair(c, sr, si, upr, upi, uqr, uqi);
                                    smem[off_Wr + pw + c1] = upr;
                                    smem[off_Wi + pw + c1] = upi;
                                    smem[off_Wr + qw + c1] = uqr;
                                    smem[off_Wi + qw + c1] = uqi;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
            if (!__syncthreads_or(sweep_rot)) break;
        }
    }

    // Scale-safe row norms -> singular values
    for (int i = warp; i < M; i += nwarps) {
        double rm = row_max[i];
        double nrm = 0.0;
        if (rm > 0.0) {
            double p2 = (rm < 1e-300) ? 1e300 : 1.0;
            double inv_rme = fast_rcp_f64(rm * p2);
            int row_a = i * stride_N;
            double s2 = 0.0;
            if (lane < N) {
                double sr = (smem[row_a + lane] * p2) * inv_rme;
                double si = (smem[off_Ai + row_a + lane] * p2) * inv_rme;
                s2 = fma(sr, sr, si * si);
            }
            if (c1 < N) {
                double sr = (smem[row_a + c1] * p2) * inv_rme;
                double si = (smem[off_Ai + row_a + c1] * p2) * inv_rme;
                s2 = fma(sr, sr, fma(si, si, s2));
            }
            for (int off = 16; off > 0; off >>= 1)
                s2 += __shfl_xor_sync(0xffffffff, s2, off);
            nrm = rm * (s2 * fast_rsqrt_f64(s2)) * s_scale;
        }
        if (lane == 0) {
            d_arr[i] = nrm;
        }
    }
    __syncthreads();

    // Parallel stable descending sort of d_arr[0..M-1] into perm[0..M-1]
    for (int i = tid; i < M; i += nthreads) {
        double val = d_arr[i];
        int rank = 0;
        for (int j = 0; j < M; ++j) {
            double vj = d_arr[j];
            if (vj > val || (vj == val && j < i)) ++rank;
        }
        perm[rank] = i;
    }
    __syncthreads();

    cuDoubleComplex* Ub = U_out + (size_t)b * M * M;
    double* Sb = S_out + (size_t)b * M;
    for (int i = tid; i < M; i += nthreads) Sb[i] = d_arr[perm[i]];
    for (int row = warp; row < M; row += nwarps) {
        if (lane < M) {
            int src = perm[lane];
            Ub[row * M + lane] = make_cuDoubleComplex(smem[off_Wr + src * stride_M + row], -smem[off_Wi + src * stride_M + row]);
        }
        if (c1 < M) {
            int src = perm[c1];
            Ub[row * M + c1] = make_cuDoubleComplex(smem[off_Wr + src * stride_M + row], -smem[off_Wi + src * stride_M + row]);
        }
    }
}

// ============================================================================
// 2. Scale-safe Warp-Parallel Householder QR (C128, M >= N >= 1)
//    - Templated NEED_Q=true (Q, R) and NEED_Q=false (R-only, skips Q accum).
//    - Templated USE_SMEM=true (exact dynamic SMEM, 0 wasted padding, odd stride
//      for 0 bank conflicts) and USE_SMEM=false (column-major L2/global workspace
//      with vr/vi/taus in SMEM for very tall matrices).
//    - R written directly to R_out (strict lower triangle zeroed up front,
//      upper triangle written once per column j) so R consumes 0 SMEM.
//    - Trailing column updates and Q accumulation are warp-parallel across
//      columns with pure warp-shuffle reductions (0 barriers inside column loop).
// ============================================================================
__device__ inline double block_reduce_max(double val, double* warp_buf, int tid, int nwarps) {
    val = warp_reduce_max(val);
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    double mx = warp_buf[0];
    for (int w = 1; w < nwarps; ++w) {
        if (warp_buf[w] > mx) mx = warp_buf[w];
    }
    __syncthreads();
    return mx;
}

__device__ inline double block_reduce_sum(double val, double* warp_buf, int tid, int nwarps) {
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffff, val, off);
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    double s = warp_buf[0];
    for (int w = 1; w < nwarps; ++w) s += warp_buf[w];
    __syncthreads();
    return s;
}

template <bool NEED_Q, bool USE_SMEM>
__global__ __launch_bounds__(512, 1) void hh_qr_z128_kernel(
    const cuDoubleComplex* __restrict__ A_in,
    cuDoubleComplex* __restrict__ Q_out,
    cuDoubleComplex* __restrict__ R_out,
    cuDoubleComplex* __restrict__ W_buf,
    int M, int N)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = nthreads >> 5;

    extern __shared__ double smem[];
    __shared__ double wbuf[16];
    __shared__ double s_tau, s_half;

    int stride = N | 1; // Odd stride => gcd(stride, 16) == 1 => 0 SMEM bank conflicts
    double* Ar = nullptr;
    double* Ai = nullptr;
    double* vr = nullptr;
    double* vi = nullptr;
    double* taus = nullptr;
    cuDoubleComplex* Wb = nullptr;

    if constexpr (USE_SMEM) {
        Ar = smem;
        Ai = Ar + (size_t)M * stride;
        vr = Ai + (size_t)M * stride;
        vi = vr + M;
        if constexpr (NEED_Q) taus = vi + M;
    } else {
        Wb = W_buf + (size_t)b * N * M;
        vr = smem;
        vi = vr + M;
        if constexpr (NEED_Q) taus = vi + M;
    }

    auto get_a = [&](int i, int c, double& xr, double& xi) {
        if constexpr (USE_SMEM) {
            size_t idx = (size_t)i * stride + c;
            xr = Ar[idx];
            xi = Ai[idx];
        } else {
            cuDoubleComplex z = Wb[(size_t)c * M + i];
            xr = z.x;
            xi = z.y;
        }
    };
    auto set_a = [&](int i, int c, double xr, double xi) {
        if constexpr (USE_SMEM) {
            size_t idx = (size_t)i * stride + c;
            Ar[idx] = xr;
            Ai[idx] = xi;
        } else {
            Wb[(size_t)c * M + i] = make_cuDoubleComplex(xr, xi);
        }
    };

    const cuDoubleComplex* Ab = A_in + (size_t)b * M * N;
    cuDoubleComplex* Rb = R_out + (size_t)b * N * N;
    int total = M * N;
    int any_bad = 0;
    for (int e = tid; e < total; e += nthreads) {
        int i = e / N, j = e - i * N;
        cuDoubleComplex z = Ab[e];
        if (!isfinite(z.x) || !isfinite(z.y)) any_bad = 1;
        set_a(i, j, z.x, z.y);
    }
    if (__syncthreads_or(any_bad)) {
        if constexpr (NEED_Q) {
            cuDoubleComplex* Qb = Q_out + (size_t)b * M * N;
            for (int e = tid; e < total; e += nthreads) Qb[e] = make_cuDoubleComplex(NAN, NAN);
        }
        for (int e = tid; e < N * N; e += nthreads) Rb[e] = make_cuDoubleComplex(NAN, NAN);
        return;
    }

    // Zero strict lower triangle of R_out up front (disjoint from upper triangle i <= j written below).
    for (int e = tid; e < N * N; e += nthreads) {
        int i = e / N, j = e - i * N;
        if (i > j) Rb[e] = make_cuDoubleComplex(0.0, 0.0);
    }

    // Exact match to bt._householder_qr: headroom = 2 ** ceil(log2(4 * M)).
    const double headroom = ldexp(1.0, 32 - __clz((unsigned int)(4 * M - 1)));
    const double inv_headroom = 1.0 / headroom;
    const double dmax = 1.7976931348623157e+308;
    const double dtiny = 2.2250738585072014e-308;
    const double inv_dtiny = 1.0 / dtiny; // Exact power of 2 (2^+1022)
    const double limit = dmax / headroom;
    const double half_limit = 0.5 * limit;
    const double small_thr = dtiny * headroom;

    for (int j = 0; j < N; ++j) {
        double lmax = 0.0;
        int has_sub = 0;
        for (int i = j + tid; i < M; i += nthreads) {
            double xr, xi;
            get_a(i, j, xr, xi);
            double mx = fmax(fabs(xr), fabs(xi));
            if (mx > lmax) lmax = mx;
            if (i > j && (xr != 0.0 || xi != 0.0)) has_sub = 1;
        }
        int active_col = __syncthreads_or(has_sub);
        double peak = block_reduce_max(lmax, wbuf, tid, nwarps);

        for (int i = tid; i < j; i += nthreads) {
            double xr, xi;
            get_a(i, j, xr, xi);
            Rb[(size_t)i * N + j] = make_cuDoubleComplex(xr, xi);
        }

        if (!active_col || peak == 0.0) {
            if (tid == 0) {
                double xr, xi;
                get_a(j, j, xr, xi);
                Rb[(size_t)j * N + j] = make_cuDoubleComplex(xr, xi);
                if constexpr (NEED_Q) taus[j] = 0.0;
            }
            if constexpr (NEED_Q) {
                for (int i = j + tid; i < M; i += nthreads) set_a(i, j, 0.0, 0.0);
            }
            __syncthreads();
            continue;
        }

        double pre = (peak < 1e-300) ? 1e300 : 1.0;
        double pk_eff = peak * pre;
        double lsum = 0.0;
        for (int i = j + tid; i < M; i += nthreads) {
            double xr, xi;
            get_a(i, j, xr, xi);
            double sr = (xr * pre) / pk_eff;
            double si = (xi * pre) / pk_eff;
            vr[i] = sr;
            vi[i] = si;
            lsum = fma(sr, sr, fma(si, si, lsum));
        }
        double s2_tot = block_reduce_sum(lsum, wbuf, tid, nwarps);
        double inv_n = fast_rsqrt_f64(s2_tot);
        double norm = s2_tot * inv_n;

        if (tid == 0) {
            double ar = vr[j] * inv_n, ai = vi[j] * inv_n;
            double mod = hypot(ar, ai);
            double pr = (mod > 0.0) ? (ar / mod) : 1.0;
            double pi = (mod > 0.0) ? (ai / mod) : 0.0;
            double tau = 1.0 + mod;
            s_tau = tau;
            s_half = 0.5 * tau;
            if constexpr (NEED_Q) taus[j] = tau;
            Rb[(size_t)j * N + j] = make_cuDoubleComplex((-pr * norm) * peak, (-pi * norm) * peak);
            double vj_r = (ar + pr) / tau, vj_i = (ai + pi) / tau;
            vr[j] = vj_r;
            vi[j] = vj_i;
            if constexpr (NEED_Q) set_a(j, j, vj_r, vj_i);
        }
        __syncthreads();

        double inv_nt = inv_n / s_tau;
        for (int i = j + 1 + tid; i < M; i += nthreads) {
            double xr = vr[i] * inv_nt, xi = vi[i] * inv_nt;
            vr[i] = xr;
            vi[i] = xi;
            if constexpr (NEED_Q) set_a(i, j, xr, xi);
        }
        __syncthreads();

        // Warp-parallel trailing update: independent columns per warp, 0 inner barriers.
        double half = s_half;
        for (int c = j + 1 + warp; c < N; c += nwarps) {
            double c_amp = 0.0, dr = 0.0, di = 0.0;
            for (int i = j + lane; i < M; i += 32) {
                double vr_i = vr[i], vi_i = vi[i];
                if (vr_i != 0.0 || vi_i != 0.0) {
                    double xr, xi;
                    get_a(i, c, xr, xi);
                    double amp = fmax(fabs(xr), fabs(xi));
                    if (amp > c_amp) c_amp = amp;
                    dr = fma(vr_i, xr, fma(vi_i, xi, dr));
                    di = fma(vr_i, xi, fma(-vi_i, xr, di));
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                double oa = __shfl_xor_sync(0xffffffff, c_amp, off);
                if (oa > c_amp) c_amp = oa;
            }
            if (c_amp == 0.0) continue;

            int is_small = 0;
            double sc = 1.0, inv_sc = 1.0;
            if (c_amp >= small_thr && c_amp <= half_limit) {
                // Normal-scale fast path: |v_i| <= 1 so |v_i|*amp <= half_limit < limit,
                // and sc == 1.0 identically; dr/di from Pass 1 are exact and overflow-free.
                for (int off = 16; off > 0; off >>= 1) {
                    dr += __shfl_xor_sync(0xffffffff, dr, off);
                    di += __shfl_xor_sync(0xffffffff, di, off);
                }
            } else {
                is_small = (c_amp < small_thr);
                if (is_small) {
                    sc = dtiny;
                    inv_sc = inv_dtiny;
                } else {
                    double c_lterm = 0.0;
                    for (int i = j + lane; i < M; i += 32) {
                        double vr_i = vr[i], vi_i = vi[i];
                        if (vr_i != 0.0 || vi_i != 0.0) {
                            double xr, xi;
                            get_a(i, c, xr, xi);
                            double lt = sqrt(vr_i * vr_i + vi_i * vi_i) * fmax(fabs(xr), fabs(xi));
                            if (lt > c_lterm) c_lterm = lt;
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        double ol = __shfl_xor_sync(0xffffffff, c_lterm, off);
                        if (ol > c_lterm) c_lterm = ol;
                    }
                    if (c_lterm > limit) {
                        sc = headroom;
                        inv_sc = inv_headroom;
                    }
                }
                dr = 0.0;
                di = 0.0;
                for (int i = j + lane; i < M; i += 32) {
                    double vr_i = vr[i], vi_i = vi[i];
                    if (vr_i != 0.0 || vi_i != 0.0) {
                        double xr, xi;
                        get_a(i, c, xr, xi);
                        double sr = xr * inv_sc, si = xi * inv_sc;
                        dr = fma(vr_i, sr, fma(vi_i, si, dr));
                        di = fma(vr_i, si, fma(-vi_i, sr, di));
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dr += __shfl_xor_sync(0xffffffff, dr, off);
                    di += __shfl_xor_sync(0xffffffff, di, off);
                }
            }

            double dot_r = dr * half;
            double dot_i = di * half;
            for (int i = j + lane; i < M; i += 32) {
                double vr_i = vr[i], vi_i = vi[i];
                if (vr_i != 0.0 || vi_i != 0.0) {
                    double xr, xi;
                    get_a(i, c, xr, xi);
                    double pr = vr_i * dot_r - vi_i * dot_i;
                    double pi = vr_i * dot_i + vi_i * dot_r;
                    if (is_small) {
                        double sr = xr * inv_sc, si = xi * inv_sc;
                        set_a(i, c, ((sr - pr) - pr) * sc, ((si - pi) - pi) * sc);
                    } else {
                        double cr = pr * sc, ci = pi * sc;
                        set_a(i, c, (xr - cr) - cr, (xi - ci) - ci);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (NEED_Q) {
        for (int j = N - 1; j >= 0; --j) {
            double tau = taus[j];
            for (int i = j + tid; i < M; i += nthreads) {
                double xr, xi;
                get_a(i, j, xr, xi);
                vr[i] = xr;
                vi[i] = xi;
            }
            __syncthreads(); // WAR barrier before overwriting column j with e_j
            for (int i = tid; i < M; i += nthreads) {
                set_a(i, j, (i == j) ? 1.0 : 0.0, 0.0);
            }
            __syncthreads();
            if (tau > 0.0) {
                for (int c = j + warp; c < N; c += nwarps) {
                    double dr = 0.0, di = 0.0;
                    for (int i = j + lane; i < M; i += 32) {
                        double vr_i = vr[i], vi_i = vi[i];
                        double qr, qi;
                        get_a(i, c, qr, qi);
                        dr = fma(vr_i, qr, fma(vi_i, qi, dr));
                        di = fma(vr_i, qi, fma(-vi_i, qr, di));
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        dr += __shfl_xor_sync(0xffffffff, dr, off);
                        di += __shfl_xor_sync(0xffffffff, di, off);
                    }
                    double wr = dr * tau, wi = di * tau;
                    for (int i = j + lane; i < M; i += 32) {
                        double vr_i = vr[i], vi_i = vi[i];
                        double qr, qi;
                        get_a(i, c, qr, qi);
                        set_a(i, c, qr - (vr_i * wr - vi_i * wi), qi - (vr_i * wi + vi_i * wr));
                    }
                }
                __syncthreads();
            }
        }
        cuDoubleComplex* Qb = Q_out + (size_t)b * M * N;
        for (int e = tid; e < total; e += nthreads) {
            int i = e / N, j = e - i * N;
            double qr, qi;
            get_a(i, j, qr, qi);
            Qb[e] = make_cuDoubleComplex(qr, qi);
        }
    }
}

struct KernelLimits {
    size_t max_dyn_smem;
    int max_threads;
};

static KernelLimits query_kernel_limits(const void* kernel,
                                        std::atomic<size_t>* cached_smem,
                                        std::atomic<int>* cached_threads) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return {0, 0};
    }
    size_t v = cached_smem[dev].load(std::memory_order_acquire);
    if (v != 0) {
        return {v - 1, cached_threads[dev].load(std::memory_order_relaxed)};
    }

    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin <= 0) {
        cudaGetLastError();
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlock, dev) != cudaSuccess || optin <= 0) {
            cudaGetLastError();
            return {0, 0};
        }
    }
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) {
        cudaGetLastError();
        return {0, 0};
    }
    size_t static_smem = attr.sharedSizeBytes;
    size_t max_dyn = ((size_t)optin > static_smem) ? ((size_t)optin - static_smem) : 0;
    size_t default_dyn = (49152 > static_smem) ? (49152 - static_smem) : 0;
    if (max_dyn > default_dyn) {
        if (cudaFuncSetAttribute(kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)max_dyn) != cudaSuccess) {
            cudaGetLastError();
            max_dyn = default_dyn;
        }
    }
    int max_thr = attr.maxThreadsPerBlock;
    cached_threads[dev].store(max_thr, std::memory_order_relaxed);
    cached_smem[dev].store(max_dyn + 1, std::memory_order_release);
    return {max_dyn, max_thr};
}

template <bool NEED_Q, bool USE_SMEM>
static KernelLimits hh_qr_limits() {
    static std::atomic<size_t> cached_smem[64] = {};
    static std::atomic<int> cached_threads[64] = {};
    return query_kernel_limits((const void*)hh_qr_z128_kernel<NEED_Q, USE_SMEM>, cached_smem, cached_threads);
}

static KernelLimits svd_left64_limits() {
    static std::atomic<size_t> cached_smem[64] = {};
    static std::atomic<int> cached_threads[64] = {};
    return query_kernel_limits((const void*)svd_left64_z128_kernel, cached_smem, cached_threads);
}

extern "C" size_t tnbt_hh_qr_max_dyn_smem(int need_q, int use_smem) {
    if (need_q && use_smem) return hh_qr_limits<true, true>().max_dyn_smem;
    if (!need_q && use_smem) return hh_qr_limits<false, true>().max_dyn_smem;
    if (need_q && !use_smem) return hh_qr_limits<true, false>().max_dyn_smem;
    return hh_qr_limits<false, false>().max_dyn_smem;
}

extern "C" size_t tnbt_svd_left64_max_dyn_smem() {
    return svd_left64_limits().max_dyn_smem;
}

static inline size_t svd_left64_smem_bytes(int64_t M, int64_t N) {
    size_t stride_M = (size_t)(M | 1);
    return (2 * (size_t)M * (size_t)N + 2 * (size_t)M * stride_M) * sizeof(double);
}

static inline size_t hh_qr_smem_bytes(int64_t M, int64_t N, bool need_q, bool use_smem) {
    size_t elems = 2 * (size_t)M + (need_q ? (size_t)N : 0);
    if (use_smem) {
        size_t stride = (size_t)(N | 1);
        elems += 2 * (size_t)M * stride;
    }
    return elems * sizeof(double);
}

static inline int hh_qr_threads(int64_t M, int64_t N, int max_threads) {
    int nwarps = (N > 16) ? 16 : ((N > 4 || M > 128) ? 8 : 4);
    int max_warps = max_threads >> 5;
    if (max_warps < 1) max_warps = 1;
    if (nwarps > max_warps) nwarps = max_warps;
    if (nwarps > 16) nwarps = 16;
    return nwarps * 32;
}

template <bool NEED_Q, bool USE_SMEM>
static ffi::Error LaunchHhQr(cudaStream_t stream,
                             ffi::Buffer<ffi::C128> A,
                             cuDoubleComplex* Q_ptr,
                             cuDoubleComplex* R_ptr,
                             cuDoubleComplex* W_ptr) {
    auto dims = A.dimensions();
    int64_t ndim = dims.size();
    int64_t M = dims[ndim - 2], N = dims[ndim - 1], batch = 1;
    for (int64_t i = 0; i < ndim - 2; ++i) batch *= dims[i];
    if (M < N || N < 0 || M < 0) {
        return ffi::Error::InvalidArgument("hh_qr requires M >= N >= 0.");
    }
    if (batch > 0 && M > 0 && N > 0) {
        KernelLimits lim = hh_qr_limits<NEED_Q, USE_SMEM>();
        size_t smem_bytes = hh_qr_smem_bytes(M, N, NEED_Q, USE_SMEM);
        if (smem_bytes > lim.max_dyn_smem || lim.max_threads < 32) {
            return ffi::Error::InvalidArgument("hh_qr shape exceeds device dynamic shared memory limit.");
        }
        int nthreads = hh_qr_threads(M, N, lim.max_threads);
        hh_qr_z128_kernel<NEED_Q, USE_SMEM><<<(int)batch, nthreads, smem_bytes, stream>>>(
            reinterpret_cast<const cuDoubleComplex*>(A.typed_data()),
            Q_ptr, R_ptr, W_ptr, (int)M, (int)N);
    }
    cudaError_t err = cudaGetLastError();
    return (err != cudaSuccess) ? ffi::Error::Internal(cudaGetErrorString(err)) : ffi::Error::Success();
}

ffi::Error SvdLeftImpl(cudaStream_t stream,
                       ffi::Buffer<ffi::C128> A,
                       ffi::ResultBuffer<ffi::C128> U,
                       ffi::ResultBuffer<ffi::F64> S) {
    auto dims = A.dimensions();
    int64_t ndim = dims.size();
    int64_t M = dims[ndim - 2], N = dims[ndim - 1], batch = 1;
    for (int64_t i = 0; i < ndim - 2; ++i) batch *= dims[i];
    if (M < 0 || N < 0 || M > 64 || N > 64) {
        return ffi::Error::InvalidArgument("svd_left supports 0 <= M, N <= 64.");
    }
    if (batch > 0 && M > 0 && N > 0) {
        int nwarps = (M <= 1) ? 1 : ((int)(M + 1) >> 1);
        if (M <= 32 && N <= 32) {
            svd_left_z128_kernel<<<(int)batch, nwarps * 32, 0, stream>>>(
                reinterpret_cast<const cuDoubleComplex*>(A.typed_data()),
                reinterpret_cast<cuDoubleComplex*>(U->typed_data()),
                S->typed_data(), (int)M, (int)N);
        } else {
            KernelLimits lim = svd_left64_limits();
            size_t smem_bytes = svd_left64_smem_bytes(M, N);
            if (smem_bytes > lim.max_dyn_smem || lim.max_threads < 32) {
                return ffi::Error::InvalidArgument("svd_left shape exceeds device dynamic shared memory limit.");
            }
            int max_warps = lim.max_threads >> 5;
            if (nwarps > max_warps) nwarps = max_warps;
            svd_left64_z128_kernel<<<(int)batch, nwarps * 32, smem_bytes, stream>>>(
                reinterpret_cast<const cuDoubleComplex*>(A.typed_data()),
                reinterpret_cast<cuDoubleComplex*>(U->typed_data()),
                S->typed_data(), (int)M, (int)N);
        }
    }
    cudaError_t err = cudaGetLastError();
    return (err != cudaSuccess) ? ffi::Error::Internal(cudaGetErrorString(err)) : ffi::Error::Success();
}

ffi::Error HhQrImpl(cudaStream_t stream,
                    ffi::Buffer<ffi::C128> A,
                    ffi::ResultBuffer<ffi::C128> Q,
                    ffi::ResultBuffer<ffi::C128> R) {
    return LaunchHhQr<true, true>(
        stream, A,
        reinterpret_cast<cuDoubleComplex*>(Q->typed_data()),
        reinterpret_cast<cuDoubleComplex*>(R->typed_data()),
        nullptr);
}

ffi::Error HhQrRImpl(cudaStream_t stream,
                     ffi::Buffer<ffi::C128> A,
                     ffi::ResultBuffer<ffi::C128> R) {
    return LaunchHhQr<false, true>(
        stream, A,
        nullptr,
        reinterpret_cast<cuDoubleComplex*>(R->typed_data()),
        nullptr);
}

ffi::Error HhQrLargeImpl(cudaStream_t stream,
                         ffi::Buffer<ffi::C128> A,
                         ffi::ResultBuffer<ffi::C128> Q,
                         ffi::ResultBuffer<ffi::C128> R,
                         ffi::ResultBuffer<ffi::C128> W) {
    return LaunchHhQr<true, false>(
        stream, A,
        reinterpret_cast<cuDoubleComplex*>(Q->typed_data()),
        reinterpret_cast<cuDoubleComplex*>(R->typed_data()),
        reinterpret_cast<cuDoubleComplex*>(W->typed_data()));
}

ffi::Error HhQrRLargeImpl(cudaStream_t stream,
                          ffi::Buffer<ffi::C128> A,
                          ffi::ResultBuffer<ffi::C128> R,
                          ffi::ResultBuffer<ffi::C128> W) {
    return LaunchHhQr<false, false>(
        stream, A,
        nullptr,
        reinterpret_cast<cuDoubleComplex*>(R->typed_data()),
        reinterpret_cast<cuDoubleComplex*>(W->typed_data()));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    SvdLeftHandler, SvdLeftImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HhQrHandler, HhQrImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HhQrRHandler, HhQrRImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HhQrLargeHandler, HhQrLargeImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HhQrRLargeHandler, HhQrRLargeImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>()
        .Ret<ffi::Buffer<ffi::C128>>());
