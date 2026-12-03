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
        if (lane < N) {
            cuDoubleComplex z = Ab[i * N + lane];
            Ar[i][lane] = (scale > 0.0) ? ((z.x * pre) / sc_eff) : 0.0;
            Ai[i][lane] = (scale > 0.0) ? ((z.y * pre) / sc_eff) : 0.0;
        }
        if (lane < M) {
            Wr[i][lane] = (i == lane) ? 1.0 : 0.0;
            Wi[i][lane] = 0.0;
        }
    }
    __syncthreads();

    if (scale > 0.0 && M > 1) {
        int M_even = (M + 1) & ~1;
        int ring = M_even - 1;
        // Above complex dot-product roundoff floor (~sqrt(2N)*eps) so converged
        // matrices exit in ~5-7 sweeps rather than chasing FP64 roundoff noise.
        double tol = fmax(2.0, 2.0 * sqrt((double)(2 * N))) * 2.220446049250313e-16;
        double tol2 = tol * tol;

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
                    double apr = (lane < N) ? Ar[p][lane] : 0.0;
                    double api = (lane < N) ? Ai[p][lane] : 0.0;
                    double aqr = (lane < N) ? Ar[q][lane] : 0.0;
                    double aqi = (lane < N) ? Ai[q][lane] : 0.0;

                    double ps = fmax(fmax(fabs(apr), fabs(api)), fmax(fabs(aqr), fabs(aqi)));
                    for (int off = 16; off > 0; off >>= 1) {
                        double o = __shfl_xor_sync(0xffffffff, ps, off);
                        if (o > ps) ps = o;
                    }
                    if (ps > 0.0) {
                        double pre_pq = (ps < 1e-300) ? 1e300 : 1.0;
                        double inv_ps = 1.0 / (ps * pre_pq);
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

                            if (lane < N) {
                                Ar[p][lane] = fma(c, apr, fma(sr, aqr, -si * aqi));
                                Ai[p][lane] = fma(c, api, fma(sr, aqi,  si * aqr));
                                Ar[q][lane] = fma(c, aqr, -fma(sr, apr,  si * api));
                                Ai[q][lane] = fma(c, aqi, -fma(sr, api, -si * apr));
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
        double rm = fmax(fabs(xr), fabs(xi));
        for (int off = 16; off > 0; off >>= 1) {
            double o = __shfl_xor_sync(0xffffffff, rm, off);
            if (o > rm) rm = o;
        }
        double nrm = 0.0;
        if (rm > 0.0) {
            double p2 = (rm < 1e-300) ? 1e300 : 1.0;
            double rme = rm * p2;
            double sr = (xr * p2) / rme, si = (xi * p2) / rme;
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
// 2. Scale-safe 128-thread SMEM Householder QR (C128, M<=256, N<=8, M>=N)
//    Templated NEED_Q=true (Q, R) and NEED_Q=false (R-only, skips Q accumulation)
// ============================================================================
__device__ inline double block_reduce_max(double val, double* warp_buf, int tid) {
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_down_sync(0xffffffff, val, off);
        if (o > val) val = o;
    }
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    double mx = warp_buf[0];
    for (int w = 1; w < 4; ++w) if (warp_buf[w] > mx) mx = warp_buf[w];
    __syncthreads();
    return mx;
}

__device__ inline double block_reduce_sum(double val, double* warp_buf, int tid) {
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffff, val, off);
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    double s = warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3];
    __syncthreads();
    return s;
}

template <bool NEED_Q>
__global__ void hh_qr_z128_kernel(
    const cuDoubleComplex* __restrict__ A_in,
    cuDoubleComplex* __restrict__ Q_out,
    cuDoubleComplex* __restrict__ R_out,
    int M, int N)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ double Ar[256][9];
    __shared__ double Ai[256][9];
    __shared__ double Rr[8][9];
    __shared__ double Ri[8][9];
    __shared__ double vr[256];
    __shared__ double vi[256];
    __shared__ double taus[8];
    __shared__ double wbuf[4];

    const cuDoubleComplex* Ab = A_in + (size_t)b * M * N;
    int total = M * N;
    int any_bad = 0;
    for (int e = tid; e < total; e += 128) {
        int i = e / N, j = e - i * N;
        cuDoubleComplex z = Ab[e];
        if (!isfinite(z.x) || !isfinite(z.y)) any_bad = 1;
        Ar[i][j] = z.x; Ai[i][j] = z.y;
    }
    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        Rr[r][c] = 0.0; Ri[r][c] = 0.0;
    }
    if (__syncthreads_or(any_bad)) {
        if constexpr (NEED_Q) {
            cuDoubleComplex* Qb = Q_out + (size_t)b * M * N;
            for (int e = tid; e < total; e += 128) Qb[e] = make_cuDoubleComplex(NAN, NAN);
        }
        cuDoubleComplex* Rb = R_out + (size_t)b * N * N;
        for (int e = tid; e < N * N; e += 128) Rb[e] = make_cuDoubleComplex(NAN, NAN);
        return;
    }

    const double headroom = 1024.0;
    const double dmax = 1.7976931348623157e+308;
    const double dtiny = 2.2250738585072014e-308;
    const double limit = dmax / headroom;
    const double small_thr = dtiny * headroom;

    for (int j = 0; j < N; ++j) {
        double lmax = 0.0;
        int has_sub = 0;
        for (int i = j + tid; i < M; i += 128) {
            double xr = Ar[i][j], xi = Ai[i][j];
            double mx = fmax(fabs(xr), fabs(xi));
            if (mx > lmax) lmax = mx;
            if (i > j && (xr != 0.0 || xi != 0.0)) has_sub = 1;
        }
        int active_col = __syncthreads_or(has_sub);
        double peak = block_reduce_max(lmax, wbuf, tid);
        if (tid < j) { Rr[tid][j] = Ar[tid][j]; Ri[tid][j] = Ai[tid][j]; }
        if (!active_col || peak == 0.0) {
            if (tid == 0) { Rr[j][j] = Ar[j][j]; Ri[j][j] = Ai[j][j]; taus[j] = 0.0; }
            if constexpr (NEED_Q) {
                for (int i = j + tid; i < M; i += 128) { Ar[i][j] = 0.0; Ai[i][j] = 0.0; }
            }
            __syncthreads();
            continue;
        }
        double pre = (peak < 1e-300) ? 1e300 : 1.0;
        double pk_eff = peak * pre;
        double lsum = 0.0;
        for (int i = j + tid; i < M; i += 128) {
            double sr = (Ar[i][j] * pre) / pk_eff, si = (Ai[i][j] * pre) / pk_eff;
            vr[i] = sr; vi[i] = si;
            lsum = fma(sr, sr, fma(si, si, lsum));
        }
        double s2_tot = block_reduce_sum(lsum, wbuf, tid);
        double inv_n = fast_rsqrt_f64(s2_tot);
        double norm = s2_tot * inv_n;
        __shared__ double s_tau, s_half;
        if (tid == 0) {
            double ar = vr[j] * inv_n, ai = vi[j] * inv_n;
            double mod = hypot(ar, ai);
            double pr = (mod > 0.0) ? (ar / mod) : 1.0;
            double pi = (mod > 0.0) ? (ai / mod) : 0.0;
            double tau = 1.0 + mod;
            s_tau = tau; s_half = 0.5 * tau; taus[j] = tau;
            Rr[j][j] = (-pr * norm) * peak; Ri[j][j] = (-pi * norm) * peak;
            vr[j] = (ar + pr) / tau; vi[j] = (ai + pi) / tau;
            if constexpr (NEED_Q) { Ar[j][j] = vr[j]; Ai[j][j] = vi[j]; }
        }
        __syncthreads();
        double inv_nt = inv_n / s_tau;
        for (int i = j + 1 + tid; i < M; i += 128) {
            double xr = vr[i] * inv_nt, xi = vi[i] * inv_nt;
            vr[i] = xr; vi[i] = xi;
            if constexpr (NEED_Q) { Ar[i][j] = xr; Ai[i][j] = xi; }
        }
        __syncthreads();
        double half = s_half;
        for (int c = j + 1; c < N; ++c) {
            double c_amp = 0.0, c_lterm = 0.0;
            for (int i = j + tid; i < M; i += 128) {
                double vr_i = vr[i], vi_i = vi[i];
                if (vr_i != 0.0 || vi_i != 0.0) {
                    double amp = fmax(fabs(Ar[i][c]), fabs(Ai[i][c]));
                    if (amp > c_amp) c_amp = amp;
                    double lt = sqrt(vr_i * vr_i + vi_i * vi_i) * amp;
                    if (lt > c_lterm) c_lterm = lt;
                }
            }
            double max_amp = block_reduce_max(c_amp, wbuf, tid);
            double max_lt  = block_reduce_max(c_lterm, wbuf, tid);
            int is_small = (max_amp < small_thr);
            double sc = is_small ? dtiny : ((max_lt > limit) ? headroom : 1.0);
            double dr = 0.0, di = 0.0;
            for (int i = j + tid; i < M; i += 128) {
                double vr_i = vr[i], vi_i = vi[i];
                if (vr_i != 0.0 || vi_i != 0.0) {
                    double sr = Ar[i][c] / sc, si = Ai[i][c] / sc;
                    dr = fma(vr_i, sr, fma(vi_i, si, dr));
                    di = fma(vr_i, si, fma(-vi_i, sr, di));
                }
            }
            double dot_r = block_reduce_sum(dr, wbuf, tid) * half;
            double dot_i = block_reduce_sum(di, wbuf, tid) * half;
            for (int i = j + tid; i < M; i += 128) {
                double vr_i = vr[i], vi_i = vi[i];
                if (vr_i != 0.0 || vi_i != 0.0) {
                    double pr = vr_i * dot_r - vi_i * dot_i;
                    double pi = vr_i * dot_i + vi_i * dot_r;
                    if (is_small) {
                        double sr = Ar[i][c] / sc, si = Ai[i][c] / sc;
                        Ar[i][c] = ((sr - pr) - pr) * sc; Ai[i][c] = ((si - pi) - pi) * sc;
                    } else {
                        double cr = pr * sc, ci = pi * sc;
                        Ar[i][c] = (Ar[i][c] - cr) - cr; Ai[i][c] = (Ai[i][c] - ci) - ci;
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (NEED_Q) {
        for (int j = N - 1; j >= 0; --j) {
            double tau = taus[j];
            for (int i = j + tid; i < M; i += 128) { vr[i] = Ar[i][j]; vi[i] = Ai[i][j]; }
            __syncthreads();
            for (int i = tid; i < M; i += 128) { Ar[i][j] = (i == j) ? 1.0 : 0.0; Ai[i][j] = 0.0; }
            __syncthreads();
            if (tau > 0.0) {
                for (int c = j; c < N; ++c) {
                    double dr = 0.0, di = 0.0;
                    for (int i = j + tid; i < M; i += 128) {
                        double vr_i = vr[i], vi_i = vi[i];
                        double qr = Ar[i][c], qi = Ai[i][c];
                        dr = fma(vr_i, qr, fma(vi_i, qi, dr));
                        di = fma(vr_i, qi, fma(-vi_i, qr, di));
                    }
                    double wr = block_reduce_sum(dr, wbuf, tid) * tau;
                    double wi = block_reduce_sum(di, wbuf, tid) * tau;
                    for (int i = j + tid; i < M; i += 128) {
                        double vr_i = vr[i], vi_i = vi[i];
                        Ar[i][c] -= (vr_i * wr - vi_i * wi);
                        Ai[i][c] -= (vr_i * wi + vi_i * wr);
                    }
                    __syncthreads();
                }
            }
        }
        cuDoubleComplex* Qb = Q_out + (size_t)b * M * N;
        for (int e = tid; e < total; e += 128) {
            int i = e / N, j = e - i * N;
            Qb[e] = make_cuDoubleComplex(Ar[i][j], Ai[i][j]);
        }
    }

    cuDoubleComplex* Rb = R_out + (size_t)b * N * N;
    for (int e = tid; e < N * N; e += 128) {
        int i = e / N, j = e - i * N;
        Rb[e] = (i <= j) ? make_cuDoubleComplex(Rr[i][j], Ri[i][j]) : make_cuDoubleComplex(0.0, 0.0);
    }
}

ffi::Error SvdLeftImpl(cudaStream_t stream,
                       ffi::Buffer<ffi::C128> A,
                       ffi::ResultBuffer<ffi::C128> U,
                       ffi::ResultBuffer<ffi::F64> S) {
    auto dims = A.dimensions();
    int64_t ndim = dims.size();
    int64_t M = dims[ndim - 2], N = dims[ndim - 1], batch = 1;
    for (int64_t i = 0; i < ndim - 2; ++i) batch *= dims[i];
    if (batch > 0 && M > 0 && N > 0) {
        int nwarps = (M <= 1) ? 1 : ((int)(M + 1) >> 1);
        svd_left_z128_kernel<<<(int)batch, nwarps * 32, 0, stream>>>(
            reinterpret_cast<const cuDoubleComplex*>(A.typed_data()),
            reinterpret_cast<cuDoubleComplex*>(U->typed_data()),
            S->typed_data(), (int)M, (int)N);
    }
    cudaError_t err = cudaGetLastError();
    return (err != cudaSuccess) ? ffi::Error::Internal(cudaGetErrorString(err)) : ffi::Error::Success();
}

ffi::Error HhQrImpl(cudaStream_t stream,
                    ffi::Buffer<ffi::C128> A,
                    ffi::ResultBuffer<ffi::C128> Q,
                    ffi::ResultBuffer<ffi::C128> R) {
    auto dims = A.dimensions();
    int64_t ndim = dims.size();
    int64_t M = dims[ndim - 2], N = dims[ndim - 1], batch = 1;
    for (int64_t i = 0; i < ndim - 2; ++i) batch *= dims[i];
    if (batch > 0 && M > 0 && N > 0) {
        hh_qr_z128_kernel<true><<<(int)batch, 128, 0, stream>>>(
            reinterpret_cast<const cuDoubleComplex*>(A.typed_data()),
            reinterpret_cast<cuDoubleComplex*>(Q->typed_data()),
            reinterpret_cast<cuDoubleComplex*>(R->typed_data()),
            (int)M, (int)N);
    }
    cudaError_t err = cudaGetLastError();
    return (err != cudaSuccess) ? ffi::Error::Internal(cudaGetErrorString(err)) : ffi::Error::Success();
}

ffi::Error HhQrRImpl(cudaStream_t stream,
                     ffi::Buffer<ffi::C128> A,
                     ffi::ResultBuffer<ffi::C128> R) {
    auto dims = A.dimensions();
    int64_t ndim = dims.size();
    int64_t M = dims[ndim - 2], N = dims[ndim - 1], batch = 1;
    for (int64_t i = 0; i < ndim - 2; ++i) batch *= dims[i];
    if (batch > 0 && M > 0 && N > 0) {
        hh_qr_z128_kernel<false><<<(int)batch, 128, 0, stream>>>(
            reinterpret_cast<const cuDoubleComplex*>(A.typed_data()),
            nullptr,
            reinterpret_cast<cuDoubleComplex*>(R->typed_data()),
            (int)M, (int)N);
    }
    cudaError_t err = cudaGetLastError();
    return (err != cudaSuccess) ? ffi::Error::Internal(cudaGetErrorString(err)) : ffi::Error::Success();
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
