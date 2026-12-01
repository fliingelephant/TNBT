#define _GNU_SOURCE
#include <dlfcn.h>
#include <mkl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Leading dense-kernel FLOP estimates, in real arithmetic operations:
 *   real GEMM:    2 * m * n * k      | complex GEMM:    8 * m * n * k
 *   real GEMV:    2 * m * n          | complex GEMV:    8 * m * n
 *   real TRSM:    m^2 * n (L)        | complex TRSM:    4 * m^2 * n (L)
 *   real SVD:     6*hi*lo^2 + 20*lo^3| complex SVD:     4 * real
 *   real packed QR: 2*hi*lo^2 - 2/3*lo^3; forming explicit Q is billed separately
 *   real LU:      hi*lo^2 - lo^3/3   | complex LU:      4 * real
 *   real EIGH:    9 * n^3            | complex EIGH:    4 * real
 */

static _Atomic uint64_t g_gemm_flops = 0;
static _Atomic uint64_t g_gemv_flops = 0;
static _Atomic uint64_t g_trsm_flops = 0;
static _Atomic uint64_t g_svd_flops  = 0;
static _Atomic uint64_t g_qr_flops   = 0;
static _Atomic uint64_t g_lu_flops   = 0;
static _Atomic uint64_t g_eig_flops  = 0;
static _Atomic uint64_t g_n_gemm = 0;
static _Atomic uint64_t g_n_svd  = 0;
static _Atomic uint64_t g_n_qr   = 0;

static inline void add_u64(_Atomic uint64_t *dst, double val) {
    if (val > 0.0) {
        atomic_fetch_add_explicit(dst, (uint64_t)(val + 0.5), memory_order_relaxed);
    }
}

static double qr_factor_work(lapack_int m, lapack_int n) {
    double k = m < n ? m : n;
    return 2.0 * m * n * k - (2.0 / 3.0) * k * k * k;
}

/* Form the leading n columns of Q from k reflectors in an m-by-n panel. */
static double qr_frame_work(double m, double n, double k) {
    return 4.0 * k * (m * n - 0.5 * (m + n) * k + k * k / 3.0);
}

void zgemm_direct(const char *transa, const char *transb,
                  const MKL_INT *m, const MKL_INT *n, const MKL_INT *k,
                  const MKL_Complex16 *alpha, const MKL_Complex16 *a, const MKL_INT *lda,
                  const MKL_Complex16 *b, const MKL_INT *ldb,
                  const MKL_Complex16 *beta, MKL_Complex16 *c, const MKL_INT *ldc,
                  const MKL_INT *flag) {
    typedef void (*fn_t)(const char*, const char*, const MKL_INT*, const MKL_INT*, const MKL_INT*,
                         const MKL_Complex16*, const MKL_Complex16*, const MKL_INT*,
                         const MKL_Complex16*, const MKL_INT*,
                         const MKL_Complex16*, MKL_Complex16*, const MKL_INT*, const MKL_INT*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "zgemm_direct");
    add_u64(&g_gemm_flops, 8.0 * (double)(*m) * (double)(*n) * (double)(*k));
    atomic_fetch_add_explicit(&g_n_gemm, 1, memory_order_relaxed);
    real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, flag);
}

void dgemm_direct(const char *transa, const char *transb,
                  const MKL_INT *m, const MKL_INT *n, const MKL_INT *k,
                  const double *alpha, const double *a, const MKL_INT *lda,
                  const double *b, const MKL_INT *ldb,
                  const double *beta, double *c, const MKL_INT *ldc,
                  const MKL_INT *flag) {
    typedef void (*fn_t)(const char*, const char*, const MKL_INT*, const MKL_INT*, const MKL_INT*,
                         const double*, const double*, const MKL_INT*,
                         const double*, const MKL_INT*,
                         const double*, double*, const MKL_INT*, const MKL_INT*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "dgemm_direct");
    add_u64(&g_gemm_flops, 2.0 * (double)(*m) * (double)(*n) * (double)(*k));
    atomic_fetch_add_explicit(&g_n_gemm, 1, memory_order_relaxed);
    real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, flag);
}

void zgemv(const char *trans, const MKL_INT *m, const MKL_INT *n,
           const MKL_Complex16 *alpha, const MKL_Complex16 *a, const MKL_INT *lda,
           const MKL_Complex16 *x, const MKL_INT *incx,
           const MKL_Complex16 *beta, MKL_Complex16 *y, const MKL_INT *incy) {
    typedef void (*fn_t)(const char*, const MKL_INT*, const MKL_INT*,
                         const MKL_Complex16*, const MKL_Complex16*, const MKL_INT*,
                         const MKL_Complex16*, const MKL_INT*,
                         const MKL_Complex16*, MKL_Complex16*, const MKL_INT*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "zgemv");
    add_u64(&g_gemv_flops, 8.0 * (double)(*m) * (double)(*n));
    real_fn(trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
}

void dgemv(const char *trans, const MKL_INT *m, const MKL_INT *n,
           const double *alpha, const double *a, const MKL_INT *lda,
           const double *x, const MKL_INT *incx,
           const double *beta, double *y, const MKL_INT *incy) {
    typedef void (*fn_t)(const char*, const MKL_INT*, const MKL_INT*,
                         const double*, const double*, const MKL_INT*,
                         const double*, const MKL_INT*,
                         const double*, double*, const MKL_INT*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "dgemv");
    add_u64(&g_gemv_flops, 2.0 * (double)(*m) * (double)(*n));
    real_fn(trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
}

void ztrsm_direct(const char *side, const char *uplo, const char *transa, const char *diag,
                  const MKL_INT *m, const MKL_INT *n, const MKL_Complex16 *alpha,
                  const MKL_Complex16 *a, const MKL_INT *lda,
                  MKL_Complex16 *b, const MKL_INT *ldb, const MKL_INT *flag) {
    typedef void (*fn_t)(const char*, const char*, const char*, const char*,
                         const MKL_INT*, const MKL_INT*, const MKL_Complex16*,
                         const MKL_Complex16*, const MKL_INT*,
                         MKL_Complex16*, const MKL_INT*, const MKL_INT*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "ztrsm_direct");
    double md = (double)(*m), nd = (double)(*n);
    double fl = (*side == 'L' || *side == 'l') ? (4.0 * md * md * nd) : (4.0 * md * nd * nd);
    add_u64(&g_trsm_flops, fl);
    real_fn(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb, flag);
}

void dtrsm_direct(const char *side, const char *uplo, const char *transa, const char *diag,
                  const MKL_INT *m, const MKL_INT *n, const double *alpha,
                  const double *a, const MKL_INT *lda,
                  double *b, const MKL_INT *ldb, const MKL_INT *flag) {
    typedef void (*fn_t)(const char*, const char*, const char*, const char*,
                         const MKL_INT*, const MKL_INT*, const double*,
                         const double*, const MKL_INT*,
                         double*, const MKL_INT*, const MKL_INT*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "dtrsm_direct");
    double md = (double)(*m), nd = (double)(*n);
    double fl = (*side == 'L' || *side == 'l') ? (md * md * nd) : (md * nd * nd);
    add_u64(&g_trsm_flops, fl);
    real_fn(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb, flag);
}

lapack_int LAPACKE_zgesvd(int layout, char jobu, char jobvt, lapack_int m, lapack_int n,
                          lapack_complex_double *a, lapack_int lda, double *s,
                          lapack_complex_double *u, lapack_int ldu,
                          lapack_complex_double *vt, lapack_int ldvt, double *superb) {
    typedef lapack_int (*fn_t)(int, char, char, lapack_int, lapack_int,
                               lapack_complex_double*, lapack_int, double*,
                               lapack_complex_double*, lapack_int,
                               lapack_complex_double*, lapack_int, double*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_zgesvd");
    double hi = (double)(m > n ? m : n), lo = (double)(m < n ? m : n);
    add_u64(&g_svd_flops, 4.0 * (6.0 * hi * lo * lo + 20.0 * lo * lo * lo));
    atomic_fetch_add_explicit(&g_n_svd, 1, memory_order_relaxed);
    return real_fn(layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
}

lapack_int LAPACKE_dgesvd(int layout, char jobu, char jobvt, lapack_int m, lapack_int n,
                          double *a, lapack_int lda, double *s,
                          double *u, lapack_int ldu, double *vt, lapack_int ldvt, double *superb) {
    typedef lapack_int (*fn_t)(int, char, char, lapack_int, lapack_int,
                               double*, lapack_int, double*, double*, lapack_int,
                               double*, lapack_int, double*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_dgesvd");
    double hi = (double)(m > n ? m : n), lo = (double)(m < n ? m : n);
    add_u64(&g_svd_flops, 6.0 * hi * lo * lo + 20.0 * lo * lo * lo);
    atomic_fetch_add_explicit(&g_n_svd, 1, memory_order_relaxed);
    return real_fn(layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
}

lapack_int LAPACKE_zgeqp3(int layout, lapack_int m, lapack_int n,
                          lapack_complex_double *a, lapack_int lda,
                          lapack_int *jpvt, lapack_complex_double *tau) {
    typedef lapack_int (*fn_t)(int, lapack_int, lapack_int, lapack_complex_double*, lapack_int,
                               lapack_int*, lapack_complex_double*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_zgeqp3");
    add_u64(&g_qr_flops, 4.0 * qr_factor_work(m, n));
    atomic_fetch_add_explicit(&g_n_qr, 1, memory_order_relaxed);
    return real_fn(layout, m, n, a, lda, jpvt, tau);
}

lapack_int LAPACKE_dgeqp3(int layout, lapack_int m, lapack_int n,
                          double *a, lapack_int lda, lapack_int *jpvt, double *tau) {
    typedef lapack_int (*fn_t)(int, lapack_int, lapack_int, double*, lapack_int, lapack_int*, double*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_dgeqp3");
    add_u64(&g_qr_flops, qr_factor_work(m, n));
    atomic_fetch_add_explicit(&g_n_qr, 1, memory_order_relaxed);
    return real_fn(layout, m, n, a, lda, jpvt, tau);
}

lapack_int LAPACKE_zgeqrf(int layout, lapack_int m, lapack_int n,
                          lapack_complex_double *a, lapack_int lda, lapack_complex_double *tau) {
    typedef lapack_int (*fn_t)(int, lapack_int, lapack_int, lapack_complex_double*, lapack_int,
                               lapack_complex_double*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_zgeqrf");
    add_u64(&g_qr_flops, 4.0 * qr_factor_work(m, n));
    atomic_fetch_add_explicit(&g_n_qr, 1, memory_order_relaxed);
    return real_fn(layout, m, n, a, lda, tau);
}

lapack_int LAPACKE_dgeqrf(int layout, lapack_int m, lapack_int n, double *a, lapack_int lda, double *tau) {
    static __typeof__(&LAPACKE_dgeqrf) real_fn;
    if (!real_fn) real_fn = dlsym(RTLD_NEXT, "LAPACKE_dgeqrf");
    add_u64(&g_qr_flops, qr_factor_work(m, n));
    atomic_fetch_add_explicit(&g_n_qr, 1, memory_order_relaxed);
    return real_fn(layout, m, n, a, lda, tau);
}

lapack_int LAPACKE_zungqr(int layout, lapack_int m, lapack_int n, lapack_int k,
                          lapack_complex_double *a, lapack_int lda, const lapack_complex_double *tau) {
    static __typeof__(&LAPACKE_zungqr) real_fn;
    if (!real_fn) real_fn = dlsym(RTLD_NEXT, "LAPACKE_zungqr");
    add_u64(&g_qr_flops, 4.0 * qr_frame_work(m, n, k));
    atomic_fetch_add_explicit(&g_n_qr, 1, memory_order_relaxed);
    return real_fn(layout, m, n, k, a, lda, tau);
}

lapack_int LAPACKE_dorgqr(int layout, lapack_int m, lapack_int n, lapack_int k,
                          double *a, lapack_int lda, const double *tau) {
    static __typeof__(&LAPACKE_dorgqr) real_fn;
    if (!real_fn) real_fn = dlsym(RTLD_NEXT, "LAPACKE_dorgqr");
    add_u64(&g_qr_flops, qr_frame_work(m, n, k));
    atomic_fetch_add_explicit(&g_n_qr, 1, memory_order_relaxed);
    return real_fn(layout, m, n, k, a, lda, tau);
}

lapack_int LAPACKE_zgetrf(int layout, lapack_int m, lapack_int n,
                          lapack_complex_double *a, lapack_int lda, lapack_int *ipiv) {
    typedef lapack_int (*fn_t)(int, lapack_int, lapack_int, lapack_complex_double*, lapack_int, lapack_int*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_zgetrf");
    double hi = (double)(m > n ? m : n), lo = (double)(m < n ? m : n);
    add_u64(&g_lu_flops, 4.0 * (hi * lo * lo - (1.0 / 3.0) * lo * lo * lo));
    return real_fn(layout, m, n, a, lda, ipiv);
}

lapack_int LAPACKE_dgetrf(int layout, lapack_int m, lapack_int n,
                          double *a, lapack_int lda, lapack_int *ipiv) {
    typedef lapack_int (*fn_t)(int, lapack_int, lapack_int, double*, lapack_int, lapack_int*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_dgetrf");
    double hi = (double)(m > n ? m : n), lo = (double)(m < n ? m : n);
    add_u64(&g_lu_flops, hi * lo * lo - (1.0 / 3.0) * lo * lo * lo);
    return real_fn(layout, m, n, a, lda, ipiv);
}

lapack_int LAPACKE_zheev(int layout, char jobz, char uplo, lapack_int n,
                         lapack_complex_double *a, lapack_int lda, double *w) {
    typedef lapack_int (*fn_t)(int, char, char, lapack_int, lapack_complex_double*, lapack_int, double*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "LAPACKE_zheev");
    double nd = (double)n;
    add_u64(&g_eig_flops, 4.0 * 9.0 * nd * nd * nd);
    return real_fn(layout, jobz, uplo, n, a, lda, w);
}

__attribute__((destructor))
static void ace_flops_dump(void) {
    uint64_t gemm = atomic_load(&g_gemm_flops);
    uint64_t gemv = atomic_load(&g_gemv_flops);
    uint64_t trsm = atomic_load(&g_trsm_flops);
    uint64_t svd  = atomic_load(&g_svd_flops);
    uint64_t qr   = atomic_load(&g_qr_flops);
    uint64_t lu   = atomic_load(&g_lu_flops);
    uint64_t eig  = atomic_load(&g_eig_flops);
    uint64_t tot  = gemm + gemv + trsm + svd + qr + lu + eig;
    if (tot == 0) return;
    const char *path = getenv("ACE_FLOP_JSON");
    FILE *fp = (path && path[0]) ? fopen(path, "w") : stderr;
    if (!fp) fp = stderr;
    fprintf(fp,
            "{\"total_flops\": %llu, \"gemm_flops\": %llu, \"gemv_flops\": %llu, "
            "\"trsm_flops\": %llu, \"svd_flops\": %llu, \"qr_flops\": %llu, "
            "\"lu_flops\": %llu, \"eig_flops\": %llu, "
            "\"n_gemm\": %llu, \"n_svd\": %llu, \"n_qr\": %llu}\n",
            (unsigned long long)tot, (unsigned long long)gemm, (unsigned long long)gemv,
            (unsigned long long)trsm, (unsigned long long)svd, (unsigned long long)qr,
            (unsigned long long)lu, (unsigned long long)eig,
            (unsigned long long)atomic_load(&g_n_gemm),
            (unsigned long long)atomic_load(&g_n_svd),
            (unsigned long long)atomic_load(&g_n_qr));
    if (fp != stderr) fclose(fp);
}
