// Optional runtime dynamic loader for LP64 OpenBLAS CBLAS (libopenblas.so.0).
// Compiles with zero OpenBLAS headers and zero link-time -lopenblas dependency,
// keeping DT_NEEDED strictly free of libopenblas.so.
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#include <pthread.h>
#define BML_OPENBLAS_POSIX 1
#else
#define BML_OPENBLAS_POSIX 0
#endif

#define BML_OPENBLAS_OK 0
#define BML_OPENBLAS_UNAVAILABLE (-1)
#define BML_OPENBLAS_INVALID_ARGS (-2)

// Standard Netlib / OpenBLAS CBLAS ABI enum values.
#define BML_CBLAS_ROW_MAJOR 101
#define BML_CBLAS_NO_TRANS 111
#define BML_CBLAS_TRANS 112

static int bml_openblas_env_disabled(void) {
    const char *disable = getenv("BML_OPENBLAS_DISABLE");
    if (!disable) {
        return 0;
    }
    return (
        strcmp(disable, "1") == 0 ||
        strcmp(disable, "true") == 0 ||
        strcmp(disable, "TRUE") == 0
    );
}

static int bml_u64_to_cblas_int(uint64_t v, int *out) {
    if (v > (uint64_t)INT_MAX) {
        *out = 0;
        return 0;
    }
    *out = (int)v;
    return 1;
}

#if BML_OPENBLAS_POSIX

typedef char *(*fn_openblas_get_config_t)(void);

typedef float (*fn_cblas_sdot_t)(int, const float *, int, const float *, int);
typedef double (*fn_cblas_ddot_t)(int, const double *, int, const double *, int);
typedef void (*fn_cblas_saxpy_t)(int, float, const float *, int, float *, int);
typedef void (*fn_cblas_daxpy_t)(int, double, const double *, int, double *, int);
typedef void (*fn_cblas_sscal_t)(int, float, float *, int);
typedef void (*fn_cblas_dscal_t)(int, double, double *, int);
typedef float (*fn_cblas_snrm2_t)(int, const float *, int);
typedef double (*fn_cblas_dnrm2_t)(int, const double *, int);
typedef void (*fn_cblas_sgemv_t)(
    int, int, int, int,
    float, const float *, int,
    const float *, int,
    float, float *, int
);
typedef void (*fn_cblas_dgemv_t)(
    int, int, int, int,
    double, const double *, int,
    const double *, int,
    double, double *, int
);
typedef void (*fn_cblas_sgemm_t)(
    int, int, int,
    int, int, int,
    float, const float *, int,
    const float *, int,
    float, float *, int
);
typedef void (*fn_cblas_dgemm_t)(
    int, int, int,
    int, int, int,
    double, const double *, int,
    const double *, int,
    double, double *, int
);

typedef struct {
    void *lib;
    int probed;
    int available;
    fn_openblas_get_config_t openblas_get_config;
    fn_cblas_sdot_t cblas_sdot;
    fn_cblas_ddot_t cblas_ddot;
    fn_cblas_saxpy_t cblas_saxpy;
    fn_cblas_daxpy_t cblas_daxpy;
    fn_cblas_sscal_t cblas_sscal;
    fn_cblas_dscal_t cblas_dscal;
    fn_cblas_snrm2_t cblas_snrm2;
    fn_cblas_dnrm2_t cblas_dnrm2;
    fn_cblas_sgemv_t cblas_sgemv;
    fn_cblas_dgemv_t cblas_dgemv;
    fn_cblas_sgemm_t cblas_sgemm;
    fn_cblas_dgemm_t cblas_dgemm;
} BmlOpenBlasDriver;

static pthread_mutex_t g_openblas_mutex = PTHREAD_MUTEX_INITIALIZER;
static BmlOpenBlasDriver g_openblas;

static int load_sym_into(void *lib, const char *name, void *out_fn_ptr, size_t fn_ptr_size) {
    void *sym = dlsym(lib, name);
    if (!sym) {
        return 0;
    }
    memcpy(out_fn_ptr, &sym, fn_ptr_size);
    return 1;
}

#define BML_OB_RESOLVE(drv, field, sym_name) \
    load_sym_into((drv)->lib, (sym_name), &(drv)->field, sizeof((drv)->field))

static int resolve_openblas_symbols(BmlOpenBlasDriver *drv) {
    (void)BML_OB_RESOLVE(drv, openblas_get_config, "openblas_get_config");
    if (drv->openblas_get_config) {
        const char *cfg = drv->openblas_get_config();
        if (cfg && strstr(cfg, "USE64BITINT") != NULL) {
            // Reject ILP64 symbol table when binding LP64 32-bit CBLAS ints.
            return 0;
        }
    }
    if (!BML_OB_RESOLVE(drv, cblas_sdot, "cblas_sdot")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_ddot, "cblas_ddot")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_saxpy, "cblas_saxpy")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_daxpy, "cblas_daxpy")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_sscal, "cblas_sscal")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_dscal, "cblas_dscal")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_snrm2, "cblas_snrm2")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_dnrm2, "cblas_dnrm2")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_sgemv, "cblas_sgemv")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_dgemv, "cblas_dgemv")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_sgemm, "cblas_sgemm")) return 0;
    if (!BML_OB_RESOLVE(drv, cblas_dgemm, "cblas_dgemm")) return 0;
    return 1;
}

static const BmlOpenBlasDriver *get_openblas_driver(void) {
    if (bml_openblas_env_disabled()) {
        return NULL;
    }
    pthread_mutex_lock(&g_openblas_mutex);
    if (!g_openblas.probed) {
        g_openblas.probed = 1;
        g_openblas.available = 0;
        const char *candidates[3] = {
            "libopenblas.so.0",
            "libopenblas.so",
            "libopenblas.dylib"
        };
        for (size_t i = 0; i < 3; ++i) {
            void *h = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
            if (!h) {
                continue;
            }
            g_openblas.lib = h;
            if (resolve_openblas_symbols(&g_openblas)) {
                g_openblas.available = 1;
                break;
            }
            dlclose(h);
            memset(&g_openblas, 0, sizeof(g_openblas));
            g_openblas.probed = 1;
        }
    }
    int ok = g_openblas.available;
    pthread_mutex_unlock(&g_openblas_mutex);
    return ok ? &g_openblas : NULL;
}

#endif // BML_OPENBLAS_POSIX

int32_t bml_openblas_is_available(void) {
#if BML_OPENBLAS_POSIX
    return get_openblas_driver() != NULL ? 1 : 0;
#else
    (void)bml_openblas_env_disabled;
    (void)bml_u64_to_cblas_int;
    return 0;
#endif
}

int32_t bml_openblas_probe_path(const char *lib_path) {
#if BML_OPENBLAS_POSIX
    if (bml_openblas_env_disabled() || !lib_path || lib_path[0] == '\0') {
        return 0;
    }
    BmlOpenBlasDriver tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.lib = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
    if (!tmp.lib) {
        return 0;
    }
    int ok = resolve_openblas_symbols(&tmp);
    dlclose(tmp.lib);
    return ok ? 1 : 0;
#else
    (void)lib_path;
    return 0;
#endif
}

int32_t bml_openblas_sdot(
    uint64_t n,
    const float *x,
    uint64_t x_len,
    uint64_t incx,
    const float *y,
    uint64_t y_len,
    uint64_t incy,
    float *out
) {
    if (!out) return BML_OPENBLAS_INVALID_ARGS;
    (void)x_len;
    (void)y_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0, iy = 0;
    if (!bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(incx, &ix) ||
        !bml_u64_to_cblas_int(incy, &iy)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    *out = drv->cblas_sdot(ni, x, ix, y, iy);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)x; (void)incx; (void)y; (void)incy;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_ddot(
    uint64_t n,
    const double *x,
    uint64_t x_len,
    uint64_t incx,
    const double *y,
    uint64_t y_len,
    uint64_t incy,
    double *out
) {
    if (!out) return BML_OPENBLAS_INVALID_ARGS;
    (void)x_len;
    (void)y_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0, iy = 0;
    if (!bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(incx, &ix) ||
        !bml_u64_to_cblas_int(incy, &iy)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    *out = drv->cblas_ddot(ni, x, ix, y, iy);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)x; (void)incx; (void)y; (void)incy;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_saxpy(
    uint64_t n,
    float alpha,
    const float *x,
    uint64_t x_len,
    uint64_t incx,
    float *y,
    uint64_t y_len,
    uint64_t incy
) {
    (void)x_len;
    (void)y_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0, iy = 0;
    if (!bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(incx, &ix) ||
        !bml_u64_to_cblas_int(incy, &iy)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    drv->cblas_saxpy(ni, alpha, x, ix, y, iy);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)alpha; (void)x; (void)incx; (void)y; (void)incy;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_daxpy(
    uint64_t n,
    double alpha,
    const double *x,
    uint64_t x_len,
    uint64_t incx,
    double *y,
    uint64_t y_len,
    uint64_t incy
) {
    (void)x_len;
    (void)y_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0, iy = 0;
    if (!bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(incx, &ix) ||
        !bml_u64_to_cblas_int(incy, &iy)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    drv->cblas_daxpy(ni, alpha, x, ix, y, iy);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)alpha; (void)x; (void)incx; (void)y; (void)incy;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_sscal(
    uint64_t n,
    float alpha,
    float *x,
    uint64_t x_len,
    uint64_t incx
) {
    (void)x_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0;
    if (!bml_u64_to_cblas_int(n, &ni) || !bml_u64_to_cblas_int(incx, &ix)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    drv->cblas_sscal(ni, alpha, x, ix);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)alpha; (void)x; (void)incx;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_dscal(
    uint64_t n,
    double alpha,
    double *x,
    uint64_t x_len,
    uint64_t incx
) {
    (void)x_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0;
    if (!bml_u64_to_cblas_int(n, &ni) || !bml_u64_to_cblas_int(incx, &ix)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    drv->cblas_dscal(ni, alpha, x, ix);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)alpha; (void)x; (void)incx;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_snrm2(
    uint64_t n,
    const float *x,
    uint64_t x_len,
    uint64_t incx,
    float *out
) {
    if (!out) return BML_OPENBLAS_INVALID_ARGS;
    (void)x_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0;
    if (!bml_u64_to_cblas_int(n, &ni) || !bml_u64_to_cblas_int(incx, &ix)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    *out = drv->cblas_snrm2(ni, x, ix);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)x; (void)incx;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_dnrm2(
    uint64_t n,
    const double *x,
    uint64_t x_len,
    uint64_t incx,
    double *out
) {
    if (!out) return BML_OPENBLAS_INVALID_ARGS;
    (void)x_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int ni = 0, ix = 0;
    if (!bml_u64_to_cblas_int(n, &ni) || !bml_u64_to_cblas_int(incx, &ix)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    *out = drv->cblas_dnrm2(ni, x, ix);
    return BML_OPENBLAS_OK;
#else
    (void)n; (void)x; (void)incx;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_sgemv(
    int32_t trans_flag,
    uint64_t m,
    uint64_t n,
    float alpha,
    const float *a,
    uint64_t a_len,
    uint64_t lda,
    const float *x,
    uint64_t x_len,
    uint64_t incx,
    float beta,
    float *y,
    uint64_t y_len,
    uint64_t incy
) {
    (void)a_len;
    (void)x_len;
    (void)y_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int mi = 0, ni = 0, ldai = 0, ix = 0, iy = 0;
    if (!bml_u64_to_cblas_int(m, &mi) ||
        !bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(lda, &ldai) ||
        !bml_u64_to_cblas_int(incx, &ix) ||
        !bml_u64_to_cblas_int(incy, &iy)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    int ctrans = (trans_flag != 0) ? BML_CBLAS_TRANS : BML_CBLAS_NO_TRANS;
    drv->cblas_sgemv(BML_CBLAS_ROW_MAJOR, ctrans, mi, ni, alpha, a, ldai, x, ix, beta, y, iy);
    return BML_OPENBLAS_OK;
#else
    (void)trans_flag; (void)m; (void)n; (void)alpha; (void)a; (void)lda;
    (void)x; (void)incx; (void)beta; (void)y; (void)incy;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_dgemv(
    int32_t trans_flag,
    uint64_t m,
    uint64_t n,
    double alpha,
    const double *a,
    uint64_t a_len,
    uint64_t lda,
    const double *x,
    uint64_t x_len,
    uint64_t incx,
    double beta,
    double *y,
    uint64_t y_len,
    uint64_t incy
) {
    (void)a_len;
    (void)x_len;
    (void)y_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int mi = 0, ni = 0, ldai = 0, ix = 0, iy = 0;
    if (!bml_u64_to_cblas_int(m, &mi) ||
        !bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(lda, &ldai) ||
        !bml_u64_to_cblas_int(incx, &ix) ||
        !bml_u64_to_cblas_int(incy, &iy)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    int ctrans = (trans_flag != 0) ? BML_CBLAS_TRANS : BML_CBLAS_NO_TRANS;
    drv->cblas_dgemv(BML_CBLAS_ROW_MAJOR, ctrans, mi, ni, alpha, a, ldai, x, ix, beta, y, iy);
    return BML_OPENBLAS_OK;
#else
    (void)trans_flag; (void)m; (void)n; (void)alpha; (void)a; (void)lda;
    (void)x; (void)incx; (void)beta; (void)y; (void)incy;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_sgemm(
    int32_t trans_a_flag,
    int32_t trans_b_flag,
    uint64_t m,
    uint64_t n,
    uint64_t k,
    float alpha,
    const float *a,
    uint64_t a_len,
    uint64_t lda,
    const float *b,
    uint64_t b_len,
    uint64_t ldb,
    float beta,
    float *c,
    uint64_t c_len,
    uint64_t ldc
) {
    (void)a_len;
    (void)b_len;
    (void)c_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int mi = 0, ni = 0, ki = 0, ldai = 0, ldbi = 0, ldci = 0;
    if (!bml_u64_to_cblas_int(m, &mi) ||
        !bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(k, &ki) ||
        !bml_u64_to_cblas_int(lda, &ldai) ||
        !bml_u64_to_cblas_int(ldb, &ldbi) ||
        !bml_u64_to_cblas_int(ldc, &ldci)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    int cta = (trans_a_flag != 0) ? BML_CBLAS_TRANS : BML_CBLAS_NO_TRANS;
    int ctb = (trans_b_flag != 0) ? BML_CBLAS_TRANS : BML_CBLAS_NO_TRANS;
    drv->cblas_sgemm(BML_CBLAS_ROW_MAJOR, cta, ctb, mi, ni, ki, alpha, a, ldai, b, ldbi, beta, c, ldci);
    return BML_OPENBLAS_OK;
#else
    (void)trans_a_flag; (void)trans_b_flag; (void)m; (void)n; (void)k;
    (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}

int32_t bml_openblas_dgemm(
    int32_t trans_a_flag,
    int32_t trans_b_flag,
    uint64_t m,
    uint64_t n,
    uint64_t k,
    double alpha,
    const double *a,
    uint64_t a_len,
    uint64_t lda,
    const double *b,
    uint64_t b_len,
    uint64_t ldb,
    double beta,
    double *c,
    uint64_t c_len,
    uint64_t ldc
) {
    (void)a_len;
    (void)b_len;
    (void)c_len;
#if BML_OPENBLAS_POSIX
    const BmlOpenBlasDriver *drv = get_openblas_driver();
    if (!drv) return BML_OPENBLAS_UNAVAILABLE;
    int mi = 0, ni = 0, ki = 0, ldai = 0, ldbi = 0, ldci = 0;
    if (!bml_u64_to_cblas_int(m, &mi) ||
        !bml_u64_to_cblas_int(n, &ni) ||
        !bml_u64_to_cblas_int(k, &ki) ||
        !bml_u64_to_cblas_int(lda, &ldai) ||
        !bml_u64_to_cblas_int(ldb, &ldbi) ||
        !bml_u64_to_cblas_int(ldc, &ldci)) {
        return BML_OPENBLAS_UNAVAILABLE;
    }
    int cta = (trans_a_flag != 0) ? BML_CBLAS_TRANS : BML_CBLAS_NO_TRANS;
    int ctb = (trans_b_flag != 0) ? BML_CBLAS_TRANS : BML_CBLAS_NO_TRANS;
    drv->cblas_dgemm(BML_CBLAS_ROW_MAJOR, cta, ctb, mi, ni, ki, alpha, a, ldai, b, ldbi, beta, c, ldci);
    return BML_OPENBLAS_OK;
#else
    (void)trans_a_flag; (void)trans_b_flag; (void)m; (void)n; (void)k;
    (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc;
    return BML_OPENBLAS_UNAVAILABLE;
#endif
}
