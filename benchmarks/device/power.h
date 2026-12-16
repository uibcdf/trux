// One scalar predicate body for OpenCL C 1.2, CUDA C++ and SYCL.
// Input is validated xyzw and five zero-based site indices.
// 0 requests exact recovery. 1 is negative and 2 is positive.
#ifdef __OPENCL_C_VERSION__
#ifndef TRX_SINGLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#pragma OPENCL FP_CONTRACT OFF
#define TRX_GLOBAL __global
#define TRX_FN static inline
#else
#define TRX_GLOBAL
#ifdef TRX_CUDA
#define TRX_FN static __device__ inline
#else
#define TRX_FN static inline
#endif
#endif

// Mixed precision narrows only after the differences. Single precision
// requires binary32 input with its own reference signs.
#ifdef TRX_SINGLE
#if defined(TRX_NARROW) || defined(TRX_MIXED) || defined(TRX_PROBE) || defined(TRX_SYCL)
#error "single requires a separate replay"
#endif
typedef float TrxInput;
#else
typedef double TrxInput;
#endif

#if defined(TRX_NARROW) || defined(TRX_SINGLE)
typedef float TrxReal;
#else
typedef double TrxReal;
#endif

typedef struct { TrxReal x, y, z; } TrxVec;

TRX_FN TrxVec trx_sub(TRX_GLOBAL const TrxInput *p, TRX_GLOBAL const TrxInput *a) {
    TrxVec r = {(TrxReal)(p[0] - a[0]), (TrxReal)(p[1] - a[1]),
                (TrxReal)(p[2] - a[2])};
    return r;
}

TRX_FN TrxReal trx_dot(TrxVec u, TrxVec v) {
    return u.x * v.x + u.y * v.y + u.z * v.z;
}

TRX_FN TrxVec trx_cross(TrxVec u, TrxVec v) {
    TrxVec r = {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z,
                u.x * v.y - u.y * v.x};
    return r;
}

TRX_FN TrxReal trx_abs(TrxReal x) { return x < 0 ? -x : x; }
TRX_FN TrxReal trx_max(TrxReal x, TrxReal y) { return x > y ? x : y; }
TRX_FN TrxReal trx_span(TrxVec u) {
    return trx_max(trx_max(trx_abs(u.x), trx_abs(u.y)), trx_abs(u.z));
}

// Match the local bound of Filters::power in src/predicates.rs. No
// relaxed math or contraction. The empirical check compares every
// accepted sign to an integer determinant of the original input.
TRX_FN unsigned char trx_power(TRX_GLOBAL const TrxInput *p,
                               TRX_GLOBAL const unsigned int *ids,
                               unsigned int weighted) {
    TRX_GLOBAL const TrxInput *a = p + 4 * ids[0];
    TRX_GLOBAL const TrxInput *b = p + 4 * ids[1];
    TRX_GLOBAL const TrxInput *c = p + 4 * ids[2];
    TRX_GLOBAL const TrxInput *d = p + 4 * ids[3];
    TRX_GLOBAL const TrxInput *q = p + 4 * ids[4];
    TrxVec x = trx_sub(b, a), y = trx_sub(c, a);
    TrxVec z = trx_sub(d, a), v = trx_sub(q, a);
    TrxReal dx = weighted ? (TrxReal)(a[3] - b[3]) : (TrxReal)0;
    TrxReal dy = weighted ? (TrxReal)(a[3] - c[3]) : (TrxReal)0;
    TrxReal dz = weighted ? (TrxReal)(a[3] - d[3]) : (TrxReal)0;
    TrxReal dv = weighted ? (TrxReal)(a[3] - q[3]) : (TrxReal)0;
    TrxReal m = trx_max(trx_max(trx_span(x), trx_span(y)), trx_max(trx_span(z), trx_span(v)));
    TrxReal width = trx_max(trx_max(trx_abs(dx), trx_abs(dy)), trx_max(trx_abs(dz), trx_abs(dv)));
#if defined(TRX_NARROW) || defined(TRX_SINGLE)
    // Experimental filter only. Keep m^5 and the threshold well inside
    // the binary32 exponent range. Fall back for other input scales.
    if (!(m >= 0x1.0p-10f && m <= 0x1.0p10f && width <= 0x1.0p20f)) return 0;
    TrxReal limit = (512.0f * 0x1.0p-23f) * m * m * m * (3.0f * m * m + width);
#else
    TrxReal limit = (512.0 * 0x1.0p-52) * m * m * m * (3.0 * m * m + width);
#endif
    TrxVec yz = trx_cross(y,z);
    TrxVec xv = trx_cross(x,v);
    TrxReal det = (trx_dot(x,yz) * (trx_dot(v,v) + dv)
                 - trx_dot(v,yz) * (trx_dot(x,x) + dx))
                + (trx_dot(y,xv) * (trx_dot(z,z) + dz)
                 - trx_dot(z,xv) * (trx_dot(y,y) + dy));
    if (!(trx_abs(det) > limit)) return 0;
    return det < 0 ? 1 : 2;
}

#if defined(__OPENCL_C_VERSION__) && !defined(TRX_BODY_ONLY)
#if defined(TRX_SINGLE)
#define TRX_ENTRY classify_single
#elif defined(TRX_MIXED)
#define TRX_ENTRY classify_mixed
#elif defined(TRX_NARROW)
#define TRX_ENTRY classify_probe
#else
#define TRX_ENTRY classify
#endif
__kernel void TRX_ENTRY(__global const TrxInput *points, __global const uint *ids,
                        __global uchar *out, uint n, uint weighted) {
    size_t i = get_global_id(0);
    if (i >= n) return;
    __global const uint *query = ids + 5*i;
#ifdef TRX_MIXED
    uchar sign = trx_power32(points, query, weighted);
    if (!sign) sign = trx_power(points, query, weighted);
    out[i] = sign;
#else
    out[i] = trx_power(points, query, weighted);
#endif
}
#endif
