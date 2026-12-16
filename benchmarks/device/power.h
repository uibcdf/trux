// One scalar predicate body for OpenCL C 1.2, CUDA C++ and SYCL.
// Input is validated binary64 xyzw and five zero-based site indices.
// 0 requests exact recovery. 1 is negative and 2 is positive.
#ifdef __OPENCL_C_VERSION__
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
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

typedef struct { double x, y, z; } TrxVec;

TRX_FN TrxVec trx_sub(TRX_GLOBAL const double *p, TRX_GLOBAL const double *a) {
    TrxVec r = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    return r;
}

TRX_FN double trx_dot(TrxVec u, TrxVec v) {
    return u.x * v.x + u.y * v.y + u.z * v.z;
}

TRX_FN TrxVec trx_cross(TrxVec u, TrxVec v) {
    TrxVec r = {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z,
                u.x * v.y - u.y * v.x};
    return r;
}

TRX_FN double trx_abs(double x) { return x < 0 ? -x : x; }
TRX_FN double trx_max(double x, double y) { return x > y ? x : y; }
TRX_FN double trx_span(TrxVec u) {
    return trx_max(trx_max(trx_abs(u.x), trx_abs(u.y)), trx_abs(u.z));
}

// Match the local bound of Filters::power in src/predicates.rs. No
// relaxed math or contraction. The empirical check compares every
// accepted sign to an integer determinant of the original input.
TRX_FN unsigned char trx_power(TRX_GLOBAL const double *p,
                               TRX_GLOBAL const unsigned int *ids,
                               unsigned int weighted) {
    TRX_GLOBAL const double *a = p + 4 * ids[0];
    TRX_GLOBAL const double *b = p + 4 * ids[1];
    TRX_GLOBAL const double *c = p + 4 * ids[2];
    TRX_GLOBAL const double *d = p + 4 * ids[3];
    TRX_GLOBAL const double *q = p + 4 * ids[4];
    TrxVec x = trx_sub(b, a), y = trx_sub(c, a);
    TrxVec z = trx_sub(d, a), v = trx_sub(q, a);
    double dx = weighted ? a[3] - b[3] : 0.0;
    double dy = weighted ? a[3] - c[3] : 0.0;
    double dz = weighted ? a[3] - d[3] : 0.0;
    double dv = weighted ? a[3] - q[3] : 0.0;
    TrxVec yz = trx_cross(y,z);
    double det = trx_dot(x,yz) * (trx_dot(v,v) + dv)
               - trx_dot(v,yz) * (trx_dot(x,x) + dx)
               - trx_dot(v,trx_cross(z,x)) * (trx_dot(y,y) + dy)
               - trx_dot(v,trx_cross(x,y)) * (trx_dot(z,z) + dz);
    double m = trx_max(trx_max(trx_span(x), trx_span(y)), trx_max(trx_span(z), trx_span(v)));
    double width = trx_max(trx_max(trx_abs(dx), trx_abs(dy)), trx_max(trx_abs(dz), trx_abs(dv)));
    double limit = (512.0 * 0x1.0p-52) * m * m * m * (3.0 * m * m + width);
    if (!(trx_abs(det) > limit)) return 0;
    return det < 0 ? 1 : 2;
}

#ifdef __OPENCL_C_VERSION__
__kernel void classify(__global const double *points, __global const uint *ids,
                       __global uchar *out, uint n, uint weighted) {
    size_t i = get_global_id(0);
    if (i < n) out[i] = trx_power(points, ids + 5*i, weighted);
}
#endif
