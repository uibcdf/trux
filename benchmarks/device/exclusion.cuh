// Experimental conservative rejection for finite, positive tetrahedra.
// Included by resident.cu only in the optional TRX_BALL builds.
#pragma once

template<class T, bool Mixed>
using Scalar = std::conditional_t<Mixed, float, T>;

template<class F>
using Vector = std::conditional_t<std::is_same_v<F, float>, single::TrxVec, TrxVec>;

template<class F>
struct alignas(16) Ball {
    F x, y, z, squared;
};

template<class F>
constexpr F epsilon = std::is_same_v<F, float> ? F(0x1p-23) : F(0x1p-52);

// Form relative quantities in the input precision. Keep cell and query
// scales bounded. A negative radius requests the original predicate.
template<class F, class T>
__device__ Vector<F> relative(const T *b, const T *a) {
    return {F(b[0]-a[0]), F(b[1]-a[1]), F(b[2]-a[2])};
}

template<class F, class T>
__device__ Ball<F> enclosure(const T *p, uint4 t, bool weighted) {
    const T *a = p + 4*t.x, *b = p + 4*t.y, *c = p + 4*t.z, *d = p + 4*t.w;
    auto x = relative<F>(b,a), y = relative<F>(c,a), z = relative<F>(d,a);
    F wx = weighted ? F(a[3]-b[3]) : 0;
    F wy = weighted ? F(a[3]-c[3]) : 0;
    F wz = weighted ? F(a[3]-d[3]) : 0;
    F m = max(trx_span(x), max(trx_span(y), trx_span(z)));
    F w = max(abs(wx), max(abs(wy), abs(wz)));
    auto yz = trx_cross(y,z), zx = trx_cross(z,x), xy = trx_cross(x,y);
    F vol = trx_dot(x,yz);
    F m2 = m*m;
    F dv = (128 * epsilon<F>) * m2 * m;
    Ball<F> none{0,0,0,-1};
    if (!(m >= F(0x1p-10) && m <= 1024 && w <= 0x1p20 && vol > 2*dv &&
          max(abs(F(a[0])),max(abs(F(a[1])),abs(F(a[2])))) <= 1024 &&
          (!weighted || abs(F(a[3])) <= 0x1p20))) return none;
    // Twice the center relative to a equals the cofactor sum / volume.
    F hx = trx_dot(x,x) + wx, hy = trx_dot(y,y) + wy, hz = trx_dot(z,z) + wz;
    F inv = F(0.5)/vol;
    Vector<F> u{((hx*yz.x + hy*zx.x) + hz*xy.x) * inv,
                ((hx*yz.y + hy*zx.y) + hz*xy.y) * inv,
                ((hx*yz.z + hy*zx.z) + hz*xy.z) * inv};
    F length = abs(u.x) + abs(u.y) + abs(u.z);
    if (!(length <= 0x1p14)) return none;

    // Bound the center error, including rounded absolute coordinates.
    // See devguide/exclusion_results.md for the error and radius derivation.
    F dg = (256 * epsilon<F>) * m2 * (3*m2 + w);
    F eta = 2 * ((2*dg + dv*length)/(vol-dv) + (16*epsilon<F>)*(4096+length));
    F radius = trx_dot(u,u) + 4*eta*(length+eta);
    if (weighted) radius += 2*max(-F(a[3]), F(0));
    return {F(a[0])+u.x, F(a[1])+u.y, F(a[2])+u.z,
            radius*(1 + 32*epsilon<F>)};
}

template<class F, class T>
__device__ bool outside(Ball<F> ball, const T *q, bool weighted) {
    F x = F(q[0]), y = F(q[1]), z = F(q[2]);
    F w = weighted ? max(F(q[3]), F(0)) : 0;
    Vector<F> v{x-ball.x, y-ball.y, z-ball.z};
    return ball.squared >= 0 && max(abs(x),max(abs(y),abs(z))) <= 1024 &&
           w <= 0x1p20 &&
           trx_dot(v,v) > ball.squared + w*(2 + 64*epsilon<F>);
}

#ifdef TRX_AUDIT
// Separate diagnostic build. A single host controller drains these counters
// after each request. Recheck every skip from the supplied bits in FP64.
static __device__ unsigned long long totals[4];

template<class T>
__device__ void audit(const T *p, uint4 t, unsigned q, bool weighted, bool skip) {
    if (!skip) {
        atomicAdd(totals, 1ULL);
        return;
    }
    unsigned ids[] = {q, t.x, t.y, t.z, t.w};
    unsigned sign;
    if constexpr (std::is_same_v<T, double>) {
        sign = trx_power(p, ids, weighted);
    } else {
        double wide[20];
        unsigned local[] = {0,1,2,3,4};
        for (unsigned i = 0; i < 5; ++i)
            for (unsigned j = 0; j < 4; ++j) wide[4*i+j] = p[4*ids[i]+j];
        sign = trx_power(wide, local, weighted);
    }
    atomicAdd(totals + 1 + sign, 1ULL);
}

extern "C" int drain(unsigned long long *host) {
    cudaError_t status = cudaMemcpyFromSymbol(host, totals, sizeof(totals));
    if (status != cudaSuccess) return status;
    unsigned long long empty[4]{};
    return cudaMemcpyToSymbol(totals, empty, sizeof(empty));
}
#endif

#ifdef TRX_AUDIT
// A five-site test can inspect its seed enclosure before any cell recycling.
// Zero in the fifth column indicates no usable seed.
static __device__ double seed_bounds[256][5];

template<class F, class T>
__device__ void record_seed(Ball<F> b, const T *query, bool weighted) {
    double *row = seed_bounds[blockIdx.x];
    row[0] = b.x;
    row[1] = b.y;
    row[2] = b.z;
    row[3] = b.squared;
    row[4] = outside(b, query, weighted) ? 2 : 1;
}

extern "C" int inspect_seeds(double *host) {
    cudaError_t status = cudaMemcpyFromSymbol(host, seed_bounds, sizeof(seed_bounds));
    if (status != cudaSuccess) return status;
    double empty[256][5]{};
    return cudaMemcpyToSymbol(seed_bounds, empty, sizeof(empty));
}
#endif

template<class F, class T>
__device__ bool reject_cell(Ball<F> ball, const T *p, uint4 t, unsigned q, bool weighted) {
    bool skip = outside(ball, p + 4*q, weighted);
#ifdef TRX_AUDIT
    audit(p, t, q, weighted, skip);
#endif
    return skip;
}
