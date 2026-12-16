// Optional spatial indices over conservative power spheres. Each projection
// touches a contiguous range of bins. Both layouts use the same projection.
#pragma once

#if !defined(TRX_QUEUE) || (defined(TRX_MASK) && defined(TRX_BITMAP))
#error "choose one index over the compact scan"
#endif

namespace slabs {
#ifdef TRX_BITMAP
constexpr unsigned bins = 4;
#else
constexpr unsigned bins = 8;
#endif
constexpr unsigned axes = 3;
constexpr unsigned words = (max_slots + 31) / 32;
constexpr unsigned entries = axes * bins * words;
constexpr unsigned all = (1u << (axes*bins)) - 1;

struct Grid {
    float low[3], scale[3], weight;
};

template<class T>
__device__ Grid measure(const T *p, unsigned n, bool weighted) {
    // The first warp measures the full frame, including not yet inserted
    // sites. Disable spatial exclusion if any query exceeds the ball guards.
    Grid g{};
    float high[3]{-2048,-2048,-2048};
    for (int k=0; k<3; ++k) g.low[k] = 2048;
    for (unsigned j=threadIdx.x; j<n; j+=32) {
        for (int k=0; k<3; ++k) {
            T x = p[4*j+k];
            if (abs(x) > 1024) g.weight = 0x1p22f;
            g.low[k] = min(g.low[k], float(x));
            high[k] = max(high[k], float(x));
        }
        if (weighted) g.weight = max(g.weight, float(p[4*j+3]));
    }
    for (int i=16; i; i/=2) {
        for (int k=0; k<3; ++k) {
            g.low[k] = min(g.low[k], __shfl_xor_sync(0xffffffff, g.low[k], i));
            high[k] = max(high[k], __shfl_xor_sync(0xffffffff, high[k], i));
        }
        g.weight = max(g.weight, __shfl_xor_sync(0xffffffff, g.weight, i));
    }
    for (int k=0; k<3; ++k)
        g.scale[k] = bins / max(0x1p-10f, high[k] - g.low[k]);
    return g;
}

__device__ unsigned bin(const Grid &g, int axis, float x) {
    float scaled = (x - g.low[axis]) * g.scale[axis];
    return unsigned(min(float(bins-1),max(0.f,scaled)));
}

template<class T>
__device__ uint3 query(const Grid &g, const T *q) {
    return make_uint3(bin(g,0,float(q[0])), bins + bin(g,1,float(q[1])),
                      2*bins + bin(g,2,float(q[2])));
}

__device__ unsigned range(const Grid &g, int axis, float x, float r) {
    unsigned first = bin(g,axis,x-r);
    unsigned last = bin(g,axis,x+r);
    return ((2u << last) - (1u << first)) << (axis*bins);
}

template<class F>
__device__ unsigned coverage(const Grid &g, Ball<F> ball) {
    if (ball.squared < 0 || g.weight >= 0x1p20f) return all;
    // Inflate before projecting. Coordinates and centers have explicit
    // magnitude guards in enclosure() and measure(). See slabs_results.md.
    float r = sqrtf(float(ball.squared) + 2.0001f*g.weight) * 1.0001f + 0.01f;
    return range(g,0,float(ball.x),r) | range(g,1,float(ball.y),r) |
           range(g,2,float(ball.z),r);
}

#ifdef TRX_BITMAP
constexpr unsigned bytes = entries * sizeof(unsigned);

__device__ void put(unsigned *data, unsigned i, unsigned mask) {
    unsigned bit = 1u << (i % 32);
    #pragma unroll
    for (unsigned b=0; b<axes*bins; ++b) {
        unsigned *dst = data + b*words + i/32;
        if (mask & (1u<<b)) atomicOr(dst, bit);
        else atomicAnd(dst, ~bit);
    }
}

__device__ unsigned matches(const unsigned *data, uint3 b, unsigned w) {
    return data[b.x*words+w] & data[b.y*words+w] & data[b.z*words+w];
}
#else
constexpr unsigned bytes = max_slots * sizeof(unsigned);

__device__ void put(unsigned *data, unsigned i, unsigned mask) {
    data[i] = mask;
}

__device__ bool matches(const unsigned *data, uint3 b, unsigned i) {
    unsigned mask = (1u<<b.x) | (1u<<b.y) | (1u<<b.z);
    return (data[i] & mask) == mask;
}
#endif
#ifdef TRX_AUDIT
__device__ unsigned long long omitted;

__device__ bool contains(const unsigned *data, uint3 b, unsigned i) {
#ifdef TRX_BITMAP
    return (matches(data,b,i/32) >> (i%32)) & 1;
#else
    return matches(data,b,i);
#endif
}
#endif
} // namespace slabs
