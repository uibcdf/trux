// Experimental independent meshes, one cooperative block per frame.
// No production dispatch. Build with --fmad=false --ftz=false.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define TRX_CUDA
#include "power.h"
namespace narrow {
#define TRX_NARROW
#include "power.h"
#undef TRX_NARROW
}
namespace single {
#define TRX_SINGLE
#include "power.h"
#undef TRX_SINGLE
}

#ifdef TRX_BALL
#include "exclusion.cuh"
#endif

namespace {
constexpr unsigned far_site = 1023, dead = 1024;
#if defined(TRX_QUEUE) && !defined(TRX_BALL)
#error "the compact scan requires enclosures"
#endif
#ifdef TRX_QUEUE
constexpr unsigned max_slots = 12 * 512;
#endif
constexpr unsigned cavity = 96, buckets = 512;
constexpr unsigned reversed = 1u << 30, paired = 1u << 31;
enum Failure : unsigned { flat = 1, uncertain = 2, overflow = 4, topology = 8, duplicate = 16 };

struct Frame {
    unsigned failed, size, offset, finite, retries;
};
static_assert(sizeof(Frame) == 5 * sizeof(unsigned));

__device__ uint3 face(uint4 t, unsigned k) {
    switch (k) {
    case 0: return make_uint3(t.y, t.w, t.z);
    case 1: return make_uint3(t.x, t.z, t.w);
    case 2: return make_uint3(t.x, t.w, t.y);
    default: return make_uint3(t.x, t.y, t.z);
    }
}

__device__ unsigned far_slot(uint4 t) {
    return t.x == far_site ? 0 : t.y == far_site ? 1 : t.z == far_site ? 2 :
           t.w == far_site ? 3 : 4;
}

// Three 10-bit site IDs plus orientation parity. A face has one or two
// owners in the cavity. With fewer than 512 proposals the table cannot fill.
__device__ bool propose(unsigned *table, uint3 f) {
    unsigned a = min(min(f.x, f.y), f.z), c = max(max(f.x, f.y), f.z);
    unsigned b = f.x ^ f.y ^ f.z ^ a ^ c;
    unsigned parity = (f.x > f.y) ^ (f.x > f.z) ^ (f.y > f.z);
    unsigned key = a | (b << 10) | (c << 20);
    unsigned word = key | (parity << 30);
    for (unsigned i = (key * 2654435769u) >> 23; ; i = (i + 1) % buckets) {
        unsigned old = atomicCAS(table + i, 0u, word);
        if (!old) return true;
        if ((old & (reversed - 1)) == key) {
            if ((old ^ word) != reversed) return false;
            return !(atomicOr(table + i, paired) & paired);
        }
    }
}

template<class T>
__device__ int side(const T *p, uint3 f, unsigned q) {
    const T *a = p + 4*f.x, *b = p + 4*f.y, *c = p + 4*f.z, *d = p + 4*q;
    T volume, bound;
    if constexpr (std::is_same_v<T, float>) {
        using V = single::TrxVec;
        V x = single::trx_sub(b,a), y = single::trx_sub(c,a), z = single::trx_sub(d,a);
        T u = single::trx_span(x), v = single::trx_span(y), w = single::trx_span(z);
        if (min(min(u,v),w) < 0x1p-10f || max(max(u,v),w) > 0x1p10f) return 0;
        volume = single::trx_dot(single::trx_cross(x,y), z);
        bound = (64.f * 0x1p-23f) * u * v * w;
    } else {
        TrxVec x = trx_sub(b,a), y = trx_sub(c,a), z = trx_sub(d,a);
        volume = trx_dot(trx_cross(x,y), z);
        bound = (64. * 0x1p-52) * trx_span(x) * trx_span(y) * trx_span(z);
    }
    return (volume > bound) - (volume < -bound);
}

template<class T, bool Mixed>
__device__ unsigned power(const T *p, uint4 t, unsigned q, bool weighted, Frame *s) {
    unsigned ids[] = {q, t.x, t.y, t.z, t.w};
    if constexpr (std::is_same_v<T, float>) {
        return single::trx_power(p, ids, weighted);
    } else {
        if constexpr (Mixed) {
            unsigned sign = narrow::trx_power(p, ids, weighted);
            if (sign) return sign;
            atomicAdd(&s->retries, 1u);
        }
        return trx_power(p, ids, weighted);
    }
}

// Every thread votes before abandoning a frame. The host discards the
// entire partial mesh and calls the strict constructor on the same input.
__device__ bool failed(Frame *s, unsigned reason) {
    if (!__syncthreads_or(reason)) return false;
    if (reason) atomicOr(&s->failed, reason);
    return true;
}

template<class T, bool Mixed>
__global__ void insert(const T *points, unsigned n, bool weighted, unsigned begin,
                       unsigned end, uint4 *cells, unsigned capacity, Frame *states, void *scratch) {
    unsigned tid = threadIdx.x;
    const T *p = points + blockIdx.x * n * 4;
    uint4 *mesh = cells + blockIdx.x * capacity;
    Frame *s = states + blockIdx.x;
#ifdef TRX_BALL
    using F = Scalar<T,Mixed>;
    auto *balls = static_cast<Ball<F> *>(scratch) + blockIdx.x * capacity;
#endif
    __shared__ unsigned removed[cavity], table[buckets], count, added;
#ifdef TRX_QUEUE
    // The queues grow from opposite ends and jointly hold at most one
    // index per live cell. The host enforces capacity <= max_slots.
    __shared__ unsigned short pending[max_slots];
    __shared__ unsigned hull, finite;
#endif
    if (s->failed) return;
    unsigned size = s->size;
    __syncthreads();
    if (begin == 4) {
        int sign = side(p, make_uint3(0,1,2), 3);
        if (!sign) {
            if (!tid) s->failed = flat;
            return;
        }
        uint4 seed = sign > 0 ? make_uint4(0,1,2,3) : make_uint4(1,0,2,3);
        if (!tid) {
            mesh[0] = seed;
#ifdef TRX_BALL
            balls[0] = enclosure<F>(p, seed, weighted);
#ifdef TRX_AUDIT
            if (n == 5) record_seed(balls[0], p + 16, weighted);
#endif
#endif
        }
        if (tid < 4) {
            uint3 f = face(seed, tid);
            mesh[tid+1] = make_uint4(f.y, f.x, f.z, far_site);
        }
        size = 5;
    }

    for (unsigned q = begin; q < end; ++q) {
        if (!tid) {
            count = added = 0;
#ifdef TRX_QUEUE
            hull = finite = 0;
#endif
        }
        for (unsigned i = tid; i < buckets; i += blockDim.x) table[i] = 0;
        __syncthreads();
        unsigned bad = 0;
        for (unsigned i = tid; i < q; i += blockDim.x) {
            if (p[4*i] == p[4*q] && p[4*i+1] == p[4*q+1] && p[4*i+2] == p[4*q+2])
                bad |= duplicate;
        }
#ifdef TRX_QUEUE
        for (unsigned i = tid; i < size; i += blockDim.x) {
            uint4 t = mesh[i];
            if (t.w == dead) continue;
            if (far_slot(t) < 4) {
                pending[atomicAdd(&hull, 1u)] = i;
            } else if (!reject_cell(balls[i], p, t, q, weighted)) {
                pending[max_slots - 1 - atomicAdd(&finite, 1u)] = i;
            }
        }
        __syncthreads();
        for (unsigned j = tid; j < hull + finite; j += blockDim.x) {
            unsigned i = pending[j < hull ? j : max_slots - 1 - (j-hull)];
            uint4 t = mesh[i];
            unsigned k = far_slot(t);
#else
        for (unsigned i = tid; i < size; i += blockDim.x) {
            uint4 t = mesh[i];
            if (t.w == dead) continue;
            unsigned k = far_slot(t);
#endif
            bool conflict;
            if (k < 4) {
                int sign = side(p, face(t,k), q);
                if (!sign) bad |= flat;
                conflict = sign > 0;
            } else {
#if defined(TRX_BALL) && !defined(TRX_QUEUE)
                if (reject_cell(balls[i], p, t, q, weighted)) continue;
#endif
                unsigned sign = power<T,Mixed>(p, t, q, weighted, s);
                if (!sign) bad |= uncertain;
                conflict = sign == 1;
            }
            if (conflict) {
                unsigned pos = atomicAdd(&count, 1u);
                if (pos < cavity) removed[pos] = i;
                else bad |= overflow;
            }
        }
        if (failed(s, bad)) return;
        unsigned holes = count;
        if (failed(s, !holes && !weighted ? topology : 0)) return;
        if (!holes) continue;  // hidden site
        for (unsigned i = tid; i < 4*holes; i += blockDim.x) {
            if (!propose(table, face(mesh[removed[i/4]], i%4))) bad |= topology;
        }
        if (failed(s, bad)) return;
        for (unsigned i = tid; i < buckets; i += blockDim.x) {
            unsigned word = table[i];
            if (!word || (word & paired)) continue;
            unsigned a = word & 1023, b = (word >> 10) & 1023, c = (word >> 20) & 1023;
            uint3 f = word & reversed ? make_uint3(b,a,c) : make_uint3(a,b,c);
            if (c != far_site && side(p, f, q) <= 0) bad |= flat;
            unsigned pos = atomicAdd(&added, 1u);
            unsigned index = pos < holes ? removed[pos] : size + pos - holes;
            if (index >= capacity) bad |= overflow;
            else mesh[index] = make_uint4(f.x, f.y, f.z, q);
        }
        if (failed(s, bad)) return;
        unsigned made = added;
        if (failed(s, !made ? topology : 0)) return;
        // A weighted insertion can remove a formerly visible site.
        for (unsigned i = made + tid; i < holes; i += blockDim.x)
            mesh[removed[i]] = make_uint4(0,0,0,dead);
#ifdef TRX_BALL
        // Compute enclosures with adjacent threads after scattering the cone.
        if (q + 1 < n) {
            for (unsigned pos = tid; pos < made; pos += blockDim.x) {
                unsigned index = pos < holes ? removed[pos] : size + pos - holes;
                uint4 t = mesh[index];
                if (far_slot(t) == 4) balls[index] = enclosure<F>(p, t, weighted);
            }
        }
#endif
        if (made > holes) size += made - holes;
        __syncthreads();
    }
    if (!tid) s->size = size;
}

// Reserve one contiguous range per successful frame for a single bulk read.
__global__ void pack(const uint4 *cells, unsigned capacity, Frame *states,
                     unsigned *total, uint4 *out) {
    Frame *s = states + blockIdx.x;
    if (s->failed) return;
    const uint4 *mesh = cells + blockIdx.x * capacity;
    unsigned n = s->size;
    __shared__ unsigned count, base;
    if (!threadIdx.x) count = 0;
    __syncthreads();
    unsigned local = 0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
        local += mesh[i].w != dead && far_slot(mesh[i]) == 4;
    unsigned pos = atomicAdd(&count, local);
    __syncthreads();
    if (!threadIdx.x) {
        base = atomicAdd(total, count);
        s->offset = base;
        s->finite = count;
        if (!count) s->failed = topology;
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        uint4 t = mesh[i];
        if (t.w != dead && far_slot(t) == 4) out[base + pos++] = t;
    }
}

template<class T, bool Mixed>
cudaError_t construct(const void *src, unsigned batch, unsigned n, bool weighted,
                      unsigned step, unsigned capacity, unsigned *meta, uint4 *out) {
    size_t sites = sizeof(T) * batch * n * 4;
    size_t bytes = sizeof(uint4) * batch * capacity;
    size_t header = sizeof(Frame) * batch + sizeof(unsigned);
    // Enclosures die before packing. Reuse their memory for the output.
    size_t scratch = bytes;
#ifdef TRX_BALL
    scratch = sizeof(Ball<Scalar<T,Mixed>>) * batch * capacity;
#endif
    char *storage = nullptr;
    cudaError_t status = cudaMalloc(&storage, sites + bytes + scratch + header);
    if (status != cudaSuccess) return status;
    auto *mesh = reinterpret_cast<uint4 *>(storage + sites);
    auto *dense = mesh + batch * capacity;
    auto *frames = reinterpret_cast<Frame *>(storage + sites + bytes + scratch);
    auto *total = reinterpret_cast<unsigned *>(frames + batch);
    status = cudaMemcpy(storage, src, sites, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemset(frames, 0, header);
    for (unsigned q = 4; status == cudaSuccess && (q < n || q == 4); q += step) {
        insert<T,Mixed><<<batch,128>>>(reinterpret_cast<const T *>(storage), n,
                                      weighted, q, std::min(n,q+step), mesh, capacity, frames, dense);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        pack<<<batch,128>>>(mesh, capacity, frames, total, dense);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpy(meta, frames, header, cudaMemcpyDeviceToHost);
    if (status == cudaSuccess) {
        unsigned rows = meta[5*batch];
        if (rows > batch * capacity) status = cudaErrorInvalidValue;
        else if (rows) status = cudaMemcpy(out, dense, rows * sizeof(uint4), cudaMemcpyDeviceToHost);
    }
    cudaError_t released = cudaFree(storage);
    return status == cudaSuccess ? released : status;
}
} // namespace

// Private benchmark ABI. The caller validates the point domain and buffers.
extern "C" const char *resident(const unsigned char *uuid, const void *src, unsigned batch,
                               unsigned n, unsigned weighted, unsigned mode, unsigned step,
                               unsigned capacity, unsigned *meta, uint4 *out) {
    if (!batch || batch > 256 || n < 4 || n > 512 || capacity < 5 || capacity > 12*n ||
        step < 1 || step > n || mode > 2 || weighted > 1) return "invalid problem";
    int count = 0;
    cudaDeviceProp props{};
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    if (count != 1) return "expose exactly one CUDA device";
    status = cudaGetDeviceProperties(&props, 0);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    if (std::memcmp(uuid, props.uuid.bytes, 16)) return "wrong CUDA device";
    auto run = mode == 0 ? construct<float,false> :
               mode == 1 ? construct<double,false> : construct<double,true>;
    status = run(src, batch, n, weighted, step, capacity, meta, out);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
