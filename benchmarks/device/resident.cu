// Experimental independent meshes with one block or a cooperative row per frame.
// No production dispatch. Build with --fmad=false --ftz=false.
#include <cuda_runtime.h>
#ifdef TRX_WAVE
#include <cooperative_groups.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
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

#if defined(TRX_BALL) || defined(TRX_WAVE_BALL)
#include "exclusion.cuh"
#endif

namespace {
#if defined(TRX_WIDE) && !defined(TRX_LOCAL)
#error "wide keys require the local constructor"
#endif
#if defined(TRX_HINTS) && !(defined(TRX_WIDE) && defined(TRX_STAR))
#error "precomputed hints require the wide star constructor"
#endif
#if (defined(TRX_NEIGHBORS) || defined(TRX_PACKED_HINTS)) && !defined(TRX_HINTS)
#error "neighbor probes and packed positions require precomputed hints"
#endif
#ifdef TRX_WIDE
using Key = unsigned long long;
constexpr unsigned site_bits = 16;
#else
using Key = unsigned;
constexpr unsigned site_bits = 10;
#endif
constexpr unsigned far_site = (1u << site_bits) - 1, dead = far_site + 1;
#ifdef TRX_WIDE
// Keep the strict host receiver available for every frame.
constexpr unsigned max_sites = 40000;
#elif defined(TRX_EXTENDED)
constexpr unsigned max_sites = far_site;
#else
constexpr unsigned max_sites = 512;
#endif
#if defined(TRX_QUEUE) && !defined(TRX_BALL)
#error "the compact scan requires enclosures"
#endif
#ifdef TRX_QUEUE
constexpr unsigned max_slots = 12 * max_sites;
#endif
#if defined(TRX_BITMAP) || defined(TRX_MASK)
#define TRX_INDEX
#define TRX_TAG
#include "slabs.cuh"
#endif
#if defined(TRX_TAG) && !defined(TRX_QUEUE)
#error "cell tags require the compact scan"
#endif
#ifdef TRX_TAG
constexpr int hull_tag = -2, dead_tag = -3;

template<class F>
__device__ Ball<F> marker(int tag) {
    return {0,0,0,F(tag)};
}
#endif
#ifdef TRX_WIDE
constexpr unsigned cavity = 384, buckets = 1024;
#else
constexpr unsigned cavity = 96, buckets = 512;
#endif
constexpr Key reversed = Key(1) << (3 * site_bits), paired = reversed << 1;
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

__device__ Key oriented_key(uint3 f) {
    unsigned a = min(min(f.x, f.y), f.z), c = max(max(f.x, f.y), f.z);
    unsigned b = f.x ^ f.y ^ f.z ^ a ^ c;
    unsigned parity = (f.x > f.y) ^ (f.x > f.z) ^ (f.y > f.z);
    return a | (Key(b) << site_bits) | (Key(c) << (2*site_bits)) | (parity ? reversed : 0);
}

#ifndef TRX_LOCAL
// Three 10-bit site IDs plus orientation parity. A face has one or two
// owners in the cavity. With fewer than 512 proposals the table cannot fill.
__device__ bool propose(unsigned *table, uint3 f) {
    unsigned word = oriented_key(f), key = word & (reversed-1);
    for (unsigned i = (key * 2654435769u) >> 23; ; i = (i + 1) % buckets) {
        unsigned old = atomicCAS(table + i, 0u, word);
        if (!old) return true;
        if ((old & (reversed - 1)) == key) {
            if ((old ^ word) != reversed) return false;
            return !(atomicOr(table + i, paired) & paired);
        }
    }
}
#endif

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
            // A wide frame with repeated exhaustive scans can exceed
            // the 32-bit diagnostic counter. Reject that frame immediately.
            if (atomicAdd(&s->retries, 1u) == ~0u) return 0;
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

#if defined(TRX_STAR) && !defined(TRX_LOCAL)
#error "vertex star search requires reciprocal face links"
#endif
#ifdef TRX_LOCAL
#include "local.cuh"
#else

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
#ifdef TRX_INDEX
    __shared__ slabs::Grid grid;
    auto *storage = reinterpret_cast<unsigned *>(static_cast<Ball<F> *>(scratch) + gridDim.x*capacity);
    constexpr unsigned stride = slabs::bytes / sizeof(unsigned);
    auto *grids = reinterpret_cast<slabs::Grid *>(storage + gridDim.x*stride);
    auto *saved = storage + blockIdx.x*stride;
#ifdef TRX_BITMAP
    __shared__ unsigned index_data[slabs::entries];
#else
    auto *index_data = saved;
#endif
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
#ifdef TRX_INDEX
    if (begin == 4) {
        if (tid < 32) {
            auto g = slabs::measure(p,n,weighted);
            if (!tid) {
                grid = g;
                grids[blockIdx.x] = g;
            }
        }
    } else if (!tid) grid = grids[blockIdx.x];
#ifdef TRX_BITMAP
    for (unsigned j=tid; j<slabs::entries; j+=blockDim.x)
        index_data[j] = begin == 4 ? 0 : saved[j];
#endif
    __syncthreads();
#endif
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
#ifdef TRX_TAG
            balls[tid+1] = marker<F>(hull_tag);
#endif
        }
        size = 5;
#ifdef TRX_INDEX
        if (tid < size) slabs::put(index_data, tid, slabs::all);
#endif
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
#ifdef TRX_TAG
#ifdef TRX_INDEX
        uint3 bin = slabs::query(grid, p + 4*q);
#endif
#ifdef TRX_AUDIT
        // Untimed exhaustive check. No indexed omission may discard a cell
        // that the original enclosure would have sent to the power filter.
        unsigned pruned = 0;
        for (unsigned i=tid; i<size; i+=blockDim.x) {
            uint4 t = mesh[i];
            Ball<F> b = balls[i];
            bool include = true;
#ifdef TRX_INDEX
            include = slabs::contains(index_data,bin,i);
#endif
            if (t.w == dead) {
                if (b.squared != dead_tag) bad |= topology;
#ifdef TRX_INDEX
                if (include) bad |= topology;
#endif
            } else if (far_slot(t) < 4) {
                if (b.squared != hull_tag || !include) bad |= topology;
            } else {
                bool skip = outside(b, p + 4*q, weighted);
                if (b.squared < -1 || (!include && !skip)) bad |= topology;
                audit(p, t, q, weighted, skip);
                pruned += !include;
            }
        }
#ifdef TRX_INDEX
        if (pruned) atomicAdd(&slabs::omitted,static_cast<unsigned long long>(pruned));
#endif
#endif
        auto enqueue = [&](unsigned i) {
            Ball<F> b = balls[i];
            if (b.squared == hull_tag) {
                pending[atomicAdd(&hull,1u)] = i;
            } else if (b.squared != dead_tag && !outside(b, p + 4*q, weighted)) {
                pending[max_slots - 1 - atomicAdd(&finite,1u)] = i;
            }
        };
#ifdef TRX_BITMAP
        for (unsigned w=tid; w*32<size; w+=blockDim.x) {
            unsigned bits = slabs::matches(index_data,bin,w);
            while (bits) {
                unsigned bit = __ffs(bits) - 1;
                unsigned i = 32*w + bit;
                if (i < size) enqueue(i);
                else bad |= topology;
                bits &= bits-1;
            }
        }
#else
        for (unsigned i=tid; i<size; i+=blockDim.x) {
#ifdef TRX_MASK
            if (!slabs::matches(index_data,bin,i)) continue;
#endif
            enqueue(i);
        }
#endif
#else
        for (unsigned i = tid; i < size; i += blockDim.x) {
            uint4 t = mesh[i];
            if (t.w == dead) continue;
            if (far_slot(t) < 4) {
                pending[atomicAdd(&hull, 1u)] = i;
            } else if (!reject_cell(balls[i], p, t, q, weighted)) {
                pending[max_slots - 1 - atomicAdd(&finite, 1u)] = i;
            }
        }
#endif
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
        for (unsigned i = made + tid; i < holes; i += blockDim.x) {
            mesh[removed[i]] = make_uint4(0,0,0,dead);
#ifdef TRX_TAG
            balls[removed[i]] = marker<F>(dead_tag);
#endif
#ifdef TRX_INDEX
            slabs::put(index_data,removed[i],0);
#endif
        }
#ifdef TRX_BALL
        // Compute enclosures with adjacent threads after scattering the cone.
        if (q + 1 < n) {
            for (unsigned pos = tid; pos < made; pos += blockDim.x) {
                unsigned index = pos < holes ? removed[pos] : size + pos - holes;
                uint4 t = mesh[index];
                if (far_slot(t) == 4) balls[index] = enclosure<F>(p, t, weighted);
#ifdef TRX_TAG
                else balls[index] = marker<F>(hull_tag);
#endif
#ifdef TRX_INDEX
                slabs::put(index_data,index,slabs::coverage(grid,balls[index]));
#endif
            }
        }
#endif
        if (made > holes) size += made - holes;
        __syncthreads();
    }
#ifdef TRX_BITMAP
    if (end < n) {
        for (unsigned j=tid; j<slabs::entries; j+=blockDim.x)
            saved[j] = index_data[j];
    }
#endif
    if (!tid) s->size = size;
}
#endif

// Only finite site IDs cross the transfer slots. Clamp any corrupt
// large ID to a value the host rejects, never wrap it into a valid ID.
static_assert(max_sites <= 65535);
__device__ void write_cell(uint4 *out, unsigned i, uint4 t) { out[i] = t; }
__device__ void write_cell(ushort4 *out, unsigned i, uint4 t) {
    out[i] = make_ushort4(min(t.x,65535u),min(t.y,65535u),
                          min(t.z,65535u),min(t.w,65535u));
}

// Translate only finite cells at the output boundary. Invalid IDs
// must reach the host validator without indexing past the permutation.
__device__ uint4 original_ids(uint4 t, const unsigned short *order, unsigned n) {
    if (order && t.x < n && t.y < n && t.z < n && t.w < n)
        return make_uint4(order[t.x],order[t.y],order[t.z],order[t.w]);
    return t;
}

#ifdef TRX_PACK_ONE
// A single active frame owns the entire output. One warp reserves
// exactly the space for its finite cells, even on a partial last tile.
// Never expose failed frames or read a slot beyond the active mesh.
template<class Cell>
__global__ void pack_one(const uint4 *cells, const Frame *s, unsigned *total, Cell *out,
                         const unsigned short *order, unsigned sites) {
    if (s->failed) return;
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    uint4 t{};
    if (i < s->size) t = cells[i];
    bool keep = i < s->size && t.w != dead && far_slot(t) == 4;
    unsigned mask = __ballot_sync(~0u, keep);
    if (!mask) return;
    unsigned lane = threadIdx.x & 31u;
    unsigned start = 0;
    if (!lane) start = atomicAdd(total, __popc(mask));
    start = __shfl_sync(~0u, start, 0);
    if (keep) write_cell(out,start + __popc(mask & ((1u << lane) - 1u)),original_ids(t,order,sites));
}

__global__ void finish_one(Frame *s, const unsigned *total) {
    if (s->failed) return;
    s->offset = 0;
    s->finite = *total;
    if (!s->finite) s->failed = topology;
}
#endif

// Reserve one contiguous range per successful frame for a single bulk read.
template<class Cell>
__global__ void pack(const uint4 *cells, unsigned capacity, Frame *states,
                     unsigned *total, Cell *out, const unsigned short *order, unsigned sites) {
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
        if (t.w != dead && far_slot(t) == 4) write_cell(out,base + pos++,original_ids(t,order,sites));
    }
}

// The active chunk may be shorter than the allocation. The mesh and
// workspace bases remain fixed. Rebuild all geometric state on each call.
struct Storage {
    char *points = nullptr;
    uint4 *mesh, *dense;
    Frame *frames;
    unsigned short *ids;
    const unsigned short *order = nullptr;
    size_t bytes;
};

template<class T, bool Mixed>
cudaError_t allocate(Storage &mem, unsigned batch, unsigned n, unsigned capacity, size_t extra = 0) {
    size_t sites = sizeof(T) * batch * n * 4;
    size_t bytes = sizeof(uint4) * batch * capacity;
    size_t header = sizeof(Frame) * batch + sizeof(unsigned);
    // Construction indices die before packing. Reuse their memory for the output.
    size_t scratch = bytes;
#ifdef TRX_BALL
    scratch = sizeof(Ball<Scalar<T,Mixed>>) * batch * capacity;
#endif
#ifdef TRX_INDEX
    scratch += batch * (slabs::bytes + sizeof(slabs::Grid));
#endif
#ifdef TRX_LOCAL
    // One reciprocal face link per slot of a uint4, then hints and marks.
    scratch += batch * (sizeof(unsigned long long) * n + sizeof(unsigned) * capacity);
#endif
#ifdef TRX_WIDE
    scratch += sizeof(unsigned) * batch * n;
#endif
#ifdef TRX_HINTS
    // Start the 64-bit hint array before the 32-bit marks and slots.
    scratch += sizeof(Hint) * batch * n * TRX_HINTS;
#endif
#ifdef TRX_WAVE
    scratch += sizeof(unsigned) * (batch*wave_stride<T>(n)*(mark_words(capacity)+1) + 1);
#ifdef TRX_ELECT_UNTIL
    scratch += sizeof(unsigned) * batch*(capacity+2*workers);
#endif
#endif
    mem.bytes = sites + bytes + scratch + header + extra;
    cudaError_t status = cudaMalloc(&mem.points,mem.bytes);
    if (status != cudaSuccess) return status;
    mem.mesh = reinterpret_cast<uint4 *>(mem.points + sites);
    mem.dense = mem.mesh + batch * capacity;
    mem.frames = reinterpret_cast<Frame *>(mem.points + sites + bytes + scratch);
    mem.ids = reinterpret_cast<unsigned short *>(mem.points + mem.bytes - extra);
    return cudaSuccess;
}

template<class T, bool Mixed, class Cell>
cudaError_t enqueue(const Storage &mem, unsigned batch, unsigned n, bool weighted,
                    unsigned step, unsigned capacity, Cell *out, bool reuse) {
    size_t header = sizeof(Frame) * batch + sizeof(unsigned);
    auto *storage = mem.points;
    auto *mesh = mem.mesh, *dense = mem.dense;
    auto *frames = mem.frames;
    auto *total = reinterpret_cast<unsigned *>(frames + batch);
    cudaError_t status = cudaMemsetAsync(frames,0,header);
#ifdef TRX_HINTS
    if (status == cudaSuccess) {
        auto *keys = reinterpret_cast<Hint *>(dense + batch * capacity);
        auto *p = reinterpret_cast<const T *>(storage);
        unsigned rows = batch*n;
        if (reuse) {
            auto *table = reinterpret_cast<unsigned *>(mesh);
            status = cudaMemsetAsync(table,0xff,2*rows*sizeof(unsigned));
            if (status == cudaSuccess) {
                check_duplicates<<<(rows+127)/128,128>>>(p,rows,n,table,frames);
                status = cudaGetLastError();
            }
            if (status == cudaSuccess) {
                reuse_candidates<<<(rows*TRX_HINTS+127)/128,128>>>(p,rows,n,mem.ids,keys+rows);
                status = cudaGetLastError();
            }
#ifdef TRX_PACKED_HINTS
        } else if (capacity >= n && n > 4) {
            // The uninitialized cell array has one float4 per slot. Its
            // first use as a mesh follows both kernels in the same stream.
            auto *xyz = reinterpret_cast<float4 *>(mesh);
            pack_positions<<<(rows+127)/128,128>>>(p,rows,xyz);
            status = cudaGetLastError();
            if (status == cudaSuccess) {
                constexpr unsigned tile = 4*TRX_PACKED_HINTS;
                dim3 grid((n-4+tile-1)/tile,batch);
                rank_positions<<<grid,128>>>(p,xyz,n,keys+rows);
                status = cudaGetLastError();
            }
#endif
        } else {
            prepare_hints<<<(rows+3)/4,128>>>(p,rows,n,keys+rows);
            status = cudaGetLastError();
        }
    }
#endif
#ifdef TRX_WAVE
    if (status == cudaSuccess)
        status = launch_waves<T,Mixed>(reinterpret_cast<const T *>(storage),n,weighted,
                                       step,mesh,capacity,frames,dense,batch);
#else
    for (unsigned q = 4; status == cudaSuccess && (q < n || q == 4); q += step) {
        insert<T,Mixed><<<batch,128>>>(reinterpret_cast<const T *>(storage), n,
                                      weighted, q, std::min(n,q+step), mesh, capacity, frames, dense);
        status = cudaGetLastError();
    }
#endif
    if (status == cudaSuccess) {
#ifdef TRX_PACK_ONE
        if (batch == 1) {
            pack_one<<<(capacity+127)/128,128>>>(mesh, frames, total, out, mem.order, n);
            status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            finish_one<<<1,1>>>(frames, total);
        } else
#endif
        {
            pack<<<batch,128>>>(mesh, capacity, frames, total, out, mem.order, n);
        }
        status = cudaGetLastError();
    }
    return status;
}

template<class T, bool Mixed>
cudaError_t compute(const Storage &mem, unsigned batch, unsigned n, bool weighted, unsigned step,
                    unsigned capacity, unsigned *meta, uint4 *out, bool reuse = false) {
    auto status = enqueue<T,Mixed>(mem,batch,n,weighted,step,capacity,mem.dense,reuse);
    size_t header = sizeof(Frame)*batch + sizeof(unsigned);
    auto *frames = mem.frames;
    auto *dense = mem.dense;
    if (status == cudaSuccess)
        status = cudaMemcpy(meta, frames, header, cudaMemcpyDeviceToHost);
    if (status == cudaSuccess) {
        unsigned rows = meta[5*batch];
        if (rows > batch * capacity) status = cudaErrorInvalidValue;
        else if (rows) status = cudaMemcpy(out, dense, rows * sizeof(uint4), cudaMemcpyDeviceToHost);
    }
    return status;
}

template<class T, bool Mixed>
cudaError_t construct(const void *src, unsigned batch, unsigned n, bool weighted,
                      unsigned step, unsigned capacity, unsigned *meta, uint4 *out) {
    Storage mem;
    cudaError_t status = allocate<T,Mixed>(mem,batch,n,capacity);
    if (status != cudaSuccess) return status;
    status = cudaMemcpy(mem.points,src,sizeof(T)*batch*n*4,cudaMemcpyHostToDevice);
    if (status == cudaSuccess)
        status = compute<T,Mixed>(mem,batch,n,weighted,step,capacity,meta,out);
    cudaError_t released = cudaFree(mem.points);
    return status == cudaSuccess ? released : status;
}

const char *select_device(const unsigned char *uuid, unsigned batch) {
    int count = 0;
    cudaDeviceProp props{};
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    if (count != 1) return "expose exactly one CUDA device";
    status = cudaGetDeviceProperties(&props, 0);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    if (std::memcmp(uuid, props.uuid.bytes, 16)) return "wrong CUDA device";
#ifdef TRX_WAVE
    if (!props.cooperativeLaunch) return "require cooperative launch";
#endif
    return nullptr;
}
} // namespace

#if defined(TRX_LOCAL) && defined(TRX_AUDIT)
extern "C" int drain_scans(Hint *host) {
    Hint empty[3]{};
    cudaError_t status = cudaMemcpyFromSymbol(host, scan_counts, sizeof(empty));
    if (status != cudaSuccess) return status;
    return cudaMemcpyToSymbol(scan_counts, empty, sizeof(empty));
}

extern "C" int drain_local(Hint *host) {
    Hint empty[6]{};
    cudaError_t status = cudaMemcpyFromSymbol(host, local_counts, sizeof(empty));
    if (status != cudaSuccess) return status;
    return cudaMemcpyToSymbol(local_counts, empty, sizeof(empty));
}
#endif

#if defined(TRX_AUDIT) && defined(TRX_INDEX)
extern "C" int drain_index(unsigned long long *host) {
    cudaError_t status = cudaMemcpyFromSymbol(host, slabs::omitted, sizeof(*host));
    if (status != cudaSuccess) return status;
    unsigned long long zero = 0;
    return cudaMemcpyToSymbol(slabs::omitted, &zero, sizeof(zero));
}
#endif

#if defined(TRX_AUDIT) && defined(TRX_WAVE)
extern "C" int drain_waves(Hint *host) {
    Hint empty[8]{};
    cudaError_t status = cudaMemcpyFromSymbol(host,wave_totals,sizeof(empty));
    if (status != cudaSuccess) return status;
    return cudaMemcpyToSymbol(wave_totals,empty,sizeof(empty));
}
#endif

extern "C" unsigned resident_limit() { return max_sites; }

// Private benchmark ABI. The caller validates the point domain and buffers.
extern "C" const char *resident(const unsigned char *uuid, const void *src, unsigned batch,
                               unsigned n, unsigned weighted, unsigned mode, unsigned step,
                               unsigned capacity, unsigned *meta, uint4 *out) {
    if (!batch || batch > 256 || n < 4 || n > max_sites || batch*n > 262144 ||
        capacity < 5 || capacity > 12*n ||
        step < 1 || step > n || mode > 2 || weighted > 1) return "invalid problem";
    if (const char *error = select_device(uuid,batch)) return error;
    auto run = mode == 0 ? construct<float,false> :
               mode == 1 ? construct<double,false> : construct<double,true>;
    auto status = run(src, batch, n, weighted, step, capacity, meta, out);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

#if defined(TRX_WIDE) && defined(TRX_HINTS)
#include "stream.cuh"
#endif
