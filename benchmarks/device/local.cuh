// Incremental face links for the independent-frame CUDA experiment.
// A link stores 4 * neighbour + the opposite face slot on that neighbour.
#if defined(TRX_BALL) || defined(TRX_QUEUE) || defined(TRX_TAG)
#error "the local traversal owns its workspace"
#endif
#if defined(TRX_STAR_SHELL) && !(defined(TRX_STAR) && defined(TRX_BLOCK_MARKS))
#error "the outer star probe requires block-local marks and a star search"
#endif
using Hint = unsigned long long;
#ifndef TRX_WIDE
static_assert(12 * max_sites < (1 << 16));
#endif

#if defined(TRX_RIDGE) && !defined(TRX_WAVE)
#error "ridge certificates require independent cavities on a cooperative grid"
#endif

#ifdef TRX_ROUND_VOTE
#if !defined(TRX_WAVE) || !defined(TRX_RIDGE) || !defined(TRX_WIDE)
#error "round votes require the wide cooperative constructor and ridge certificates"
#endif
#include "cell_vote.cuh"
#endif

#ifdef TRX_HINTS
#include "hints.cuh"
#ifdef TRX_PACKED_HINTS
#include "packed_hints.cuh"
#endif
#endif

#ifdef TRX_AUDIT
// Count only completed searches. Validate all links after every edit,
// including the last one. The timed binary has neither exhaustive pass.
static __device__ Hint local_counts[6];
// Count every fallback to a full scan, including proposals outside
// the sampled sign checks and proposals that lose the election.
static __device__ Hint scan_counts[3];

__device__ unsigned check_links(const uint4 *mesh, const unsigned *links, unsigned size,
                                unsigned block = 0, unsigned stride = 1) {
    for (unsigned i = block*blockDim.x+threadIdx.x; i < size; i += stride*blockDim.x) {
        if (mesh[i].w == dead) continue;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned b = links[4*i+k];
            if (b >= 4*size || mesh[b/4].w == dead || links[b] != 4*i+k ||
                (oriented_key(face(mesh[i],k)) ^ oriented_key(face(mesh[b/4],b%4))) != reversed)
                return topology;
        }
    }
    return 0;
}

// Widen the actual input bits, including weights. A zero is inconclusive.
template<class T>
__device__ int recheck(const T *p, uint4 t, unsigned q, bool weighted) {
    unsigned k = far_slot(t);
    uint3 f = k < 4 ? face(t,k) : face(t,3);
    unsigned ids[] = {q, f.x, f.y, f.z, k < 4 ? q : t.w};
    double data[20];
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = 0; j < 4; ++j) data[4*i+j] = p[4*ids[i]+j];
    if (k < 4) return side(data,make_uint3(1,2,3),0);
    unsigned local[] = {0,1,2,3,4};
    unsigned sign = trx_power(data,local,weighted);
    return sign == 2 ? -1 : int(sign);
}
#endif

// Each new side contains q. Pair it by the opposite edge of the cone.
// The low bits identify the first owner. Even malformed input has fewer
// proposals than buckets, so linear probing cannot exhaust the table.
constexpr unsigned slot_bits = buckets == 512 ? 9 : 10;
constexpr unsigned max_cone = (buckets-1)/3;
static_assert((1u << slot_bits) == buckets && 3 * max_cone < buckets);
static_assert(2*site_bits + slot_bits <= 3*site_bits);

__device__ unsigned pair_side(Key *table, uint3 f, unsigned q, unsigned slot) {
    unsigned a = f.x, b = f.y == q ? f.z : f.y;
    unsigned edge = (min(a,b) << site_bits) | max(a,b);
    unsigned parity = (f.x > f.y) ^ (f.x > f.z) ^ (f.y > f.z);
    Key word = (Key(edge) << slot_bits) | slot | (parity ? reversed : 0);
    for (unsigned i = (edge * 2654435769u) >> (32-slot_bits); ; i = (i+1) % buckets) {
        Key old = atomicCAS(table+i,Key(0),word);
        if (!old) return buckets;
        if (((old & (reversed-1)) >> slot_bits) == edge) {
            if (!((old ^ word) & reversed) || (atomicOr(table+i,paired) & paired))
                return buckets+1;
            return old & (buckets-1);
        }
    }
}

#ifdef TRX_BLOCK_MARKS
#include "block_marks.cuh"
#endif

// One block proposes a cavity without modifying the mesh. All returned
// indices refer to this snapshot, even if a concurrent proposal loses.
template<class T, bool Mixed>
__device__ bool propose_cavity(const T *p, unsigned n, bool weighted, unsigned q,
                               unsigned stamp, const uint4 *mesh, unsigned size,
                               Frame *s, const unsigned *links, unsigned *marks,
                               const Hint *seeds, const Hint *hints, const unsigned *slots,
                               unsigned *removed, unsigned *boundary, unsigned &holes,
                               unsigned &made, bool inspect) {
    unsigned tid = threadIdx.x;
#ifdef TRX_WIDE
    auto incident = [&](unsigned v) {
#ifdef TRX_ROUND_VOTE
        if constexpr (std::is_same_v<T,double>) return unsigned(hints[v]) & cell_mask;
#endif
        return slots[v];
    };
#else
    auto incident = [&](unsigned v) { return unsigned(hints[v] & 65535); };
#endif
#ifdef TRX_BLOCK_MARKS
    auto &table = block_scratch().visits;
    table.clear();
#endif
    __shared__ unsigned count, added;
#ifdef TRX_STAR
    __shared__ Hint closest;
    __shared__ unsigned star[cavity], length;
#endif
    if (!tid) {
        count = added = 0;
#ifdef TRX_STAR
        closest = ~Hint(0);
        length = 0;
#endif
    }
    unsigned bad = 0;
    unsigned near = n;
#ifdef TRX_HINTS
#ifdef TRX_NEIGHBORS
    // Four lanes per candidate cover the incident cell and the three
    // neighbors across faces containing the candidate vertex.
    static_assert(TRX_HINTS <= 32);
    Hint candidate = tid/4 < TRX_HINTS ? seeds[q*TRX_HINTS+tid/4] : ~Hint(0);
#else
    Hint candidate = tid < TRX_HINTS ? seeds[q*TRX_HINTS+tid] : ~Hint(0);
#endif
    if (tid == 0 && candidate == ~Hint(0)) bad |= duplicate;
    near = unsigned(candidate);
#else
    T best = 0;
    // Use the existing coincidence scan to choose one hint per lane.
    // Distance affects only the starting set, never a predicate.
    for (unsigned i = tid; i < q; i += blockDim.x) {
        T x = p[4*i]-p[4*q], y = p[4*i+1]-p[4*q+1], z = p[4*i+2]-p[4*q+2];
        if (x == 0 && y == 0 && z == 0) bad |= duplicate;
        T d = x*x + y*y + z*z;
        if (near == n || d < best) {
            near = i;
            best = d;
        }
    }
#ifdef TRX_STAR
    Hint candidate = (Hint(__float_as_uint(float(best))) << 32) | near;
#endif
#endif
    if (failed(s,bad)) return false;
#ifdef TRX_BLOCK_MARKS
    constexpr unsigned epoch = 1;
#else
    // Epochs survive kernel cuts. Atomic max preserves a concurrent hit.
    unsigned epoch = 4*stamp;
#endif
    auto visit = [&](unsigned i, bool around = false, bool scan = false) {
        if (i >= size) { bad |= topology; return; }
#ifdef TRX_EARLY_READ
        // Mesh cells are immutable throughout proposal. Issue the load
        // before the visited-table lookup, after checking the index.
        uint4 t = mesh[i];
#endif
#ifdef TRX_BLOCK_MARKS
        unsigned slot = 0;
        unsigned old = scan ? table.state(i) : table.touch(i,around,slot,bad);
#else
        unsigned old = atomicMax(marks+i,epoch+unsigned(around));
#endif
#ifdef TRX_STAR
        // Bit 1 denotes a conflict. Bit 0 records
        // the star frontier separately from the search predicate.
        if (around && old <= epoch) {
            unsigned pos = atomicAdd(&length,1u);
            if (pos < cavity) star[pos] = i;
        }
#endif
        if (old >= epoch) return;
#ifndef TRX_EARLY_READ
        uint4 t = mesh[i];
#endif
        if (t.w == dead) return;
        unsigned k = far_slot(t);
        bool hit;
        if (k < 4) {
            int v = side(p,face(t,k),q);
            if (!v) bad |= flat;
            hit = v > 0;
        } else {
            unsigned v = power<T,Mixed>(p,t,q,weighted,s);
            if (!v) bad |= uncertain;
            hit = v == 1;
        }
        if (hit) {
#ifdef TRX_BLOCK_MARKS
            if (!scan) atomicOr(table.tags+slot,2u);
#else
            atomicMax(marks+i,epoch+2);
#endif
            unsigned slot = atomicAdd(&count,1u);
            if (slot < cavity) removed[slot] = i;
            else bad |= overflow;
        }
    };
    if (near < n) {
        unsigned i = incident(near);
        // A formerly visible vertex may have lost its entire star.
        uint4 t = mesh[i];
        if (t.w != dead && (t.x == near || t.y == near || t.z == near || t.w == near)) {
#ifdef TRX_NEIGHBORS
            unsigned k = tid%4;
            uint3 f = face(t,k);
            if (f.x == near || f.y == near || f.z == near)
                i = links[4*i+k]/4;
#endif
            visit(i);
        }
#ifdef TRX_WAVE
        // An earlier site can still be pending in a different block.
        else near = n;
#endif
    }
    if (failed(s,bad)) return false;
    unsigned end_hit = count;
    __syncthreads();
#ifdef TRX_STAR
    if (!end_hit) {
        // A rounded distance is sufficient to choose where to look.
#ifdef TRX_NEIGHBORS
        if (tid%4 == 0 && near < n)
#else
        if (near < n)
#endif
            atomicMin(&closest,candidate);
        __syncthreads();
        unsigned v = unsigned(closest);
        if (!tid && v < n) {
            unsigned i = incident(v);
            uint4 t = mesh[i];
            if (t.w != dead && (t.x == v || t.y == v || t.z == v || t.w == v))
                visit(i,true);
        }
        if (failed(s,bad)) return false;
        unsigned lo = 0, hi = length;
        __syncthreads();
        // Cross only faces containing v. Even if the star overflows,
        // a hit seeds the normal flood. A miss still forces a full scan.
        while (lo < hi && hi <= cavity) {
            for (unsigned j = 4*lo+tid; j < 4*hi; j += blockDim.x) {
                unsigned i = star[j/4];
                uint3 f = face(mesh[i],j%4);
                if (f.x == v || f.y == v || f.z == v) visit(links[4*i+j%4]/4,true);
            }
            if (failed(s,bad)) return false;
            lo = hi;
            hi = length;
            end_hit = count;
            __syncthreads();
            if (end_hit) break;
        }
#ifdef TRX_STAR_SHELL
        // A complete small star with no conflict has one untested
        // direction per incident cell. Cross the face opposite v once
        // before falling back to the full scan. Keep the same predicate
        // and let the usual flood expand every hit.
        constexpr unsigned shell_limit = 128;
        static_assert(4*TRX_HINTS + 2*shell_limit + 4*cavity + 4 < BlockMarks::count);
        if (!end_hit && hi && hi <= shell_limit) {
            for (unsigned j = tid; j < hi; j += blockDim.x) {
                unsigned i = star[j];
                uint4 t = mesh[i];
                unsigned k = t.x == v ? 0 : t.y == v ? 1 : t.z == v ? 2 : 3;
                if (k == 3 && t.w != v) bad |= topology;
                else visit(links[4*i+k]/4);
            }
            if (failed(s,bad)) return false;
            end_hit = count;
            __syncthreads();
        }
#endif
    }
#endif
    if (!end_hit) {
#ifdef TRX_AUDIT
        if (!tid) {
            atomicAdd(scan_counts,1ULL);
            atomicAdd(scan_counts+1,Hint(size));
            atomicMax(scan_counts+2,(Hint(size) << 32) | q);
        }
#endif
        // Absence of an initial hit does not certify a hidden site.
        for (unsigned i = tid; i < size; i += blockDim.x) visit(i,false,true);
        if (failed(s,bad)) return false;
#ifdef TRX_BLOCK_MARKS
        // The scan has exclusive ownership by index. Publish only its
        // conflicts, after every reader has finished with the old table.
        for (unsigned j = tid; j < count; j += blockDim.x) {
            unsigned slot;
            if (table.touch(removed[j],false,slot,bad)) bad |= topology;
            else atomicOr(table.tags+slot,2u);
        }
        if (failed(s,bad)) return false;
#endif
    } else {
        unsigned start = 0;
        while (start < end_hit) {
            for (unsigned j = 4*start+tid; j < 4*end_hit; j += blockDim.x)
                visit(links[4*removed[j/4]+j%4]/4);
            if (failed(s,bad)) return false;
            start = end_hit;
            end_hit = count;
            __syncthreads();
        }
    }
    auto mark = [&](unsigned i) {
#ifdef TRX_BLOCK_MARKS
        return table.state(i,!end_hit);
#else
        return marks[i];
#endif
    };
    holes = count;
    if (!holes && !weighted) bad |= topology;
#ifdef TRX_AUDIT
    // A full audit is quadratic. Keep all insertions up to 2,048
    // sites. Above that, check regular cuts and the final insertion.
    if (inspect) {
        if (!tid) {
            atomicAdd(local_counts,1ULL);
            if (!end_hit) atomicAdd(local_counts+1,1ULL);
            if (!holes) atomicAdd(local_counts+2,1ULL);
            atomicAdd(local_counts+5,Hint(holes));
        }
        unsigned active = 0, visited = 0;
        for (unsigned i = tid; i < size; i += blockDim.x) {
            if (mesh[i].w == dead) continue;
            active++;
            visited += mark(i) >= epoch;
            int sign = recheck(p,mesh[i],q,weighted);
            if (!sign || (sign > 0) != (mark(i) == epoch+2)) bad |= topology;
        }
        atomicAdd(local_counts+3,Hint(active));
        atomicAdd(local_counts+4,Hint(visited));
    }
#endif
    if (failed(s,bad)) return false;
    if (!holes) { made = 0; return true; }

    // Store the reciprocal slots on retained cells. Those cells cannot
    // be recycled below, even when a weighted site becomes hidden.
    for (unsigned j = tid; j < 4*holes; j += blockDim.x) {
        unsigned b = links[4*removed[j/4]+j%4];
        unsigned neighbor = mark(b/4);
        if (neighbor == epoch+2) continue;
#ifdef TRX_RIDGE
        if constexpr (std::is_same_v<T,double>) {
            // The flood must have tested both old facets at this ridge.
            // A live retained cell has epoch or epoch+1 (star visitation).
            unsigned i = removed[j/4];
            if (mark(i) != epoch+2 || neighbor < epoch || neighbor > epoch+1 ||
                mesh[b/4].w == dead || links[b] != 4*i+j%4 ||
                (oriented_key(face(mesh[i],j%4)) ^ oriented_key(face(mesh[b/4],b%4))) != reversed)
                bad |= topology;
        }
#endif
        unsigned pos = atomicAdd(&added,1u);
        if (pos < max_cone) boundary[pos] = b;
        else bad |= overflow;
    }
    if (failed(s,bad)) return false;
    made = added;
    if (!made) bad |= topology;
    return !failed(s,bad);
}

// New cells reuse holes first. 'size' is the beginning of this block's
// exclusively reserved range for any additional slots.
template<class T>
__device__ bool commit_cavity(const T *p, unsigned q, unsigned stamp, uint4 *mesh,
                              unsigned size, unsigned capacity, Frame *s,
                              unsigned *links, Hint *hints, const unsigned *removed,
                              const unsigned *boundary, unsigned holes, unsigned made) {
#ifdef TRX_BLOCK_MARKS
    auto &table = block_scratch().faces;
#else
    __shared__ Key table[buckets];
#endif
    __shared__ unsigned pairs;
    unsigned tid = threadIdx.x, bad = 0;
#ifdef TRX_ROUND_VOTE
    __shared__ Hint apex;
    Hint start = Hint(stamp)*pair_count;
    if constexpr (std::is_same_v<T,double>) { if (!tid) apex = 0; }
#endif
    if (!tid) pairs = 0;
    for (unsigned i = tid; i < buckets; i += blockDim.x) table[i] = 0;
    if (size+made > capacity+holes) bad |= overflow;
    if (failed(s,bad)) return false;
    auto index = [&](unsigned pos) {
        return pos < holes ? removed[pos] : size + pos - holes;
    };
    for (unsigned pos = tid; pos < made; pos += blockDim.x) {
        unsigned b = boundary[pos], i = index(pos);
        uint3 f = face(mesh[b/4],b%4);
        uint4 t = make_uint4(f.y,f.x,f.z,q);
        if (far_slot(t) == 4 && side(p,face(t,3),q) <= 0) bad |= flat;
        mesh[i] = t;
        links[4*i+3] = b;
        links[b] = 4*i+3;
#ifdef TRX_ROUND_VOTE
        if constexpr (std::is_same_v<T,double>) {
            // A retained vertex can receive bids from several concurrent cones.
            if (f.x != far_site) atomicMax(hints+f.x,cell_vote(f.y,f.z,i,start));
            if (f.y != far_site) atomicMax(hints+f.y,cell_vote(f.x,f.z,i,start));
            if (f.z != far_site) atomicMax(hints+f.z,cell_vote(f.x,f.y,i,start));
            // Only this block inserts q. Preserve all 48 bits of face order
            // and use the local position until the block completes its vote.
            atomicMax(&apex,((oriented_key(f) & (reversed-1)) << slot_bits) | pos);
        } else
#endif
        {
            // Choose by insertion and face, independently of allocation order.
#ifdef TRX_WIDE
            Hint key = (Hint(stamp) << 48) | (oriented_key(f) & (reversed-1));
#else
            Hint key = (Hint(q) << 46) | (Hint(oriented_key(f) & (reversed-1)) << 16) | i;
#endif
            if (f.x != far_site) atomicMax(hints+f.x,key);
            if (f.y != far_site) atomicMax(hints+f.y,key);
            if (f.z != far_site) atomicMax(hints+f.z,key);
            atomicMax(hints+q,key);
        }
    }
    for (unsigned pos = made+tid; pos < holes; pos += blockDim.x)
        mesh[removed[pos]] = make_uint4(0,0,0,dead);
    if (failed(s,bad)) return false;
#ifdef TRX_ROUND_VOTE
    if constexpr (std::is_same_v<T,double>) {
        if (!tid) hints[q] = (start << cell_bits) | index(unsigned(apex) & (buckets-1));
    }
#endif
    for (unsigned j = tid; j < 3*made; j += blockDim.x) {
        unsigned i = index(j/3);
        unsigned owner = pair_side(table,face(mesh[i],j%3),q,j);
        if (owner > buckets) bad |= topology;
        else if (owner < buckets) {
            unsigned a = 4*i+j%3, b = 4*index(owner/3)+owner%3;
            links[a] = b;
            links[b] = a;
            atomicAdd(&pairs,1u);
        }
    }
    if (failed(s,bad)) return false;
    if (2*pairs != 3*made) bad |= topology;
    return !failed(s,bad);
}

#ifdef TRX_WIDE
__device__ void publish_slots(const uint4 *mesh, const Hint *hints, unsigned *slots,
                              const unsigned *removed, unsigned holes, unsigned made,
                              unsigned size, unsigned stamp) {
    unsigned tid = threadIdx.x;
    // Four 16-bit IDs fill the key. Publish the winning cell in a
    // separate array after the vote, without truncating its index.
    for (unsigned pos = tid; pos < made; pos += blockDim.x) {
        unsigned i = pos < holes ? removed[pos] : size + pos - holes;
        uint3 f = face(mesh[i],3);
        Hint key = (Hint(stamp) << 48) | (oriented_key(f) & (reversed-1));
        if (f.x != far_site && hints[f.x] == key) slots[f.x] = i;
        if (f.y != far_site && hints[f.y] == key) slots[f.y] = i;
        if (f.z != far_site && hints[f.z] == key) slots[f.z] = i;
        unsigned q = mesh[i].w;
        if (hints[q] == key) slots[q] = i;
    }
}
#endif

template<class T, bool Mixed>
__global__ void insert(const T *points, unsigned n, bool weighted, unsigned begin,
                       unsigned end, uint4 *cells, unsigned capacity, Frame *states, void *scratch) {
    unsigned tid = threadIdx.x;
    const T *p = points + blockIdx.x * n * 4;
    uint4 *mesh = cells + blockIdx.x * capacity;
    Frame *s = states + blockIdx.x;
    auto *base = static_cast<unsigned *>(scratch);
    auto *links = base + blockIdx.x * 4 * capacity;
    auto *cache = reinterpret_cast<Hint *>(base + gridDim.x * 4 * capacity);
    auto *hints = cache + blockIdx.x * n;
    auto *after = cache + gridDim.x * n;
#ifdef TRX_HINTS
    const Hint *seeds = after + blockIdx.x * n * TRX_HINTS;
    after += gridDim.x * n * TRX_HINTS;
#endif
    auto *mark_base = reinterpret_cast<unsigned *>(after);
    auto *marks = mark_base + blockIdx.x * capacity;
#ifdef TRX_WIDE
    auto *slots = mark_base + gridDim.x * capacity + blockIdx.x * n;
#else
    unsigned *slots = nullptr;
#endif
#ifndef TRX_HINTS
    const Hint *seeds = nullptr;
#endif
    __shared__ unsigned removed[cavity], boundary[max_cone];
    if (s->failed) return;
    unsigned size = s->size;
    __syncthreads();
    if (begin == 4) {
        int sign = side(p,make_uint3(0,1,2),3);
        if (!sign) {
            if (!tid) s->failed = flat;
            return;
        }
        uint4 seed = sign > 0 ? make_uint4(0,1,2,3) : make_uint4(1,0,2,3);
        if (!tid) mesh[0] = seed;
        if (tid < 4) {
            uint3 f = face(seed,tid);
            mesh[tid+1] = make_uint4(f.y,f.x,f.z,far_site);
        }
#ifndef TRX_BLOCK_MARKS
        for (unsigned i = tid; i < capacity; i += blockDim.x) marks[i] = 0;
#endif
        for (unsigned i = tid; i < n; i += blockDim.x) {
            hints[i] = 0;
#ifdef TRX_WIDE
            slots[i] = 0;
#endif
        }
        size = 5;
        __syncthreads();
        unsigned bad = 0;
        if (tid < 20) {
            Key key = oriented_key(face(mesh[tid/4],tid%4)) ^ reversed;
            unsigned match = 20;
            for (unsigned j = 0; j < 20; ++j)
                if (oriented_key(face(mesh[j/4],j%4)) == key) match = j;
            if (match == 20) bad = topology;
            else links[tid] = match;
        }
        if (failed(s,bad)) return;
#ifdef TRX_AUDIT
        if (failed(s,check_links(mesh,links,size))) return;
#endif
    }

    for (unsigned q = begin; q < end; ++q) {
        unsigned holes, made;
        bool inspect = n <= 2048 || (q+1)%256 == 0 || q+1 == n;
        if (!propose_cavity<T,Mixed>(p,n,weighted,q,q,mesh,size,s,links,marks,seeds,
                                     hints,slots,removed,boundary,holes,made,inspect)) return;
        if (!holes) continue;
        if (!commit_cavity(p,q,q,mesh,size,capacity,s,links,hints,removed,boundary,
                            holes,made)) return;
#ifdef TRX_WIDE
#ifdef TRX_ROUND_VOTE
        if constexpr (!std::is_same_v<T,double>)
#endif
            publish_slots(mesh,hints,slots,removed,holes,made,size,q);
#endif
        if (made > holes) size += made - holes;
#ifdef TRX_AUDIT
        if (inspect && failed(s,check_links(mesh,links,size))) return;
#endif
        __syncthreads();
    }
    if (!tid) s->size = size;
}
#ifdef TRX_WAVE
#include "wave.cuh"
#endif
