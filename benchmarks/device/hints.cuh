// Each query owns a warp. The input is immutable, so all queries can
// inspect their prefixes before mesh construction starts. Only the site
// numbers survive edits. Resolve their incident cells at insertion time.
static_assert(TRX_HINTS >= 1 && TRX_HINTS <= 32 && !(TRX_HINTS & (TRX_HINTS-1)));

template<class T>
__global__ void prepare_hints(const T *points, unsigned total, unsigned n, Hint *seeds) {
    unsigned row = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (row >= total) return;
    unsigned q = row%n;
    if (q < 4) return;
    const T *p = points + 4*(row-q);
    Hint candidate = ~Hint(0);
    bool same = false;
    for (unsigned i = lane; i < q; i += 32) {
        T x = p[4*i]-p[4*q], y = p[4*i+1]-p[4*q+1], z = p[4*i+2]-p[4*q+2];
        same |= x == 0 && y == 0 && z == 0;
        // Rounded distances only rank candidates. Coincidence always
        // compares the original differences, even if the norm underflows.
        T d = x*x + y*y + z*z;
        Hint key = (Hint(__float_as_uint(float(d))) << 32) | i;
        candidate = min(candidate,key);
    }
    for (unsigned step = 16; step >= TRX_HINTS; step >>= 1)
        candidate = min(candidate,__shfl_xor_sync(~0u,candidate,step));
    if (__any_sync(~0u,same)) candidate = ~Hint(0);
    // Lane zero always has site 0 in its prefix unless a duplicate
    // invalidated the whole row. Other lanes may have empty prefixes.
    if (lane < TRX_HINTS) seeds[row*TRX_HINTS+lane] = candidate;
}

// Cache only earlier site IDs. The mesh, weights and candidate distances
// do not live in this cache. No entry is needed for the four seed sites.
__global__ void save_candidates(const Hint *seeds, unsigned n, unsigned short *ids) {
    unsigned j = blockIdx.x*blockDim.x + threadIdx.x + 4*TRX_HINTS;
    if (j < n*TRX_HINTS) ids[j] = static_cast<unsigned short>(seeds[j]);
}

// The ordinary prefix scan detects coincidences as it goes. Reusing site
// IDs bypasses that scan, so rebuild a per-frame table from the new bits.
// Hash collisions only affect probing. Verify equality in input precision.
template<class T>
__global__ void check_duplicates(const T *points, unsigned rows, unsigned n,
                                 unsigned *table, Frame *frames) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const T *p = points + 4*i;
    unsigned h = 2166136261u;
    for (unsigned j = 0; j < 3; ++j) {
        unsigned word = p[j] == 0 ? 0 : __float_as_uint(float(p[j]));
        h = (h ^ word)*16777619u;
    }
    h ^= h >> 16;
    unsigned *slots = table + (i/n)*(2*n);
    // At most n occupied positions in 2*n slots, including simultaneous inserts.
    for (unsigned k = h%(2*n); ; k = k+1 == 2*n ? 0 : k+1) {
        unsigned old = atomicCAS(slots+k,~0u,i);
        if (old == ~0u) break;
        const T *q = points + 4*old;
        if (p[0] == q[0] && p[1] == q[1] && p[2] == q[2]) {
            atomicOr(&frames[i/n].failed,duplicate);
            break;
        }
    }
}

template<class T>
__global__ void reuse_candidates(const T *points, unsigned rows, unsigned n,
                                const unsigned short *ids, Hint *seeds) {
    unsigned j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j >= rows*TRX_HINTS) return;
    unsigned row = j/TRX_HINTS, q = row%n;
    if (q < 4) return;
    unsigned v = ids[j%(n*TRX_HINTS)];
    Hint key = ~Hint(0);
    if (v < q) {
        const T *p = points + 4*(row-q);
        T x = p[4*v]-p[4*q], y = p[4*v+1]-p[4*q+1], z = p[4*v+2]-p[4*q+2];
        key = (Hint(__float_as_uint(float(x*x+y*y+z*z))) << 32) | v;
    }
    seeds[j] = key;
}
