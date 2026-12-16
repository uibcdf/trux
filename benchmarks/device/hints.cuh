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
