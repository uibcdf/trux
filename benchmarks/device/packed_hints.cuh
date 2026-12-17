// Each warp ranks earlier IDs for a tile of consecutive queries. These
// float positions are hints only. Resolve coincidence on the original bits.
static_assert(TRX_PACKED_HINTS == 1 || TRX_PACKED_HINTS == 4);

template<class T>
__global__ void pack_positions(const T *points, unsigned rows, float4 *xyz) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < rows)
        xyz[i] = make_float4(float(points[4*i]),float(points[4*i+1]),float(points[4*i+2]),0.f);
}

template<class T>
__global__ void rank_positions(const T *points, const float4 *xyz, unsigned n, Hint *seeds) {
    constexpr unsigned width = TRX_PACKED_HINTS;
    unsigned begin = (blockIdx.x*4 + threadIdx.x/32)*width + 4;
    if (begin >= n) return;
    unsigned lane = threadIdx.x%32, frame = blockIdx.y*n;
    const T *p = points + 4*frame;
    xyz += frame;
    seeds += frame*TRX_HINTS;
    float4 query[width];
    Hint best[width];
    bool same[width];
    #pragma unroll
    for (unsigned j=0; j<width; ++j) {
        query[j] = xyz[min(begin+j,n-1)];
        best[j] = ~Hint(0);
        same[j] = false;
    }
    for (unsigned i=lane; i<min(begin+width-1,n); i+=32) {
        float4 v = xyz[i];
        #pragma unroll
        for (unsigned j=0; j<width; ++j) {
            unsigned q = begin+j;
            if (i >= q || q >= n) continue;
            float x = v.x-query[j].x, y = v.y-query[j].y, z = v.z-query[j].z;
            if (x == 0 && y == 0 && z == 0)
                same[j] |= p[4*i] == p[4*q] && p[4*i+1] == p[4*q+1] && p[4*i+2] == p[4*q+2];
            Hint key = (Hint(__float_as_uint(x*x+y*y+z*z)) << 32) | i;
            best[j] = min(best[j],key);
        }
    }
    #pragma unroll
    for (unsigned j=0; j<width; ++j) {
        Hint candidate = best[j];
        for (unsigned step=16; step>=TRX_HINTS; step>>=1)
            candidate = min(candidate,__shfl_xor_sync(~0u,candidate,step));
        if (__any_sync(~0u,same[j])) candidate = ~Hint(0);
        if (lane < TRX_HINTS && begin+j < n)
            seeds[(begin+j)*TRX_HINTS+lane] = candidate;
    }
}
