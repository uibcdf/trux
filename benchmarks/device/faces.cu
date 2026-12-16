// Standalone benchmark. One verified GPU per process. Reuse capacity
// across inputs, refreshing every active element on each call.
// The caller supplies validated TetraRex cells with reciprocal neighbors.
#include <cuda_runtime.h>
#include <cstring>

#define TRX_CUDA
#include "power.h"
namespace narrow {
#define TRX_NARROW
#include "power.h"
#undef TRX_NARROW
}

namespace {
constexpr unsigned block = 128;
double *xyz = nullptr;
uint4 *cells = nullptr;
int *peers = nullptr;
unsigned char *out = nullptr;
unsigned sites = 0, rows = 0;

__device__ unsigned fold(uint4 a) {
    return a.x ^ a.y ^ a.z ^ a.w;
}

template<bool mixed>
__global__ void faces(const double *p, const uint4 *c, const int *n,
                      unsigned char *result, unsigned size, unsigned count, unsigned weighted) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4*count) return;
    unsigned i = idx/4;
    int j = n[idx];
    if (j <= static_cast<int>(i)) {
        result[idx] = 255;
        return;
    }
    if (static_cast<unsigned>(j) >= count) {
        result[idx] = 254;
        return;
    }
    uint4 a = c[i];
    // The three shared vertex IDs cancel in the XOR of both rows.
    // Cancel the current opposite vertex to leave the other site's ID.
    unsigned own = idx%4 == 0 ? a.x : idx%4 == 1 ? a.y : idx%4 == 2 ? a.z : a.w;
    unsigned q = fold(a) ^ fold(c[j]) ^ own;
    if (q >= size || a.x >= size || a.y >= size || a.z >= size || a.w >= size) {
        result[idx] = 254;
        return;
    }
    unsigned ids[] = {a.x,a.y,a.z,a.w,q};
    unsigned char sign = mixed ? narrow::trx_power(p,ids,weighted) : 0;
    if (!sign) sign = trx_power(p,ids,weighted);
    result[idx] = sign;
}
}

#define CHECK(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) return int(rc); } while (0)

extern "C" int start_faces(const unsigned char *uuid, unsigned size, unsigned count) {
    if (sites || size < 5 || size > 40000 || !count || count > 600000) return -1;
    int devices;
    CHECK(cudaGetDeviceCount(&devices));
    if (devices != 1) return -2;
    cudaDeviceProp props{};
    CHECK(cudaGetDeviceProperties(&props,0));
    if (std::memcmp(uuid, props.uuid.bytes, 16) || props.major < 2) return -3;
    sites = size;
    rows = count;
    CHECK(cudaMalloc(&xyz,sites*32));
    CHECK(cudaMalloc(&cells,rows*16));
    CHECK(cudaMalloc(&peers,rows*16));
    CHECK(cudaMalloc(&out,rows*4));
    return 0;
}

extern "C" int check_faces(const double *p, const int *c, const int *n, unsigned char *dst,
                           unsigned size, unsigned count, unsigned weighted, unsigned mixed) {
    if (!out || size < 5 || size > sites || !count || count > rows || weighted > 1 || mixed > 1) return -4;
    CHECK(cudaMemcpy(xyz,p,size*32,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(cells,c,count*16,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(peers,n,count*16,cudaMemcpyHostToDevice));
    unsigned blocks = (count*4+block-1)/block;
    if (mixed) faces<true><<<blocks,block>>>(xyz,cells,peers,out,size,count,weighted);
    else faces<false><<<blocks,block>>>(xyz,cells,peers,out,size,count,weighted);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(dst,out,count*4,cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int close_faces() {
    CHECK(cudaFree(out));
    CHECK(cudaFree(peers));
    CHECK(cudaFree(cells));
    CHECK(cudaFree(xyz));
    out = nullptr;
    peers = nullptr;
    cells = nullptr;
    xyz = nullptr;
    sites = rows = 0;
    return 0;
}
