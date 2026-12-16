// The SYCL experiment explicitly targets the same NVIDIA GPU as CUDA.
// Verify the physical device before creating a queue. The predicate
// itself and the SYCL submission code do not require vendor intrinsics.
#include <cuda_runtime.h>
#ifdef TRX_SYCL
#include <sycl/sycl.hpp>
#endif
#include "power.h"

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

static void select_device(const unsigned char *uuid) {
    int count = 0;
    check(cudaGetDeviceCount(&count));
    require(count == 1, "expose exactly one CUDA device");
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    require(!std::memcmp(uuid, props.uuid.bytes, 16), "unexpected CUDA device");
    require(props.major >= 2, "double precision unavailable");
}

#ifdef TRX_SYCL
constexpr auto backend = "sycl";
struct Device {
    sycl::queue stream;
    double *p;
    unsigned *ids;
    unsigned char *out;

    Device(size_t sites, size_t queries, const char *)
        : stream(sycl::gpu_selector_v,
                 [](sycl::exception_list errors) {
                     for (auto &e : errors) std::rethrow_exception(e);
                 }, sycl::property::queue::in_order{}) {
        auto device = stream.get_device();
        require(device.get_backend() == sycl::backend::cuda && device.has(sycl::aspect::fp64),
                "expected SYCL on CUDA with FP64");
        p = sycl::malloc_device<double>(4 * sites, stream);
        ids = sycl::malloc_device<unsigned>(5 * queries, stream);
        out = sycl::malloc_device<unsigned char>(queries, stream);
        require(p && ids && out, "SYCL allocation");
    }
    void points(const double *src, size_t n) { stream.memcpy(p, src, n*32); }
    void queries(const unsigned *src, size_t n) { stream.memcpy(ids, src, n*20); }
    void download(unsigned char *dst, size_t n) { stream.memcpy(dst, out, n); }
    void run(unsigned n, unsigned weighted) {
        auto xyz = p;
        auto q = ids;
        auto signs = out;
        stream.parallel_for(sycl::nd_range<1>{sycl::range<1>(padded(n)), sycl::range<1>(block)},
            [=](sycl::nd_item<1> item) {
                auto i = item.get_global_linear_id();
                if (i < n) signs[i] = trx_power(xyz, q + 5*i, weighted);
            });
    }
    void wait() { stream.wait_and_throw(); }
    void close() {
        sycl::free(out, stream);
        sycl::free(ids, stream);
        sycl::free(p, stream);
    }
};
#else
#if defined(TRX_PROBE) || defined(TRX_MIXED)
namespace narrow {
#define TRX_NARROW
#include "power.h"
#undef TRX_NARROW
}
#ifdef TRX_MIXED
constexpr auto backend = "mixed";
#else
constexpr auto backend = "probe";
#endif
#elif defined(TRX_SINGLE)
constexpr auto backend = "single";
#else
constexpr auto backend = "cuda";
#endif
__global__ void classify(const TrxInput *p, const unsigned *ids, unsigned char *out,
                         unsigned n, unsigned weighted) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
#if defined(TRX_PROBE) || defined(TRX_MIXED)
    auto sign = narrow::trx_power(p, ids + 5*i, weighted);
#ifdef TRX_MIXED
    if (!sign) sign = trx_power(p, ids + 5*i, weighted);
#endif
    out[i] = sign;
#else
    out[i] = trx_power(p, ids + 5*i, weighted);
#endif
}

struct Device {
    TrxInput *p;
    unsigned *ids;
    unsigned char *out;
    cudaStream_t stream;
    Device(size_t sites, size_t count, const char *) {
        check(cudaStreamCreate(&stream));
        check(cudaMalloc(&p, sites*4*sizeof(TrxInput)));
        check(cudaMalloc(&ids, count*20));
        check(cudaMalloc(&out, count));
    }
    void points(const TrxInput *src, size_t n) {
        check(cudaMemcpyAsync(p, src, n*4*sizeof(TrxInput), cudaMemcpyHostToDevice, stream));
    }
    void queries(const unsigned *src, size_t n) {
        check(cudaMemcpyAsync(ids, src, n*20, cudaMemcpyHostToDevice, stream));
    }
    void download(unsigned char *dst, size_t n) {
        check(cudaMemcpyAsync(dst, out, n, cudaMemcpyDeviceToHost, stream));
    }
    void run(unsigned n, unsigned weighted) {
        classify<<<padded(n)/block,block,0,stream>>>(p,ids,out,n,weighted);
        check(cudaGetLastError());
    }
    void wait() { check(cudaStreamSynchronize(stream)); }
    void close() {
        check(cudaFree(out));
        check(cudaFree(ids));
        check(cudaFree(p));
        check(cudaStreamDestroy(stream));
    }
};
#endif
