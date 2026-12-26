// Diagnostic entry point for the one-frame compactor, including tails
// and states that the ordinary constructor does not publish.
#include "resident.cu"

#ifndef TRX_PACK_ONE
#error "requires the one-frame compactor"
#endif

extern "C" int live_pack(const uint4 *cells, unsigned size, unsigned capacity,
                         unsigned failed, uint4 *out, unsigned *header) {
    if (!capacity || size > capacity || capacity > 12*max_sites) return -1;
    constexpr size_t meta = sizeof(Frame) + sizeof(unsigned);
    size_t bytes = sizeof(uint4)*capacity;
    uint4 *input = nullptr;
    auto status = cudaMalloc(&input, 2*bytes + meta);
    if (status != cudaSuccess) return status;
    uint4 *dest = input + capacity;
    Frame *state = reinterpret_cast<Frame *>(dest + capacity);
    unsigned *total = reinterpret_cast<unsigned *>(state + 1);
    unsigned initial[] = {failed, size, 0, 0, 0, 0};
    status = cudaMemcpy(input, cells, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemset(dest, 0xff, bytes);
    if (status == cudaSuccess) status = cudaMemcpy(state, initial, meta, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        pack_one<<<(capacity+127)/128,128>>>(input, state, total, dest, nullptr, 0);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        finish_one<<<1,1>>>(state, total);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaMemcpy(header, state, meta, cudaMemcpyDeviceToHost);
    if (status == cudaSuccess) status = cudaMemcpy(out, dest, bytes, cudaMemcpyDeviceToHost);
    auto released = cudaFree(input);
    return status == cudaSuccess ? released : status;
}
