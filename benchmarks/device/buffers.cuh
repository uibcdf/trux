// Pinned inputs and results share their slot. Only the transfer streams
// are independent. Mesh construction stays ordered on the default stream.
struct Transfer {
    cudaStream_t io;
    cudaEvent_t sent, packed;
    uint4 *host, *device;
    unsigned *meta;
    unsigned count;
};

inline void keep_error(cudaError_t &status, cudaError_t other) {
    if (status == cudaSuccess) status = other;
}

cudaError_t release_buffers(Transfer *slots) {
    cudaError_t status = cudaSuccess;
    for (unsigned i = 0; i < 2; ++i) {
        Transfer &a = slots[i];
        if (a.count) {
            keep_error(status,cudaStreamSynchronize(nullptr));
            keep_error(status,cudaStreamSynchronize(a.io));
        }
        if (a.io) keep_error(status,cudaStreamDestroy(a.io));
        if (a.sent) keep_error(status,cudaEventDestroy(a.sent));
        if (a.packed) keep_error(status,cudaEventDestroy(a.packed));
        if (a.host) keep_error(status,cudaFreeHost(a.host));
        if (a.device) keep_error(status,cudaFree(a.device));
        a = {};
    }
    return status;
}

cudaError_t create_buffer(Transfer &a, size_t data, size_t header) {
    auto status = cudaStreamCreateWithFlags(&a.io,cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&a.sent,cudaEventDisableTiming);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&a.packed,cudaEventDisableTiming);
    if (status == cudaSuccess) status = cudaMalloc(&a.device,data);
    if (status == cudaSuccess) status = cudaMallocHost(&a.host,data+header);
    if (status == cudaSuccess) a.meta = reinterpret_cast<unsigned *>(a.host + data/sizeof(uint4));
    return status;
}
