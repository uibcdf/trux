// Synchronous private benchmark ABI. One owner, one device, one call in flight.
// The same mesh storage stages weights on open and packed XYZ on updates.
namespace {
struct StreamState {
    Storage mem;
    unsigned frames, sites, mode;
    bool weighted, cache, ready;
};

template<class T>
__global__ void set_weights(T *points, const T *weights, unsigned n, unsigned rows) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < rows) points[4*i+3] = weights ? weights[i%n] : T(0);
}

template<class T>
__global__ void set_positions(T *points, const T *xyz, unsigned rows) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < rows) {
        points[4*i] = xyz[3*i];
        points[4*i+1] = xyz[3*i+1];
        points[4*i+2] = xyz[3*i+2];
    }
}

template<class T, bool Mixed>
cudaError_t open_stream(StreamState &state, const void *weights) {
    unsigned n = state.sites, rows = n * state.frames;
    Storage &mem = state.mem;
    size_t extra = state.cache ? sizeof(unsigned short)*n*TRX_HINTS : 0;
    auto status = allocate<T,Mixed>(mem,state.frames,n,12*n,extra);
    if (status != cudaSuccess) return status;
    if (weights) {
        status = cudaMemcpy(mem.mesh,weights,n*sizeof(T),cudaMemcpyHostToDevice);
        if (status != cudaSuccess) return status;
    }
    set_weights<<<(rows+127)/128,128>>>(reinterpret_cast<T *>(mem.points),
        weights ? reinterpret_cast<const T *>(mem.mesh) : nullptr,n,rows);
    status = cudaGetLastError();
    return status == cudaSuccess ? cudaStreamSynchronize(nullptr) : status;
}

template<class T, bool Mixed>
cudaError_t update_stream(StreamState &state, const void *xyz, unsigned batch,
                          unsigned step, unsigned *meta, uint4 *out) {
    const Storage &mem = state.mem;
    unsigned rows = batch*state.sites;
    auto status = cudaMemcpy(mem.mesh,xyz,3*rows*sizeof(T),cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    set_positions<<<(rows+127)/128,128>>>(reinterpret_cast<T *>(mem.points),
                                           reinterpret_cast<const T *>(mem.mesh),rows);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    status = compute<T,Mixed>(mem,batch,state.sites,state.weighted,step,12*state.sites,
                              meta,out,state.ready);
    if (status == cudaSuccess && state.cache && !state.ready && !meta[0]) {
        // Packing overwrites the link array only. Keep the first frame's
        // candidates in an independent tail, also for shorter later chunks.
        auto *hints = reinterpret_cast<const Hint *>(mem.dense + 12*rows);
        unsigned count = state.sites*TRX_HINTS;
        save_candidates<<<(count+127)/128,128>>>(hints+rows,state.sites,mem.ids);
        status = cudaGetLastError();
        if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
        state.ready = status == cudaSuccess;
    }
    return status;
}
} // namespace

extern "C" const char *trx_stream_open(const unsigned char *uuid, unsigned batch,
    unsigned n, unsigned mode, const void *weights, unsigned cache, void **handle, size_t *bytes) {
    if (!handle || !bytes || !uuid || !batch || batch > 256 || n < 4 || n > max_sites ||
        batch*n > 262144 || mode > 2 || cache > 1) return "invalid stream configuration";
    if (const char *error = select_device(uuid,batch)) return error;
    auto *state = new(std::nothrow) StreamState{{},batch,n,mode,weights != nullptr,cache != 0,false};
    if (!state) return "host allocation failure";
    auto init = mode == 0 ? open_stream<float,false> :
                mode == 1 ? open_stream<double,false> : open_stream<double,true>;
    auto status = init(*state,weights);
    if (status != cudaSuccess) {
        if (state->mem.points) cudaFree(state->mem.points);
        delete state;
        return cudaGetErrorString(status);
    }
    *bytes = state->mem.bytes;
    *handle = state;
    return nullptr;
}

extern "C" const char *trx_stream_update(void *handle, const void *xyz, unsigned batch,
    unsigned step, unsigned *meta, uint4 *out) {
    auto *state = static_cast<StreamState *>(handle);
    if (!state || !xyz || !meta || !out || !batch || batch > state->frames ||
        !step || step > state->sites) return "invalid stream update";
    auto run = state->mode == 0 ? update_stream<float,false> :
               state->mode == 1 ? update_stream<double,false> : update_stream<double,true>;
    auto status = run(*state,xyz,batch,step,meta,out);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" const char *trx_stream_close(void *handle) {
    auto *state = static_cast<StreamState *>(handle);
    if (!state) return nullptr;
    auto status = cudaFree(state->mem.points);
    delete state;
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
