// Synchronous private benchmark ABI. One owner, one device, one call in flight.
// The same mesh storage stages weights on open and packed XYZ on updates.
namespace {
#include "buffers.cuh"

struct StreamState {
    Storage mem;
    unsigned frames, sites, mode;
    bool weighted, cache, ready;
    Transfer slots[2]{};
    bool compact = false;
};

template<class T>
__global__ void set_weights(T *points, const T *weights, unsigned n, unsigned rows,
                            const unsigned short *order) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < rows) points[4*i+3] = weights ? weights[order ? order[i%n] : i%n] : T(0);
}

template<class T>
__global__ void set_positions(T *points, const T *xyz, unsigned rows, unsigned n,
                              const unsigned short *order) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < rows) {
        unsigned j = i;
        if (order) {
            unsigned k = i % n;
            j = i - k + order[k];
        }
        points[4*i] = xyz[3*j];
        points[4*i+1] = xyz[3*j+1];
        points[4*i+2] = xyz[3*j+2];
    }
}

template<class T, bool Mixed>
cudaError_t open_stream(StreamState &state, const void *weights, const unsigned short *order) {
    unsigned n = state.sites, rows = n * state.frames;
    Storage &mem = state.mem;
    size_t extra = state.cache ? sizeof(unsigned short)*n*TRX_HINTS : 0;
    // Cache IDs and the optional internal-to-caller map have disjoint
    // tails, shared by every frame and independent of active batch size.
    auto status = allocate<T,Mixed>(mem,state.frames,n,12*n,
                                     extra + (order ? n*sizeof(*order) : 0));
    if (status != cudaSuccess) return status;
    if (order) {
        auto *map = mem.ids + extra/sizeof(*order);
        status = cudaMemcpy(map,order,n*sizeof(*order),cudaMemcpyHostToDevice);
        if (status != cudaSuccess) return status;
        mem.order = map;
    }
    if (weights) {
        status = cudaMemcpy(mem.mesh,weights,n*sizeof(T),cudaMemcpyHostToDevice);
        if (status != cudaSuccess) return status;
    }
    set_weights<<<(rows+127)/128,128>>>(reinterpret_cast<T *>(mem.points),
        weights ? reinterpret_cast<const T *>(mem.mesh) : nullptr,n,rows,mem.order);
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
                                           reinterpret_cast<const T *>(mem.mesh),rows,state.sites,mem.order);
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
template<class T, bool Mixed>
cudaError_t submit_buffer(StreamState &state, Transfer &slot, const void *xyz,
                          unsigned batch, unsigned step) {
    const Storage &mem = state.mem;
    unsigned n = state.sites, rows = n*batch;
    size_t bytes = 3*rows*sizeof(T);
    slot.count = batch;
    std::memcpy(slot.host,xyz,bytes);
    auto status = cudaMemcpyAsync(slot.device,slot.host,bytes,cudaMemcpyHostToDevice,slot.io);
    if (status == cudaSuccess) status = cudaEventRecord(slot.sent,slot.io);
    if (status == cudaSuccess) status = cudaStreamWaitEvent(nullptr,slot.sent);
    if (status != cudaSuccess) return status;
    set_positions<<<(rows+127)/128,128>>>(reinterpret_cast<T *>(mem.points),
                                           reinterpret_cast<const T *>(slot.device),rows,n,mem.order);
    status = cudaGetLastError();
    if (status == cudaSuccess) {
        if (state.compact)
            status = enqueue<T,Mixed>(mem,batch,n,state.weighted,step,12*n,
                                      reinterpret_cast<ushort4 *>(slot.device),state.ready);
        else
            status = enqueue<T,Mixed>(mem,batch,n,state.weighted,step,12*n,slot.device,state.ready);
    }
    // Keep the small header per slot before another batch reuses mem.frames.
    size_t header = sizeof(Frame)*batch+sizeof(unsigned);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(slot.meta,mem.frames,header,cudaMemcpyDeviceToHost);
    if (status == cudaSuccess) status = cudaEventRecord(slot.packed);
    return status;
}
} // namespace

extern "C" const char *trx_stream_open_ordered(const unsigned char *uuid, unsigned batch,
    unsigned n, unsigned mode, const void *weights, unsigned cache, void **handle, size_t *bytes,
    const unsigned short *order) {
    if (!handle || !bytes || !uuid || !batch || batch > 256 || n < 4 || n > max_sites ||
        batch*n > 262144 || mode > 2 || cache > 1) return "invalid stream configuration";
    if (order) {
        unsigned char seen[max_sites]{};
        for (unsigned i = 0; i < n; ++i) {
            unsigned v = order[i];
            if (v >= n || (i < 4 && v != i) || seen[v]) return "invalid site order";
            seen[v] = 1;
        }
    }
    if (const char *error = select_device(uuid,batch)) return error;
    auto *state = new(std::nothrow) StreamState{{},batch,n,mode,weights != nullptr,cache != 0,false};
    if (!state) return "host allocation failure";
    auto init = mode == 0 ? open_stream<float,false> :
                mode == 1 ? open_stream<double,false> : open_stream<double,true>;
    auto status = init(*state,weights,order);
    if (status != cudaSuccess) {
        if (state->mem.points) cudaFree(state->mem.points);
        delete state;
        return cudaGetErrorString(status);
    }
    *bytes = state->mem.bytes;
    *handle = state;
    return nullptr;
}

extern "C" const char *trx_stream_open(const unsigned char *uuid, unsigned batch,
    unsigned n, unsigned mode, const void *weights, unsigned cache, void **handle, size_t *bytes) {
    return trx_stream_open_ordered(uuid,batch,n,mode,weights,cache,handle,bytes,nullptr);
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
    auto status = release_buffers(state->slots);
    keep_error(status,cudaFree(state->mem.points));
    delete state;
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

template<class Cell>
static const char *enable_slots(void *handle, unsigned depth, size_t *bytes, size_t *pinned) {
    // Slot storage holds either packed XYZ or up to 12 finite cells per site.
    static_assert(12*sizeof(Cell) >= 3*sizeof(double));
    auto *state = static_cast<StreamState *>(handle);
    if (!state || !depth || depth > 2 || state->slots[0].io || !bytes || !pinned)
        return "invalid transfer buffers";
    size_t data = sizeof(Cell)*12*state->sites*state->frames;
    size_t header = sizeof(Frame)*state->frames+sizeof(unsigned);
    for (unsigned i = 0; i < depth; ++i) {
        auto status = create_buffer(state->slots[i],data,header);
        if (status != cudaSuccess) {
            release_buffers(state->slots);
            return cudaGetErrorString(status);
        }
    }
    state->compact = std::is_same_v<Cell,ushort4>;
    *bytes = depth*data;
    *pinned = depth*(data+header);
    return nullptr;
}

extern "C" const char *trx_stream_buffers(void *handle, unsigned depth,
                                          size_t *bytes, size_t *pinned) {
    return enable_slots<uint4>(handle,depth,bytes,pinned);
}

extern "C" const char *trx_stream_buffers16(void *handle, unsigned depth,
                                            size_t *bytes, size_t *pinned) {
    return enable_slots<ushort4>(handle,depth,bytes,pinned);
}

extern "C" const char *trx_stream_submit(void *handle, unsigned index, const void *xyz,
                                         unsigned batch, unsigned step) {
    auto *state = static_cast<StreamState *>(handle);
    if (!state || index >= 2 || !xyz || !batch || batch > state->frames ||
        !step || step > state->sites) return "invalid submission";
    auto &slot = state->slots[index];
    if (!slot.io || slot.count) return "transfer slot unavailable";
    auto run = state->mode == 0 ? submit_buffer<float,false> :
               state->mode == 1 ? submit_buffer<double,false> : submit_buffer<double,true>;
    auto status = run(*state,slot,xyz,batch,step);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

template<class Cell>
static const char *receive_slot(void *handle, unsigned index, unsigned batch,
                                unsigned *meta, Cell **data) {
    auto *state = static_cast<StreamState *>(handle);
    if (!state || index >= 2 || !meta || !data || !batch) return "invalid receive";
    auto &slot = state->slots[index];
    if (state->compact != std::is_same_v<Cell,ushort4>) return "wrong transfer format";
    if (batch != slot.count) return "missing transfer";
    auto status = cudaEventSynchronize(slot.packed);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    unsigned count = slot.meta[5*batch];
    if (count > 12*batch*state->sites) return "invalid packed count";
    if (count) {
        status = cudaMemcpyAsync(slot.host,slot.device,sizeof(Cell)*count,cudaMemcpyDeviceToHost,slot.io);
        if (status == cudaSuccess) status = cudaStreamSynchronize(slot.io);
        if (status != cudaSuccess) return cudaGetErrorString(status);
    }
    std::memcpy(meta,slot.meta,sizeof(Frame)*batch+sizeof(unsigned));
    *data = reinterpret_cast<Cell *>(slot.host);
    slot.count = 0;
    return nullptr;
}

extern "C" const char *trx_stream_receive(void *handle, unsigned index, unsigned batch,
                                          unsigned *meta, uint4 **data) {
    return receive_slot(handle,index,batch,meta,data);
}

extern "C" const char *trx_stream_receive16(void *handle, unsigned index, unsigned batch,
                                            unsigned *meta, ushort4 **data) {
    return receive_slot(handle,index,batch,meta,data);
}
