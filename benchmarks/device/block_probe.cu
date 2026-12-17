// Standalone collision, saturation and lifetime checks for the shared table.
// Run with one visible device and the same definitions as the candidate.
#include <cstdio>
#include "resident.cu"

__global__ void probe(const unsigned *ids, unsigned *errors) {
    auto &scratch = block_scratch();
    auto &table = scratch.visits;
    unsigned tid = threadIdx.x, bad = 0, slot;
    table.clear();
    __syncthreads();
    // All 128 searches begin at the final slot and wrap to the front.
    if (table.touch(ids[tid],false,slot,bad)) bad |= topology;
    __syncthreads();
    if (table.state(ids[tid]) != 1 || table.state(ids[128])) bad |= topology;
    __syncthreads();
    // Exactly one lane may add a previously visited cell to the star.
    unsigned old = table.touch(ids[0],true,slot,bad);
    if (__syncthreads_count(old == 1) != 1) bad |= topology;
    if (!tid) atomicOr(table.tags+slot,2u);
    __syncthreads();
    if (table.touch(ids[0],true,slot,bad) != 2) bad |= topology;
    __syncthreads();
    if (table.state(ids[0]) != 3) bad |= topology;
    __syncthreads();

    // Scribble on the other union member, then reuse every entry.
    for (unsigned j = tid; j < buckets; j += blockDim.x) scratch.faces[j] = ~Key(0);
    __syncthreads();
    table.clear();
    __syncthreads();
    constexpr unsigned first = 12*max_sites-BlockMarks::count;
    for (unsigned j = tid; j < BlockMarks::count; j += blockDim.x) {
        if (table.touch(first+j,false,slot,bad)) bad |= topology;
        else if (j%2) atomicOr(table.tags+slot,2u);
    }
    __syncthreads();
    for (unsigned j = tid; j < BlockMarks::count; j += blockDim.x)
        if (table.state(first+j) != (j%2 ? 3u : 1u)) bad |= topology;
    __syncthreads();
    if (!tid) {
        unsigned full = 0;
        if (table.touch(0,false,slot,full) != 2 || full != overflow) bad |= topology;
    }
    __syncthreads();
    if (table.state(0) || table.state(0,true) != 1) bad |= topology;
    if (bad) atomicOr(errors,bad);
}

int main() {
    unsigned ids[129], found = 0;
    for (unsigned i = 0; i < 12*max_sites && found < 129; ++i)
        if ((2654435769u*i >> 21) == BlockMarks::count-1) ids[found++] = i;
    if (found != 129) return 1;
    unsigned *buffer = nullptr, errors = 0;
    auto status = cudaMalloc(&buffer,sizeof(ids)+sizeof(unsigned));
    if (status == cudaSuccess) status = cudaMemcpy(buffer,ids,sizeof(ids),cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemset(buffer+129,0,sizeof(unsigned));
    if (status == cudaSuccess) {
        probe<<<1,128>>>(buffer,buffer+129);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpy(&errors,buffer+129,sizeof(unsigned),cudaMemcpyDeviceToHost);
    auto release = cudaFree(buffer);
    if (status != cudaSuccess || release != cudaSuccess || errors) {
        std::fprintf(stderr,"%s, %s, flags %u\n",cudaGetErrorString(status),
                     cudaGetErrorString(release),errors);
        return 1;
    }
    std::puts("128 colliding keys, 2048 entries, overflow and reuse passed");
}
