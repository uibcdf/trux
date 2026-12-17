// Standalone diagnostics. All comparisons use one device and one host thread.
#define TRX_LOCAL
#define TRX_WIDE
#define TRX_STAR
#define TRX_HINTS 32
#define TRX_PACKED_HINTS 4
#include "resident.cu"

template<class T>
cudaError_t measure_rank(const void *src, unsigned batch, unsigned n, bool packed,
                         Hint *out, float *ms) {
    const unsigned rows = batch*n;
    T *points = nullptr;
    float4 *xyz = nullptr;
    Hint *seeds = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    auto status = cudaMalloc(&points,4*rows*sizeof(T));
    if (status == cudaSuccess) status = cudaMalloc(&xyz,rows*sizeof(float4));
    if (status == cudaSuccess) status = cudaMalloc(&seeds,rows*TRX_HINTS*sizeof(Hint));
    if (status == cudaSuccess) status = cudaEventCreate(&begin);
    if (status == cudaSuccess) status = cudaEventCreate(&end);
    if (status == cudaSuccess) status = cudaMemcpy(points,src,4*rows*sizeof(T),cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemset(seeds,0xff,rows*TRX_HINTS*sizeof(Hint));
    if (status == cudaSuccess) status = cudaEventRecord(begin);
    if (status == cudaSuccess) {
        if (packed) {
            pack_positions<<<(rows+127)/128,128>>>(points,rows,xyz);
            status = cudaGetLastError();
            if (status == cudaSuccess) {
                dim3 grid((n-4+15)/16,batch);
                rank_positions<<<grid,128>>>(points,xyz,n,seeds);
                status = cudaGetLastError();
            }
        } else {
            prepare_hints<<<(rows+3)/4,128>>>(points,rows,n,seeds);
            status = cudaGetLastError();
        }
    }
    if (status == cudaSuccess) status = cudaEventRecord(end);
    if (status == cudaSuccess) status = cudaEventSynchronize(end);
    if (status == cudaSuccess) status = cudaEventElapsedTime(ms,begin,end);
    if (status == cudaSuccess)
        status = cudaMemcpy(out,seeds,rows*TRX_HINTS*sizeof(Hint),cudaMemcpyDeviceToHost);
    if (end) keep_error(status,cudaEventDestroy(end));
    if (begin) keep_error(status,cudaEventDestroy(begin));
    if (seeds) keep_error(status,cudaFree(seeds));
    if (xyz) keep_error(status,cudaFree(xyz));
    if (points) keep_error(status,cudaFree(points));
    return status;
}

extern "C" const char *rank_probe(const unsigned char *uuid, const void *src, unsigned batch,
                                  unsigned n, bool narrow, bool packed, Hint *out, float *ms) {
    if (!uuid || !src || !out || !ms || batch < 1 || batch > 256 ||
        n < 5 || n > max_sites || n*batch > 262144) return "invalid rank probe";
    if (const char *error = select_device(uuid,batch)) return error;
    auto call = narrow ? measure_rank<float> : measure_rank<double>;
    auto status = call(src,batch,n,packed,out,ms);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
