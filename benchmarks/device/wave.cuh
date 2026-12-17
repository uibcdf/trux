// A cooperatively launched grid owns one mesh. All blocks, including
// inactive lanes in the tail, must traverse the same grid barriers.
#if !defined(TRX_WIDE) || !defined(TRX_STAR) || !defined(TRX_HINTS)
#error "simultaneous cavities require the wide constructor with prepared candidates"
#endif
constexpr unsigned workers = TRX_WAVE;
static_assert(workers > 0 && workers <= 128 && max_sites < (1u << 16));
#ifdef TRX_AUDIT
static __device__ Hint wave_totals[8];
#endif

// Check every new cell against every other accepted site, including
// hidden sites. Ambiguous signs require a complete strict reconstruction.
template<class T, bool Mixed>
__device__ unsigned certify_group(const T *p, bool weighted, const uint4 *mesh,
                                  const unsigned *removed, unsigned holes, unsigned made,
                                  unsigned base, const unsigned *group, Frame *s) {
    unsigned bad = 0;
#ifdef TRX_WAVE_BALL
    using F = Scalar<T,Mixed>;
    __shared__ Ball<F> proofs[max_cone];
    for (unsigned pos = threadIdx.x; pos < made; pos += blockDim.x) {
        uint4 t = mesh[pos < holes ? removed[pos] : base + pos - holes];
        if (far_slot(t) == 4) proofs[pos] = enclosure<F>(p,t,weighted);
    }
    __syncthreads();
#endif
    for (unsigned j = threadIdx.x; j < made*gridDim.x; j += blockDim.x) {
        unsigned other = j % gridDim.x;
        if (other == blockIdx.x || group[other] == dead) continue;
        unsigned pos = j / gridDim.x;
        uint4 t = mesh[pos < holes ? removed[pos] : base + pos - holes];
        unsigned k = far_slot(t);
        if (k < 4) {
            int v = side(p,face(t,k),group[other]);
            if (!v) bad |= flat;
            if (v > 0) bad |= topology;
        } else {
#ifdef TRX_WAVE_BALL
            if (outside(proofs[pos],p + 4*group[other],weighted)) {
#ifdef TRX_AUDIT
                if (recheck(p,t,group[other],weighted) != -1) bad |= topology;
                atomicAdd(wave_totals+7,1ULL);
#endif
                continue;
            }
#endif
            unsigned v = power<T,Mixed>(p,t,group[other],weighted,s);
            if (!v) bad |= uncertain;
            if (v == 1) bad |= topology;
        }
    }
    return bad;
}

template<class T, bool Mixed>
__global__ void wave(const T *p, unsigned n, bool weighted, unsigned begin,
                     unsigned end, uint4 *mesh, unsigned capacity, Frame *s, void *scratch) {
    auto grid = cooperative_groups::this_grid();
    unsigned tid = threadIdx.x, worker = blockIdx.x;
    auto *links = static_cast<unsigned *>(scratch);
    auto *hints = reinterpret_cast<Hint *>(links + 4*capacity);
    auto *seeds = hints + n;
    auto *claims = reinterpret_cast<unsigned *>(seeds + n*TRX_HINTS);
    auto *slots = claims + capacity;
    auto *group = slots + n;
    auto *marks = group + workers + worker*capacity;
    __shared__ unsigned removed[cavity], boundary[max_cone], base;
    unsigned q = begin+worker, next = begin+gridDim.x, left = end-begin;
    unsigned stop = s->failed, size = s->size;
    grid.sync();
    if (stop) return;
    for (unsigned stamp = begin; left; ++stamp) {
        unsigned holes = 0, made = 0;
        // The oldest pending site wins every contest it enters. A fresh
        // round dominates all previous claims, including across launches.
        unsigned bid = (stamp << 16) | (65535u-q);
        bool pending = q < end;
        bool ready = pending && propose_cavity<T,Mixed>(
            p,n,weighted,q,stamp,mesh,size,s,links,marks,seeds,hints,slots,
            removed,boundary,holes,made,n <= 2048 || (q+1)%256 == 0 || q+1 == n);
        if (ready)
            for (unsigned j = tid; j < holes; j += blockDim.x) atomicMax(claims+removed[j],bid);
        grid.sync();

        // These tests read only immutable claims and block-local indices.
        // Disjoint cavities that share a face must not both replace its links.
        bool overlap = false, adjacent = false;
        if (ready) {
            for (unsigned j = tid; j < holes; j += blockDim.x)
                overlap |= claims[removed[j]] != bid;
            for (unsigned j = tid; j < made; j += blockDim.x)
                adjacent |= claims[boundary[j]/4] > bid;
        }
        overlap = __syncthreads_or(overlap);
        adjacent = __syncthreads_or(adjacent);
        bool win = ready && !overlap && !adjacent;
        if (win && holes) {
            if (!tid) base = made > holes ? atomicAdd(&s->size,made-holes) : size;
            __syncthreads();
            win = commit_cavity(p,q,stamp,mesh,base,capacity,s,links,hints,removed,
                                boundary,holes,made);
        }
        if (!tid) group[worker] = win ? q : dead;
        grid.sync();

        unsigned admitted = __syncthreads_count(tid < gridDim.x && group[tid] != dead);
        unsigned rank = __syncthreads_count(tid < worker && group[tid] != dead);
        size = s->size;
        unsigned bad = 0;
        if (win && holes) {
            // Face keys must have finished voting across the whole grid.
            publish_slots(mesh,hints,slots,removed,holes,made,base,stamp);
            if (admitted > 1)
                bad = certify_group<T,Mixed>(p,weighted,mesh,removed,holes,made,base,group,s);
        }
#ifdef TRX_AUDIT
        if (!tid) {
            if (!worker) {
                atomicAdd(wave_totals,1ULL);
                atomicAdd(wave_totals+4,Hint(admitted));
                atomicMax(wave_totals+5,Hint(admitted));
            }
            if (pending) atomicAdd(wave_totals+1,1ULL);
            if (overlap) atomicAdd(wave_totals+2,1ULL);
            else if (adjacent) atomicAdd(wave_totals+3,1ULL);
            if (win) atomicAdd(wave_totals+6,Hint(made)*(admitted-1));
        }
#endif
        if (bad) atomicOr(&s->failed,bad);
        grid.sync();
        stop = s->failed;
        grid.sync();
        if (stop) return;
        if (!admitted || admitted > left) {
            if (!worker && !tid) s->failed = topology;
            return;
        }
#ifdef TRX_AUDIT
        if (n <= 2048 || admitted == left) {
            unsigned invalid = check_links(mesh,links,size,worker,gridDim.x);
            if (invalid) atomicOr(&s->failed,topology);
            grid.sync();
            stop = s->failed;
            grid.sync();
            if (stop) return;
        }
#endif
        // Keep losers in place. Refill winning workers in block order.
        if (win) q = next+rank;
        left -= admitted;
        next += admitted;
    }
}

template<class T, bool Mixed>
cudaError_t launch_waves(const T *p, unsigned n, bool weighted, unsigned step,
                         uint4 *mesh, unsigned capacity, Frame *s, void *scratch) {
    // The serial prefix initializes slots and links. Reuse its expired
    // marks for ownership votes, with a separate mark plane per worker.
    unsigned begin = std::min(n,32u);
    insert<T,Mixed><<<1,128>>>(p,n,weighted,4,begin,mesh,capacity,s,scratch);
    auto status = cudaGetLastError();
    if (status != cudaSuccess || begin == n) return status;
    auto *claims = reinterpret_cast<unsigned *>(static_cast<uint4 *>(scratch)+capacity)
                   + 2*n*(1+TRX_HINTS);
    status = cudaMemset(claims,0,sizeof(unsigned)*capacity);
    if (status == cudaSuccess)
        status = cudaMemset(claims+capacity+n+workers,0,sizeof(unsigned)*workers*capacity);
    if (status != cudaSuccess) return status;
    int blocks = 0, sms = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,wave<T,Mixed>,128,0);
    if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
    if (status != cudaSuccess) return status;
    for (; begin < n; begin += step) {
        unsigned end = std::min(n,begin+step);
        unsigned width = std::min(end-begin,workers);
        if (width > unsigned(blocks*sms)) return cudaErrorCooperativeLaunchTooLarge;
        void *args[] = {&p,&n,&weighted,&begin,&end,&mesh,&capacity,&s,&scratch};
        status = cudaLaunchCooperativeKernel((void*)wave<T,Mixed>,width,128,args);
        if (status != cudaSuccess) break;
    }
    return status;
}
