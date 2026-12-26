// Each row of a cooperative grid owns one mesh. Every block, including
// completed and failed rows, must traverse the same grid barriers.
#if !defined(TRX_WIDE) || !defined(TRX_STAR) || !defined(TRX_HINTS)
#error "simultaneous cavities require the wide constructor with prepared candidates"
#endif
constexpr unsigned workers = TRX_WAVE;
#ifdef TRX_LATE_WAVE
#if !defined(TRX_RIDGE) || !defined(TRX_ELECT_UNTIL) || TRX_WAVE != 64
#error "late waves require the 64-block election and ridge certificates"
#endif
static_assert(TRX_LATE_WAVE > workers && TRX_LATE_WAVE <= 256);
#if TRX_LATE_WAVE > 128 && !defined(TRX_BLOCK_MARKS)
#error "more than 128 workers require block-local marks"
#endif
#endif

#ifdef TRX_WIDEN_AFTER
#if !defined(TRX_LATE_WAVE) || TRX_LATE_WAVE <= 128
#error "a staged increase requires a late width above 128"
#endif
static_assert(TRX_WIDEN_AFTER >= TRX_ELECT_UNTIL + 128 && TRX_WIDEN_AFTER < max_sites);
#endif

// Keep the two 32-bit election words and the single-precision peer
// mapping unchanged. Only the later one-vote kernel can use more blocks.
template<class T>
__host__ __device__ constexpr unsigned wave_stride(unsigned n) {
#ifdef TRX_LATE_WAVE
    if constexpr (std::is_same_v<T,double>) {
        if (n > TRX_ELECT_UNTIL + workers) {
            unsigned tail = n - TRX_ELECT_UNTIL;
#ifdef TRX_WIDEN_AFTER
            // The first late phase still needs all 128 slots. Reserve
            // extra entries only for sites after the second cut.
            if (n <= TRX_WIDEN_AFTER + 128) return tail < 128 ? tail : 128;
            tail = n - TRX_WIDEN_AFTER;
#endif
            return tail < TRX_LATE_WAVE ? tail : TRX_LATE_WAVE;
        }
    }
#endif
    return workers;
}

// The sparse build keeps only the group entries in global memory.
__host__ __device__ constexpr unsigned mark_words(unsigned capacity) {
#ifdef TRX_BLOCK_MARKS
    return 0;
#else
    return capacity;
#endif
}

#ifdef TRX_FIXED_PEER
#ifndef TRX_WAVE_BALL
#error "the fixed peer check needs conservative enclosures"
#endif
static_assert(128 % workers == 0);
#endif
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
#ifdef TRX_FIXED_PEER
        else proofs[pos] = Ball<F>{0,0,0,-1};
#endif
    }
    __syncthreads();
#endif
#ifdef TRX_FIXED_PEER
    // All 128 lanes have built the proofs. Each remaining lane now
    // checks one peer against a disjoint subsequence of the new cells.
    // Short launches have fewer peers but keep the same cell stride.
    unsigned other = threadIdx.x % workers;
    if (other >= gridDim.x || other == blockIdx.x || group[other] == dead) return 0;
    unsigned site = group[other];
    for (unsigned pos = threadIdx.x/workers; pos < made; pos += blockDim.x/workers) {
        // Read a tetrahedron only when its enclosure cannot exclude this
        // peer. Exterior cells have a negative bound and always reach side().
        if (outside(proofs[pos],p + 4*site,weighted)) {
#ifdef TRX_AUDIT
            uint4 t = mesh[pos < holes ? removed[pos] : base + pos - holes];
            if (recheck(p,t,site,weighted) != -1) bad |= topology;
            atomicAdd(wave_totals+7,1ULL);
#endif
            continue;
        }
#else
    for (unsigned j = threadIdx.x; j < made*gridDim.x; j += blockDim.x) {
        unsigned other = j % gridDim.x;
        if (other == blockIdx.x || group[other] == dead) continue;
        unsigned pos = j / gridDim.x;
        unsigned site = group[other];
#endif
        uint4 t = mesh[pos < holes ? removed[pos] : base + pos - holes];
        unsigned k = far_slot(t);
        if (k < 4) {
            int v = side(p,face(t,k),site);
            if (!v) bad |= flat;
            if (v > 0) bad |= topology;
        } else {
#if defined(TRX_WAVE_BALL) && !defined(TRX_FIXED_PEER)
            if (outside(proofs[pos],p + 4*site,weighted)) {
#ifdef TRX_AUDIT
                if (recheck(p,t,site,weighted) != -1) bad |= topology;
                atomicAdd(wave_totals+7,1ULL);
#endif
                continue;
            }
#endif
            unsigned v = power<T,Mixed>(p,t,site,weighted,s);
            if (!v) bad |= uncertain;
            if (v == 1) bad |= topology;
        }
    }
    return bad;
}

#if defined(TRX_RIDGE) && defined(TRX_AUDIT)
// Independent of the ridge argument, the mixed filter and ball exclusions.
// Count only actual pair visits. An uncertain sign fails the audit.
__device__ unsigned audit_ridges(const double *p, bool weighted, const uint4 *mesh,
                                 const unsigned *removed, unsigned holes, unsigned made,
                                 unsigned base, const unsigned *group) {
    unsigned bad = 0, checks = 0;
    for (unsigned j = threadIdx.x; j < made*gridDim.x; j += blockDim.x) {
        unsigned other = j % gridDim.x, pos = j / gridDim.x;
        if (other == blockIdx.x || group[other] >= dead) continue;
        uint4 t = mesh[pos < holes ? removed[pos] : base + pos - holes];
        if (recheck(p,t,group[other],weighted) != -1) bad |= topology;
        ++checks;
    }
    if (checks) atomicAdd(wave_totals+7,Hint(checks));
    return bad;
}
#endif

#ifdef TRX_ELECT_UNTIL
#include "elect.cuh"
#endif

#if defined(TRX_SPLIT_FINISH) && !defined(TRX_DEFER_FINISH)
#error "separate completion kernels require deferred batch completion"
#endif
#if defined(TRX_DEFER_FINISH) && !defined(TRX_ROUND_VOTE)
#error "deferred completion requires round votes"
#endif

template<class T, bool Mixed, bool Elect, bool defer_finish>
__global__ void wave(
#ifdef TRX_EARLY_READ
                     // The xyzw rows occupy a disjoint read-only region
                     // for the lifetime of this cooperative launch.
                     const T *__restrict__ p,
#else
                     const T *p,
#endif
                     unsigned n, bool weighted, unsigned begin,
                     unsigned end, uint4 *mesh, unsigned capacity, Frame *s, void *scratch,
                     unsigned batch, unsigned first, unsigned *finished) {
    auto grid = cooperative_groups::this_grid();
    unsigned tid = threadIdx.x, worker = blockIdx.x;
    unsigned frame = first + blockIdx.y;
    p += 4*n*frame;
    mesh += capacity*frame;
    s += frame;
    // The prefix uses the same structure-of-arrays layout across the
    // entire batch, even when only a subset of rows fits in this grid.
    auto *base_links = static_cast<unsigned *>(scratch);
    auto *base_hints = reinterpret_cast<Hint *>(base_links + 4*capacity*batch);
    auto *base_seeds = base_hints + n*batch;
    auto *base_claims = reinterpret_cast<unsigned *>(base_seeds + batch*n*TRX_HINTS);
    auto *base_slots = base_claims + batch*capacity;
    auto *groups = base_slots + batch*n;
    auto *links = base_links + frame*4*capacity;
    auto *hints = base_hints + frame*n;
    auto *seeds = base_seeds + frame*n*TRX_HINTS;
    auto *claims = base_claims + frame*capacity;
    auto *slots = base_slots + frame*n;
    unsigned stride = wave_stride<T>(n);
    auto *group = groups + frame*stride;
#ifdef TRX_ROUND_VOTE
    // One vote per block. Reuse the unused slot array for election
    // priorities, so the next round cannot overwrite unread outcomes.
    constexpr bool row_vote = std::is_same_v<T,double>;
    auto *priority = row_vote ? slots : group;
#else
    constexpr bool row_vote = false;
    auto *priority = group;
#endif
    static_assert(!defer_finish || row_vote);
    auto *marks = groups + batch*stride + (frame*stride + worker)*mark_words(capacity);
    __shared__ unsigned removed[cavity], boundary[max_cone], base;
    unsigned q = begin+worker, next = begin+gridDim.x, left = end-begin;
    unsigned stop = s->failed, size = s->size;
    grid.sync();
    for (unsigned stamp = begin; ; ++stamp) {
        bool active = left && !stop;
        unsigned holes = 0, made = 0;
        bool pending = active && q < end;
        bool ready = pending && propose_cavity<T,Mixed>(
            p,n,weighted,q,stamp,mesh,size,s,links,marks,seeds,hints,slots,
            removed,boundary,holes,made,n <= 2048 || (q+1)%256 == 0 || q+1 == n);
        bool win, overlap = false, adjacent = false;
#ifdef TRX_ELECT_UNTIL
        if constexpr (Elect) {
            auto *upper = groups + batch*stride*(mark_words(capacity)+1);
            auto *edges = upper + batch*capacity;
            win = elect_site(grid,ready,q,removed,boundary,holes,made,priority,claims,
                             upper+frame*capacity,edges+frame*2*workers,s,overlap,adjacent);
        } else
#endif
        {
            // The oldest pending site wins every contest it enters. A fresh
            // round dominates all previous claims, including across launches.
            unsigned bid = (stamp << 16) | (65535u-q);
            if (ready)
                for (unsigned j = tid; j < holes; j += blockDim.x) atomicMax(claims+removed[j],bid);
            grid.sync();

            // These tests read only immutable claims and block-local indices.
            // Disjoint cavities that share a face must not both replace its links.
            if (ready) {
                for (unsigned j = tid; j < holes; j += blockDim.x)
                    overlap |= claims[removed[j]] != bid;
                for (unsigned j = tid; j < made; j += blockDim.x)
                    adjacent |= claims[boundary[j]/4] > bid;
            }
            overlap = __syncthreads_or(overlap);
            adjacent = __syncthreads_or(adjacent);
            win = ready && !overlap && !adjacent;
        }
        // Both paths have passed a proposal barrier. Every row that
        // retired in the previous round has now incremented finished.
        // The commit barrier below prevents any increments for this
        // round until all blocks have finished reading the old count.
        if constexpr (defer_finish) {
            if (!left && gridDim.y > 1 && *finished == gridDim.y) return;
        }
        // A rejected bid is distinct from an invalid proposal or commit.
        bool aborted = pending && !ready;
        if (win && holes) {
            if (!tid) base = made > holes ? atomicAdd(&s->size,made-holes) : size;
            __syncthreads();
            win = commit_cavity(p,q,stamp,mesh,base,capacity,s,links,hints,removed,
                                boundary,holes,made);
            aborted = !win;
        }
        if (!tid) group[worker] = win ? q : dead + unsigned(row_vote && aborted);
        grid.sync();

        unsigned admitted = __syncthreads_count(tid < gridDim.x && group[tid] < dead);
        unsigned rank = __syncthreads_count(tid < worker && group[tid] < dead);
#if defined(TRX_LATE_WAVE) && TRX_LATE_WAVE > 128
        // The block still has 128 threads. Count a second segment only
        // for wider rows. Rank includes every earlier winner across the
        // segment boundary, even when this row has already stopped.
        if (gridDim.x > blockDim.x) {
            unsigned second = tid + blockDim.x;
            admitted += __syncthreads_count(second < gridDim.x && group[second] < dead);
            rank += __syncthreads_count(second < worker && group[second] < dead);
        }
#endif
        size = s->size;
        unsigned bad = 0;
        if (win && holes) {
            if constexpr (!row_vote)
                publish_slots(mesh,hints,slots,removed,holes,made,base,stamp);
            if (admitted > 1) {
#ifdef TRX_RIDGE
                // Both old supporting inequalities hold strictly at each
                // other winner. Their positive combination supports the
                // new facet. See devguide/ridge_results.md for the proof.
                if constexpr (std::is_same_v<T,double>) {
#ifdef TRX_AUDIT
                    bad = audit_ridges(p,weighted,mesh,removed,holes,made,base,group);
#endif
                } else
#endif
                {
                    bad = certify_group<T,Mixed>(p,weighted,mesh,removed,holes,made,base,group,s);
                }
            }
        }
#ifdef TRX_AUDIT
        if (active && !tid) {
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
        if constexpr (row_vote) {
            // Do not read s->failed while a faster block could be
            // reporting failure for the next proposal. Failed attempts
            // publish a separate sentinel at the commit barrier.
            // The two segments cover every possible worker, including
            // a partial upper group. Failed entries never count as wins.
            bool fault = tid < gridDim.x && group[tid] > dead;
            unsigned high = tid + blockDim.x;
            fault |= high < gridDim.x && group[high] > dead;
            stop |= __syncthreads_or(fault);
            if (active && !stop && (!admitted || admitted > left)) {
                if (!worker && !tid) atomicOr(&s->failed,unsigned(topology));
                stop = 1;
            }
#ifdef TRX_AUDIT
            if (bad) atomicOr(&s->failed,bad);
            grid.sync();
            stop = s->failed;
#endif
        } else {
            // An uncertain predicate can reject the only pending site.
            // Report lack of progress only if no earlier failure explains it.
            if (active && !admitted && !worker && !tid)
                atomicCAS(&s->failed,0u,unsigned(topology));
            if (active && admitted > left) bad |= topology;
            if (bad) atomicOr(&s->failed,bad);
            grid.sync();
            stop = s->failed;
        }
#ifdef TRX_AUDIT
        // Do not traverse an aborted edit or a failed capacity reservation.
        grid.sync();
        if (!stop && active && (n <= 2048 || admitted == left)) {
            if (check_links(mesh,links,size,worker,gridDim.x))
                atomicOr(&s->failed,topology);
        }
        grid.sync();
        stop = s->failed;
#endif
        // Count a row exactly once, even if the prefix already failed.
        // The next round cannot edit the mesh until all rows have read
        // their status and voted. The last row ends the entire grid.
        if (left && (stop || admitted == left)) {
            left = 0;
            if (gridDim.y > 1 && !worker && !tid) atomicAdd(finished,1u);
        }
#ifndef TRX_AUDIT
        // One row can proceed from the immutable votes. The next proposal
        // barrier precedes any writes to this group or to the mesh.
        // Multiple rows still share the finished counter.
        if (!row_vote || (!defer_finish && gridDim.y > 1)) grid.sync();
#else
        grid.sync();
#endif
        // Deferred rows participate through the next proposal, even
        // when this was the final commit. A single row still exits here.
        if (gridDim.y == 1 ? !left : (!defer_finish && *finished == gridDim.y)) return;
        if (!left) continue;
        // Keep losers in place. Refill winning workers in block order.
        if (win) q = next+rank;
        left -= admitted;
        next += admitted;
    }
}

// Select once per phase, before querying occupancy. Use the actual
// submission size, not the reserved capacity of a streaming session.
// Any final grid with one row still exits at its own last commit.
template<class T, bool Mixed, bool Elect>
auto select_wave(unsigned batch) {
#if defined(TRX_DEFER_FINISH) && !defined(TRX_AUDIT)
    if constexpr (std::is_same_v<T,double>) {
#ifdef TRX_SPLIT_FINISH
        if (batch == 1) return wave<T,Mixed,Elect,false>;
#endif
        return wave<T,Mixed,Elect,true>;
    } else
#endif
    {
        return wave<T,Mixed,Elect,false>;
    }
}

template<class T, bool Mixed>
cudaError_t launch_waves(const T *p, unsigned n, bool weighted, unsigned step,
                         uint4 *mesh, unsigned capacity, Frame *s, void *scratch, unsigned batch) {
    // The serial prefix initializes slots and links. Ownership votes
    // use the same space as the dense prefix marks when present.
    unsigned begin = std::min(n,32u);
    insert<T,Mixed><<<batch,128>>>(p,n,weighted,4,begin,mesh,capacity,s,scratch);
    auto status = cudaGetLastError();
    if (status != cudaSuccess || begin == n) return status;
    auto *claims = reinterpret_cast<unsigned *>(static_cast<uint4 *>(scratch)+batch*capacity)
                   + 2*batch*n*(1+TRX_HINTS);
    unsigned stride = wave_stride<T>(n);
    auto *marks = claims + batch*(capacity+n+stride);
    unsigned words = batch*stride*mark_words(capacity);
    auto *finished = marks + words;
#ifdef TRX_ELECT_UNTIL
    auto *high = finished;
    finished += batch*(capacity+2*workers);
    status = cudaMemsetAsync(high,0,sizeof(unsigned)*batch*capacity);
    if (status != cudaSuccess) return status;
#endif
    status = cudaMemsetAsync(claims,0,sizeof(unsigned)*batch*capacity);
    if (status == cudaSuccess && words)
        status = cudaMemsetAsync(marks,0,sizeof(unsigned)*words);
    if (status != cudaSuccess) return status;
    // Split the range at a launch boundary. Each grid uses exactly one
    // election policy, even when its rows finish at different times.
    auto run = [&](auto kernel, unsigned last, unsigned width_limit) -> cudaError_t {
        int blocks = 0, sms = 0;
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,128,0);
        if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
        if (status != cudaSuccess) return status;
#if defined(TRX_LATE_WAVE) && TRX_LATE_WAVE > 128
        // One cooperative row must fit on the device even for a single
        // frame. The allocation stride remains the configured upper bound.
        if (blocks <= 0 || sms <= 0) return cudaErrorCooperativeLaunchTooLarge;
        width_limit = std::min(width_limit,unsigned(blocks*sms));
#endif
#ifdef TRX_BATCH_BLOCKS
        // Reserve a row for each active frame before widening any one
        // row. An update of a single frame keeps the latency-oriented grid.
        static_assert(TRX_BATCH_BLOCKS > 0);
        if (batch > 1) {
            unsigned budget = std::min<unsigned>(blocks,TRX_BATCH_BLOCKS)*sms;
            width_limit = std::min(width_limit,std::max(1u,budget/batch));
        }
#endif
        for (; begin < last;) {
            unsigned end = std::min(last,begin+step);
            unsigned limit_here = width_limit;
#ifdef TRX_WIDEN_AFTER
            // Avoid an extra launch when the step, remaining work or
            // batch budget already limits each frame to at most 128.
            if (limit_here > 128 && step > 128 && begin < TRX_WIDEN_AFTER) {
                limit_here = 128;
                end = std::min(end,unsigned(TRX_WIDEN_AFTER));
            }
#endif
            unsigned width = std::min(end-begin,limit_here);
            unsigned limit = unsigned(blocks*sms)/width;
            if (!limit) return cudaErrorCooperativeLaunchTooLarge;
            for (unsigned first = 0; first < batch; first += limit) {
                unsigned rows = std::min(limit,batch-first);
                if (rows > 1) {
                    status = cudaMemsetAsync(finished,0,sizeof(unsigned));
                    if (status != cudaSuccess) return status;
                }
                void *args[] = {&p,&n,&weighted,&begin,&end,&mesh,&capacity,&s,&scratch,
                                &batch,&first,&finished};
                status = cudaLaunchCooperativeKernel((void*)kernel,dim3(width,rows),128,args);
                if (status != cudaSuccess) return status;
            }
            begin = end;
        }
        return cudaSuccess;
    };
#ifdef TRX_ELECT_UNTIL
    status = run(select_wave<T,Mixed,true>(batch),std::min(n,unsigned(TRX_ELECT_UNTIL)),workers);
    if (status != cudaSuccess || begin == n) return status;
#endif
    return run(select_wave<T,Mixed,false>(batch),n,stride);
}
