// Resolve the conflict graph in increasing site order. Every block in
// the grid takes the same barriers, even for completed or failed frames.
static_assert(workers == 64 && TRX_ELECT_UNTIL > 32);

__device__ bool elect_site(const cooperative_groups::grid_group &grid, bool ready, unsigned q,
                           const unsigned *removed, const unsigned *boundary,
                           unsigned holes, unsigned made, unsigned *group,
                           unsigned *claims, unsigned *high, unsigned *edges, Frame *s,
                           bool &overlap, bool &adjacent) {
    // Publish *every* candidate on a cell. The two words hold one
    // bit per block, including contenders that may lose elsewhere.
    unsigned tid = threadIdx.x, worker = blockIdx.x;
    if (!tid) group[worker] = ready ? q : dead;
    if (ready) {
        unsigned *word = worker < 32 ? claims : high;
        for (unsigned j = tid; j < holes; j += blockDim.x)
            atomicOr(word+removed[j],1u << (worker%32));
    }
    grid.sync();

    // Orient each incompatibility toward the earlier input. Queries
    // with no cells (hidden) enter the group without dependencies.
    unsigned lane = tid%32;
    unsigned lo = __ballot_sync(~0u,lane < gridDim.x && group[lane] < q);
    unsigned hi = __ballot_sync(~0u,lane+32 < gridDim.x && group[lane+32] < q);
    unsigned o0 = 0, o1 = 0, a0 = 0, a1 = 0;
    if (ready) {
        for (unsigned j = tid; j < holes; j += blockDim.x) {
            unsigned i = removed[j];
            o0 |= claims[i];
            o1 |= high[i];
        }
        for (unsigned j = tid; j < made; j += blockDim.x) {
            unsigned i = boundary[j]/4;
            a0 |= claims[i];
            a1 |= high[i];
        }
    }
    __shared__ unsigned deps[2], chosen[2];
    if (tid < 2) deps[tid] = 0;
    __syncthreads();
    unsigned left_mask = (o0 | a0) & lo;
    unsigned right_mask = (o1 | a1) & hi;
    if (left_mask) atomicOr(deps,left_mask);
    if (right_mask) atomicOr(deps+1,right_mask);
    __syncthreads();
    if (tid < 2) edges[2*worker+tid] = deps[tid];
    grid.sync();

    // The masks are dead once all rows have published dependencies.
    // Overlapping writers clear the same word with an atomic exchange.
    if (ready) {
        unsigned *word = worker < 32 ? claims : high;
        for (unsigned j = tid; j < holes; j += blockDim.x)
            atomicExch(word+removed[j],0u);
    }
    if (tid < 32) {
        auto blockers = [&](unsigned i) {
            return i < gridDim.x ? Hint(edges[2*i]) | (Hint(edges[2*i+1]) << 32) : 0ULL;
        };
        Hint x = blockers(tid), y = blockers(tid+32);
        auto vote = [](bool a, bool b) {
            unsigned low = __ballot_sync(~0u,a), high = __ballot_sync(~0u,b);
            return Hint(low) | (Hint(high) << 32);
        };
        Hint winners = vote(!x,!y);
        // Remove sites blocked by a known winner. Any site left
        // without blockers can safely join the same round.
        for (unsigned pass = 0; pass < workers; ++pass) {
            Hint lost = vote(x & winners,y & winners);
            Hint next_win = vote(!(x & ~lost),!(y & ~lost));
            if (next_win == winners) break;
            winners = next_win;
        }
        if (!tid) {
            chosen[0] = unsigned(winners);
            chosen[1] = unsigned(winners >> 32);
        }
    }
    __syncthreads();
    bool win = ready && (chosen[worker/32] & (1u << (worker%32)));
#ifdef TRX_AUDIT
    // Every rejected proposal must have an earlier accepted blocker.
    // Also check the reverse direction without relying on priority.
    unsigned other0 = chosen[0], other1 = chosen[1];
    if (worker < 32) other0 &= ~(1u << worker);
    else other1 &= ~(1u << (worker-32));
    bool clash = __syncthreads_or(((o0|a0) & other0) | ((o1|a1) & other1));
    overlap = __syncthreads_or((o0 & lo & other0) | (o1 & hi & other1));
    adjacent = __syncthreads_or((a0 & lo & other0) | (a1 & hi & other1));
    if (ready && !tid && (win ? clash : !(overlap || adjacent)))
        atomicOr(&s->failed,unsigned(topology));
#endif
    return win;
}
