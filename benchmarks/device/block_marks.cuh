// One shared table per proposal. A key is a complete cell ID plus
// one, with two low bits for the star frontier and the conflict sign.
#if !defined(TRX_WAVE) || !defined(TRX_RIDGE) || !defined(TRX_NEIGHBORS)
#error "block marks require cooperative neighbor probes and ridge certificates"
#endif

struct BlockMarks {
    static constexpr unsigned count = 2048;
    static_assert(4*TRX_HINTS + 5*cavity + 4 < count);
    static_assert(12*max_sites <= (~0u >> 2));
    unsigned tags[count];

    __device__ void clear() {
        for (unsigned j = threadIdx.x; j < count; j += blockDim.x) tags[j] = 0;
    }

    __device__ static unsigned start(unsigned i) {
        return (2654435769u*i) >> 21;
    }

    // Return zero on first visit, one on first expansion of an already
    // visited cell, two otherwise. Keep the exact slot for a later hit.
    __device__ unsigned touch(unsigned i, bool around, unsigned &slot, unsigned &bad) {
        unsigned key = (i+1) << 2;
        slot = start(i);
        for (unsigned j = 0; j < count; ++j, slot = (slot+1) % count) {
            unsigned old = atomicCAS(tags+slot,0u,key+unsigned(around));
            if (!old) return 0;
            if ((old & ~3u) != key) continue;
            if (around && old == key && atomicCAS(tags+slot,key,key+1) == key) return 1;
            return 2;
        }
        // Bound the probe even on malformed connectivity. Discard that frame.
        bad |= overflow;
        return 2;
    }

    // Readers run between barriers with no writers. In a completed
    // exhaustive scan every absent key is a tested non-conflict.
    __device__ unsigned state(unsigned i, bool exhaustive = false) const {
        unsigned key = (i+1) << 2;
        unsigned slot = start(i);
        for (unsigned j = 0; j < count; ++j, slot = (slot+1) % count) {
            unsigned tag = tags[slot];
            if (!tag) break;
            if ((tag & ~3u) == key) return tag & 2 ? 3 : 1;
        }
        return unsigned(exhaustive);
    }
};

// The last vote in propose_cavity separates all visits from the first
// face write. The end of the edit precedes the next proposal. Reuse
// the same bytes for these two disjoint block-local phases.
union BlockScratch {
    BlockMarks visits;
    Key faces[buckets];
};
static_assert(sizeof(BlockScratch) == sizeof(BlockMarks));

__device__ __forceinline__ BlockScratch &block_scratch() {
    __shared__ BlockScratch scratch;
    return scratch;
}
