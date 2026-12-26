// For a fixed vertex v the order of the sorted triples (largest ID
// first) is the order of the remaining pair. Densely rank the pair,
// with the exterior vertex just beyond the finite IDs.
constexpr unsigned cell_bits = 19;
constexpr unsigned cell_mask = (1u << cell_bits) - 1;
constexpr Hint pair_count = Hint(max_sites)*(max_sites+1)/2;
static_assert(12*max_sites <= cell_mask + 1 && max_sites < far_site);
static_assert((max_sites+1)*pair_count <= (Hint(1) << (64-cell_bits)));

__device__ Hint cell_vote(unsigned a, unsigned b, unsigned cell, Hint start) {
    unsigned lo = min(a,b), hi = max(a,b);
    if (hi == far_site) hi = max_sites;
    unsigned rank = hi*(hi-1)/2 + lo;
    return ((start+rank) << cell_bits) | cell;
}
