// Host-only experiment. Caller owns all three disjoint, contiguous arrays.
// A failed check invalidates both outputs, including any completed prefix.
#include <cstddef>
#include <cstdint>

template<class Index>
static int collect(const Index* cells, std::size_t count, std::int32_t* owned,
                   std::uint8_t* seen, std::size_t sites) {
    for (std::size_t i = 0; i < count; ++i) {
        auto v = cells[i];
        if (static_cast<std::size_t>(v) >= sites) return 0;
        owned[i] = v;
        seen[v] = 1;
    }
    return 1;
}

extern "C" int trx_collect(const std::int32_t* cells, std::size_t count,
                           std::int32_t* owned, std::uint8_t* seen,
                           std::size_t sites) {
    return collect(cells,count,owned,seen,sites);
}

extern "C" int trx_collect16(const std::uint16_t* cells, std::size_t count,
                             std::int32_t* owned, std::uint8_t* seen,
                             std::size_t sites) {
    return collect(cells,count,owned,seen,sites);
}
