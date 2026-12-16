// Standalone benchmark, one process per device implementation and trace.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(sizeof(double) == 8 && sizeof(unsigned) == 4);
constexpr unsigned block = 128;
static unsigned padded(unsigned n) { return ((n+block-1)/block)*block; }
static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

#ifdef TRX_OPENCL
#include "opencl.hpp"
#else
#include "nvidia.hpp"
#endif

using Clock = std::chrono::steady_clock;
static long long ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

static void target_uuid(unsigned char uuid[16]) {
    const char *device = std::getenv("CUDA_VISIBLE_DEVICES");
    require(device && std::strlen(device)==40 && !std::strncmp(device,"GPU-",4),
            "select a single physical GPU by UUID");
    std::string hex(device+4);
    hex.erase(std::remove(hex.begin(),hex.end(),'-'),hex.end());
    require(hex.size()==32 && hex.find_first_not_of("0123456789abcdefABCDEF")==std::string::npos,
            "invalid UUID");
    for (size_t i=0; i<16; ++i)
        uuid[i]=static_cast<unsigned char>(std::stoul(hex.substr(2*i,2),nullptr,16));
}

template<typename T>
static void read_block(std::ifstream &in, T *dst, size_t n) {
    require(bool(in.read(reinterpret_cast<char *>(dst), n*sizeof(T))), "truncated trace");
}

int main(int argc, char **argv) try {
    require(argc == 4, "arguments: trace power.h raw-output");
    unsigned char uuid[16];
    target_uuid(uuid);
    std::ifstream in(argv[1], std::ios::binary);
    unsigned header[3];
    read_block(in,header,3);
    const auto sites=header[0], n=header[1], weighted=header[2];
    require(sites>=5 && sites<=40000 && n && n<=2000000 && weighted<=1, "invalid header");
    std::vector<double> input(sites*4);
    std::vector<unsigned> ids(n*5);
    std::vector<unsigned char> oracle(n), output(n), first(n);
    read_block(in,input.data(),input.size());
    read_block(in,ids.data(),ids.size());
    read_block(in,oracle.data(),oracle.size());
    require(in.peek()==EOF, "unexpected trace suffix");
    for (double value : input)
        require(value==0 || (std::abs(value)>=0x1.0p-100 && std::abs(value)<=0x1.0p100),
                "input outside numeric domain");
#ifdef TRX_SINGLE
    // Refuse to round a packet whose reference describes other inputs.
    std::vector<float> p(input.begin(),input.end());
    require(std::equal(input.begin(),input.end(),p.begin()), "single input is not binary32");
#else
    const auto &p = input;
#endif
    for (auto id : ids) require(id<sites, "invalid site index");
    for (auto sign : oracle) require(sign>=1 && sign<=3, "invalid reference sign");
    std::ifstream file(argv[2]);
    std::string source((std::istreambuf_iterator<char>(file)), {});
    require(!source.empty(), "missing predicate source");

    const char *names[]={"full","resident","dispatch","chunks"};
    constexpr unsigned batch=4096;
    std::vector<long long> samples[4];
    auto start=Clock::now();
    long long setup, cold=0;
    {
        select_device(uuid);
        Device device(sites,n,source.c_str());
        setup=ns(start);
        // First full call, then rotate four schedules after one warm-up each.
        for (int r=-1; r<12; ++r) {
            for (unsigned slot=0; slot<4; ++slot) {
                unsigned mode=(slot+std::max(r,0))%4;
                std::fill(output.begin(),output.end(),255);
                if (mode==1 || mode==2) {
                    device.points(p.data(),sites);
                    device.queries(ids.data(),n);
                    device.wait();
                }
                start=Clock::now();
                if (mode==0 || mode==3) device.points(p.data(),sites);
                if (mode==3) {
                    for (unsigned i=0; i<n; i+=batch) {
                        auto m=std::min(n-i,batch);
                        device.queries(ids.data()+5*i,m);
                        device.run(m,weighted);
                        device.download(output.data()+i,m);
                        device.wait();
                    }
                } else {
                    if (mode==0) device.queries(ids.data(),n);
                    device.run(n,weighted);
                    if (mode!=2) device.download(output.data(),n);
                    device.wait();
                }
                auto elapsed=ns(start);
                if (mode==2) {
                    device.download(output.data(),n);
                    device.wait();
                }
                if (r==-1 && slot==0) {
                    cold=elapsed;
                    first=output;
                    for (unsigned i=0; i<n; ++i) {
                        if (first[i] > 2 || (first[i] && first[i]!=oracle[i])) {
                            std::cerr << "wrong sign at " << i << '\n';
                            throw std::runtime_error("predicate validation");
                        }
                    }
                }
                require(first==output, "output changed between replays");
                if (r>=0) samples[mode].push_back(elapsed);
            }
        }
        start=Clock::now();
        device.close();
    }
    auto close=ns(start);
    std::ofstream raw(argv[3],std::ios::binary);
    raw.write(reinterpret_cast<char *>(first.data()),n);
    raw.close();
    require(bool(raw), "could not save signs");
    std::cout << "{\"backend\":\"" << backend << "\",\"queries\":" << n
              << ",\"unresolved\":" << std::count(first.begin(),first.end(),0)
              << ",\"setup_ns\":" << setup << ",\"first_ns\":" << cold << ",\"close_ns\":" << close;
    for (unsigned mode=0;mode<4;++mode) {
        std::cout << ",\"" << names[mode] << "_ns\":[";
        bool comma=false;
        for (auto t:samples[mode]) {
            if (comma) std::cout << ',';
            std::cout << t;
            comma=true;
        }
        std::cout << ']';
    }
    std::cout << "}\n";
    return 0;
} catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
}
