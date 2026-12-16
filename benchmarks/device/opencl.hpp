#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <CL/cl_ext.h>

#if defined(TRX_SINGLE) + defined(TRX_MIXED) + defined(TRX_PROBE) > 1
#error "select one OpenCL filter"
#endif

#if defined(TRX_SINGLE)
using SiteValue = float;
constexpr auto backend = "opencl-single";
constexpr auto entry = "classify_single";
#else
using SiteValue = double;
#if defined(TRX_MIXED)
constexpr auto backend = "opencl-mixed";
constexpr auto entry = "classify_mixed";
#elif defined(TRX_PROBE)
constexpr auto backend = "opencl-probe";
constexpr auto entry = "classify_probe";
#else
constexpr auto backend = "opencl";
constexpr auto entry = "classify";
#endif
#endif

static std::string kernel_source(const char *body) {
#if defined(TRX_MIXED)
    // OpenCL C has no namespaces. Give the first pass private names,
    // then compile the same scalar body again for FP64 and one kernel.
    std::string first = "#define TRX_NARROW\n#define TRX_BODY_ONLY\n";
    std::string end = "\n#undef TRX_NARROW\n#undef TRX_BODY_ONLY\n";
    for (std::string name : {"TrxInput", "TrxReal", "TrxVec", "trx_sub", "trx_dot",
                             "trx_cross", "trx_abs", "trx_max", "trx_span", "trx_power"}) {
        first += "#define " + name + " " + name + "32\n";
        end += "#undef " + name + "\n";
    }
    return first + body + end + "#define TRX_MIXED\n" + body;
#elif defined(TRX_SINGLE)
    return std::string("#define TRX_SINGLE\n") + body;
#elif defined(TRX_PROBE)
    return std::string("#define TRX_NARROW\n") + body;
#else
    return body;
#endif
}

static cl_device_id selected = nullptr;

static void check(cl_int code) {
    if (code != CL_SUCCESS) throw std::runtime_error("OpenCL error " + std::to_string(code));
}

static void check_precision(cl_device_id id, cl_device_info field, const char *error) {
    cl_device_fp_config caps = 0;
    check(clGetDeviceInfo(id, field, sizeof caps, &caps, nullptr));
    constexpr auto required = CL_FP_ROUND_TO_NEAREST | CL_FP_DENORM;
    require((caps & required) == required, error);
}

static void select_device(const unsigned char *uuid) {
    cl_uint n = 0;
    check(clGetPlatformIDs(0, nullptr, &n));
    std::vector<cl_platform_id> platforms(n);
    check(clGetPlatformIDs(n, platforms.data(), nullptr));
    for (auto platform : platforms) {
        auto status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &n);
        if (status == CL_DEVICE_NOT_FOUND) continue;
        check(status);
        std::vector<cl_device_id> devices(n);
        check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, n, devices.data(), nullptr));
        for (auto id : devices) {
            unsigned char key[16];
            if (clGetDeviceInfo(id, CL_DEVICE_UUID_KHR, sizeof key, key, nullptr) != CL_SUCCESS ||
                std::memcmp(uuid, key, sizeof key)) continue;
            require(selected == nullptr, "ambiguous OpenCL UUID");
#if defined(TRX_SINGLE) || defined(TRX_MIXED) || defined(TRX_PROBE)
            check_precision(id, CL_DEVICE_SINGLE_FP_CONFIG, "need round-to-nearest and FP32 denormals");
#endif
#ifndef TRX_SINGLE
            check_precision(id, CL_DEVICE_DOUBLE_FP_CONFIG, "need round-to-nearest and FP64 denormals");
#endif
            selected = id;
        }
    }
    require(selected != nullptr, "no matching OpenCL device with UUID");
}

struct Device {
    cl_context context;
    cl_command_queue stream;
    cl_program program;
    cl_kernel kernel;
    cl_mem p, ids, out;

    Device(size_t sites, size_t count, const char *source) {
        cl_int err;
        context = clCreateContext(nullptr, 1, &selected, nullptr, nullptr, &err);
        check(err);
        stream = clCreateCommandQueue(context, selected, 0, &err);
        check(err);
        const auto text = kernel_source(source);
        const char *code = text.c_str();
        program = clCreateProgramWithSource(context, 1, &code, nullptr, &err);
        check(err);
        err = clBuildProgram(program, 1, &selected, "-cl-std=CL1.2", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t n = 0;
            check(clGetProgramBuildInfo(program, selected, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n));
            std::vector<char> text(n+1);
            check(clGetProgramBuildInfo(program, selected, CL_PROGRAM_BUILD_LOG, n, text.data(), nullptr));
            std::cerr << text.data() << '\n';
            check(err);
        }
        kernel = clCreateKernel(program, entry, &err);
        check(err);
        p = clCreateBuffer(context, CL_MEM_READ_ONLY, sites*4*sizeof(SiteValue), nullptr, &err);
        check(err);
        ids = clCreateBuffer(context, CL_MEM_READ_ONLY, count*20, nullptr, &err);
        check(err);
        out = clCreateBuffer(context, CL_MEM_WRITE_ONLY, count, nullptr, &err);
        check(err);
        check(clSetKernelArg(kernel, 0, sizeof p, &p));
        check(clSetKernelArg(kernel, 1, sizeof ids, &ids));
        check(clSetKernelArg(kernel, 2, sizeof out, &out));
    }
    void points(const SiteValue *src, size_t n) {
        check(clEnqueueWriteBuffer(stream, p, CL_FALSE, 0, n*4*sizeof(SiteValue), src, 0, nullptr, nullptr));
    }
    void queries(const unsigned *src, size_t n) {
        check(clEnqueueWriteBuffer(stream, ids, CL_FALSE, 0, n*20, src, 0, nullptr, nullptr));
    }
    void download(unsigned char *dst, size_t n) {
        check(clEnqueueReadBuffer(stream, out, CL_FALSE, 0, n, dst, 0, nullptr, nullptr));
    }
    void run(unsigned n, unsigned weighted) {
        size_t global = padded(n), local = block;
        check(clSetKernelArg(kernel, 3, sizeof n, &n));
        check(clSetKernelArg(kernel, 4, sizeof weighted, &weighted));
        check(clEnqueueNDRangeKernel(stream, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
    }
    void wait() { check(clFinish(stream)); }
    void close() {
        check(clReleaseMemObject(out));
        check(clReleaseMemObject(ids));
        check(clReleaseMemObject(p));
        check(clReleaseKernel(kernel));
        check(clReleaseProgram(program));
        check(clReleaseCommandQueue(stream));
        check(clReleaseContext(context));
    }
};
