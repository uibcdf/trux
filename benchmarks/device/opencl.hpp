#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <CL/cl_ext.h>

constexpr auto backend = "opencl";
static cl_device_id selected = nullptr;

static void check(cl_int code) {
    if (code != CL_SUCCESS) throw std::runtime_error("OpenCL error " + std::to_string(code));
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
            cl_device_fp_config caps = 0;
            check(clGetDeviceInfo(id, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof caps, &caps, nullptr));
            require(caps & CL_FP_ROUND_TO_NEAREST, "expected FP64 round-to-nearest");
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
        program = clCreateProgramWithSource(context, 1, &source, nullptr, &err);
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
        kernel = clCreateKernel(program, "classify", &err);
        check(err);
        p = clCreateBuffer(context, CL_MEM_READ_ONLY, sites*32, nullptr, &err);
        check(err);
        ids = clCreateBuffer(context, CL_MEM_READ_ONLY, count*20, nullptr, &err);
        check(err);
        out = clCreateBuffer(context, CL_MEM_WRITE_ONLY, count, nullptr, &err);
        check(err);
        check(clSetKernelArg(kernel, 0, sizeof p, &p));
        check(clSetKernelArg(kernel, 1, sizeof ids, &ids));
        check(clSetKernelArg(kernel, 2, sizeof out, &out));
    }
    void points(const double *src, size_t n) {
        check(clEnqueueWriteBuffer(stream, p, CL_FALSE, 0, n*32, src, 0, nullptr, nullptr));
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
