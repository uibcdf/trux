// Observe the cooperative launch chosen by the unmodified timing binary.
// Load only in a separate, single-threaded CUDA control process.
#include <cstdio>
#include <cupti.h>

namespace {
CUpti_SubscriberHandle subscriber;
int output;

void CUPTIAPI record(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *event) {
    auto *info = static_cast<const CUpti_CallbackData *>(event);
    if (info->callbackSite != CUPTI_API_ENTER) return;
    auto *params = static_cast<const cudaLaunchCooperativeKernel_v9000_params *>(
        info->functionParams);
    dprintf(output, "%u %u %s\n", params->gridDim.x, params->gridDim.y,
            info->symbolName ? info->symbolName : "unknown");
}
}

extern "C" int start_trace(int fd) {
    output = fd;
    auto status = cuptiSubscribe(&subscriber, record, nullptr);
    if (status != CUPTI_SUCCESS) return status;
    status = cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API,
                                CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000);
    if (status != CUPTI_SUCCESS) cuptiUnsubscribe(subscriber);
    return status;
}

extern "C" int stop_trace() {
    return cuptiUnsubscribe(subscriber);
}
