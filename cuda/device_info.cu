#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern "C" int cuda_device_count() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        return -1;
    }
    return count;
}

extern "C" int cuda_device_name(int index, char* out, size_t out_len) {
    if (out == nullptr || out_len == 0) {
        return -1;
    }

    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, index);
    if (err != cudaSuccess) {
        out[0] = '\0';
        return -1;
    }

    size_t max_copy = out_len - 1;
    size_t name_len = strlen(prop.name);
    if (name_len > max_copy) {
        name_len = max_copy;
    }

    memcpy(out, prop.name, name_len);
    out[name_len] = '\0';
    return 0;
}
