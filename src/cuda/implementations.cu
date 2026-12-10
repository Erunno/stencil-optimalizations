#include "device.cuh"

#include <string>
#include <vector>

namespace stencil {

std::vector<Implementation> cuda_implementations() {
    std::vector<Implementation> implementations;
    add_naive(implementations);
    add_packed(implementations);
    add_warp(implementations);
    add_temporal(implementations);
    add_tile(implementations);
    add_fujita(implementations);
    return implementations;
}

std::string cuda_device_name() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    int runtime_version = 0;
    check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    return std::string(properties.name) + " (sm_" + std::to_string(properties.major) +
           std::to_string(properties.minor) + ", CUDA runtime " + std::to_string(runtime_version) + ", toolkit " +
           std::to_string(CUDART_VERSION) + ")";
}

}  // namespace stencil
