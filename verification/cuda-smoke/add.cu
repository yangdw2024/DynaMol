#include <cuda_runtime.h>
#include <cstdio>

__global__ void add(const float* a, const float* b, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = a[i] + b[i];
}

extern "C" int run_add(const float* a, const float* b, float* output, int n) {
    cudaDeviceProp device{};
    cudaError_t status = cudaGetDeviceProperties(&device, 0);
    if (status != cudaSuccess) return status;
    std::printf("device=%s compute=%d.%d\n", device.name, device.major, device.minor);
    const size_t bytes = n * sizeof(float);
    float* data = nullptr;
    status = cudaMalloc(&data, 3 * bytes);
    if (status != cudaSuccess) return status;
    status = cudaMemcpy(data, a, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(data + n, b, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        add<<<(n + 127) / 128, 128>>>(data, data + n, data + 2 * n, n);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaMemcpy(output, data + 2 * n, bytes, cudaMemcpyDeviceToHost);
    cudaError_t release = cudaFree(data);
    return status == cudaSuccess ? release : status;
}
