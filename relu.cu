#include <cuda_runtime.h>

__global__ void relu_kernel(const float* input, float* output, int N) {
    int bx = blockIdx.x;
    int tid = bx*blockDim.x+threadIdx.x;

    if(tid<N){
        if(input[tid]<=0) output[tid]=0;
        else output[tid]=input[tid];
    }

}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
