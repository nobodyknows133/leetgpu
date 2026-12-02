#include <cuda_runtime.h>

__global__ void reverse_array(float* input, int N) {
    // i -> n-1-i
    int id = blockDim.x*blockIdx.x+threadIdx.x;
    if(id<N){
        if(N-1-id!=id){
            float tmp = input[id];
            input[id]=input[N-1-id];
            input[N-1-id]=tmp;
        }
    }
}

// input is device pointer
extern "C" void solve(float* input, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    reverse_array<<<blocksPerGrid, threadsPerBlock>>>(input, N);
    cudaDeviceSynchronize();
}
