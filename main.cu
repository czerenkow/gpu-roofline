#include <cuda.h>
#include <cassert>
#include <iostream>
#include <vector>
#include <mma.h>
#include "random_gen.h"



#define CUDA_CHECK_ERROR(call)                                            \
    {                                                                     \
        cudaError_t err = call;                                           \
        if (err != cudaSuccess)                                           \
        {                                                                 \
            fprintf(stderr, "CUDA error in file '%s' in line %i : %s.\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err));         \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    }


inline void check_cuda_error() {
#if DEBUG
    cudaError_t err_sync = cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err_sync != cudaSuccess) err = err_sync;
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE); 
    }
#endif
}



size_t ceiling_devision(size_t N, size_t M) {
        return (N + M - 1) / M;
};



struct DeviceInfo {
    int sm_number;
} device_info; 


void enumarateDevices() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    int device;
    for (device = 0; device < deviceCount; ++device)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, device);
        printf("Device %d has compute capability %d.%d.\n", device, deviceProp.major, deviceProp.minor);
        {
            cudaDeviceGetAttribute(&device_info.sm_number, cudaDevAttrMultiProcessorCount, device); 
            std::clog << "SM: " << device_info.sm_number << '\n';
        }
    }
}



void initialize_cuda() {
    // Set the device to ensure that the CUDA context is initialized
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess)
    {
        std::cerr << "ERROR: Failed to set CUDA device: " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
    std::clog << "INFO: CUDA context initialised\n";
}   



struct KernelSpec {
    dim3 blocks;
    dim3 threads;
};


KernelSpec calcKernelSpec(size_t size1, size_t threads1) {
    KernelSpec res;
    res.threads = dim3(threads1);
    res.blocks = dim3(ceiling_devision(size1, threads1));
    return res;
}

void print(const KernelSpec& spec) {
    std::clog << "KernelSpec blocks: " << spec.blocks.x << ' ' << spec.blocks.y << ' ' << spec.blocks.z << ' '
              << " threads: " << spec.threads.x << ' ' << spec.threads.y << ' ' << spec.threads.z << '\n';
}




namespace benchmark_roofline {
#define real float 
#define ITER 50
#ifndef KERNEL_ITER
#   define KERNEL_ITER 10
#endif
#define M_BLOCKS 4000
#define THREADS 128


    template <typename T, int N, int M, int BLOCKSIZE>
    __global__ void testfun(T *const __restrict__ dA, T *const __restrict__ dB, T *dC) {
        T *sA = dA + threadIdx.x + blockIdx.x * BLOCKSIZE * M;
        T *sB = dB + threadIdx.x + blockIdx.x * BLOCKSIZE * M;

        T sum = 0;

        //#pragma unroll 1
        for (int i = 0; i < M; i += 2) {
            T a = sA[i * BLOCKSIZE];
            T b = sB[i * BLOCKSIZE];
            T v = a - b;
            T a2 = sA[(i + 1) * BLOCKSIZE];
            T b2 = sB[(i + 1) * BLOCKSIZE];
            T v2 = a2 - b2;
            //#pragma unroll N
            for (int i = 0; i < N; i++) {
                v = v * a - b;
                v2 = v2 * a - b;
            }
            sum += v + v2;
        }
        if (threadIdx.x == 0)
            dC[blockIdx.x] = sum;
    }    


    struct Stat {
        double mem_bandwidth;
        double flops;
    };

    struct StatSummary {
        double avg_mem_bandwidth;
        double median_mem_bandwidth;
        double max_mem_bandwidth;
        double avg_flops;
        double median_flops;
        double max_flops;
    };    

    StatSummary compute_stat_summary(const std::vector<Stat>& stats) {
        StatSummary summary{};
        if (stats.empty()) return summary;

        std::vector<double> mem_bandwidths, flops;
        mem_bandwidths.reserve(stats.size());
        flops.reserve(stats.size());

        // Accumulate for average
        double sum_mem = 0, sum_flops = 0;
        for (const auto& s : stats) {
            mem_bandwidths.push_back(s.mem_bandwidth);
            flops.push_back(s.flops);
            sum_mem += s.mem_bandwidth;
            sum_flops += s.flops;
        }

        summary.avg_mem_bandwidth = sum_mem / stats.size();
        summary.avg_flops = sum_flops / stats.size();

        // Median
        auto compute_median = [](std::vector<double>& vec) -> double {
            std::sort(vec.begin(), vec.end());
            size_t n = vec.size();
            if (n % 2 == 0) {
                return (vec[n/2 - 1] + vec[n/2]) / 2.0;
            } else {
                return vec[n/2];
            }
        };

        summary.median_mem_bandwidth = compute_median(mem_bandwidths);
        summary.median_flops = compute_median(flops);
        summary.max_mem_bandwidth = mem_bandwidths[stats.size() - 1];
        summary.max_flops = flops[stats.size() - 1];

        return summary;
    }


    void benchmark() {
        std::cout << "GRID-STRIDE\n";
        int maxActiveBlocks;
        CUDA_CHECK_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxActiveBlocks, &testfun<real, KERNEL_ITER, M_BLOCKS, THREADS>, THREADS, 0));
        std::cout << "maxActiveBlocksPerSM: " << maxActiveBlocks << '\n';
        const int blockCountTotal = device_info.sm_number * maxActiveBlocks;
        std::cout << "BlocksTotal: " << blockCountTotal << '\n';

        const size_t size =  blockCountTotal * M_BLOCKS * THREADS;
        const size_t size_bytes = size * sizeof(real);
        std::cout << "SizeArray: " << size_bytes/(1024.0*1024.0) << " MB\n";


        std::vector<real> arr_a = generate_random_vector<real>(size, -1.0, 1.0);
        std::vector<real> arr_b = generate_random_vector<real>(size, -1.0, 1.0);
        std::vector<real> arr_c(size), arr_c_gpu_res(size);

        real *arr_a_gpu, *arr_b_gpu, *arr_c_gpu;

        CUDA_CHECK_ERROR(cudaMalloc(&arr_a_gpu, size_bytes));
        CUDA_CHECK_ERROR(cudaMalloc(&arr_b_gpu, size_bytes));
        CUDA_CHECK_ERROR(cudaMalloc(&arr_c_gpu, size_bytes));

        cudaMemcpy(arr_a_gpu, arr_a.data(), size_bytes, cudaMemcpyDefault);
        cudaMemcpy(arr_b_gpu, arr_b.data(), size_bytes, cudaMemcpyDefault);

        const size_t data_moved = 2 * size_bytes; // 2 arrays READ
        // kernel load 2*real and executes 
        const double flops_per_kernel_loop = 3.0 + KERNEL_ITER * 4.0;
        // In the kernel, each loop loads 4x elements
        const double flops_intensity = flops_per_kernel_loop / (4.0 * sizeof(real));
        std::cout << "flops_intensity: " << flops_intensity << " Fl/B\n";
        std::cout << "DataMoved: " << data_moved/(1024.0*1024.0) << " MB\n";

        std::vector<Stat> stats;

        for (int i = 0; i < ITER; i++) {
            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
            cudaEventRecord(start);
            testfun<real, KERNEL_ITER, M_BLOCKS, THREADS><<<blockCountTotal, THREADS>>>(arr_a_gpu, arr_b_gpu, arr_c_gpu);
            check_cuda_error();
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float elapsedTime;
            cudaEventElapsedTime(&elapsedTime, start, stop);
            cudaEventDestroy(start);
            cudaEventDestroy(stop);


            const double mem_bandwidth = data_moved /(1024.0*1024.0*1024.0) / (elapsedTime / 1000.0);
            const size_t kernel_count = blockCountTotal * THREADS;
            const double flops = double(kernel_count*flops_per_kernel_loop*M_BLOCKS/2) / (elapsedTime / 1000.0) / 1e9;
            std::cout << " time: " << elapsedTime << " ms";
            std::cout << " memory_bandwidth: " << mem_bandwidth << " GB/s";
            std::cout << " flops: " << flops << " GFl/s";
            std::cout << '\n';
            stats.push_back(Stat{.mem_bandwidth=mem_bandwidth, .flops=flops});
        }

        StatSummary summary = compute_stat_summary(stats);
        
        std::cout << "[AVG] flops_intensity: " << flops_intensity << " Fl/B";
        std::cout << "  memory_bandwidth: " << summary.avg_mem_bandwidth << " GB/s";
        std::cout << "  flops: " << summary.avg_flops << " GFl/s";
        std::cout << '\n';

        std::cout << "[MEDIAN] flops_intensity: " << flops_intensity << " Fl/B";
        std::cout << "  memory_bandwidth: " << summary.median_mem_bandwidth << " GB/s";
        std::cout << "  flops: " << summary.median_flops << " GFl/s";
        std::cout << '\n';

        std::cout << "[MAX] flops_intensity: " << flops_intensity << " Fl/B";
        std::cout << "  memory_bandwidth: " << summary.max_mem_bandwidth << " GB/s";
        std::cout << "  flops: " << summary.max_flops << " GFl/s";
        std::cout << '\n';

        CUDA_CHECK_ERROR(cudaFree(arr_a_gpu));
        CUDA_CHECK_ERROR(cudaFree(arr_b_gpu));
        CUDA_CHECK_ERROR(cudaFree(arr_c_gpu));
    }
}



int main(int argc, char **argv) {
    enumarateDevices();
    initialize_cuda();
    benchmark_roofline::benchmark();
    return 0;
}

