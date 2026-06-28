#ifdef __INTELLISENSE__
#define __CUDACC__
#endif

#include "cuda.h"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <iostream>
#include <stdio.h>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>

//#define USE_NVTX

#ifdef USE_NVTX
#include <nvtx3\nvtx3.hpp>
#endif

/* - CUDA Accessible Values

▶ gridDim.[x|y|z]: Size of the grid in the x, y and z dimension respectively. These values are
the same for all threads and are part of the execution configuration set at kernel launch.

▶ blockDim.[x|y|z]: Size of the block in the x, y and z dimension respectively. These values are
the same for all threads and are part of the execution configuration set at kernel launch.

▶ blockIdx.[x|y|z]: Index of the block in the x, y and z dimension respectively. These values
will differ among threads, to indicate which thread block is executing.

▶ threadIdx.[x|y|z]: Index of the thread in the x, y and z dimension respectively. These values
will differ among threads, to indicate which thread is executing.

*/

/* Triple Chevron Notation

▶ The first two parameters to the triple chevron notation are the grid dimensions and the thread block 
dimensions, respectively.

*/

/*

Lock the GPU time with `nvidia-smi -lgc 2800` and reset with nvidia-smi -rgc


cuobjdump: https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html
TODO: Explore using nvdisasm to get more detailed info including source level info.


TODO - Test actual workload on same memory more..


Profiling: C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.1.1\host\target-windows-x64\nsys.exe" profile -o test ./CUDAMemoryTypes.exe
- Open the trace in C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3\host-windows-x64\nsys-ui.exe

*/

#define XSTR(s) STR(s)
#define STR(s) #s

// x = function call
// y = error string
#define cudaCheck(x, ...) { cudaError_t cudaError = x; if (cudaError != cudaSuccess) { fprintf(stderr, "CUDA ERROR: " XSTR(x) ": " __VA_ARGS__); fprintf(stderr, "\nCUDA ERROR STRING: %s\n", cudaGetErrorString(cudaError)); __debugbreak(); } }
namespace GlobalTestSetup
{
    static constexpr int arraySize = 1024 * 1024 * 4;
    static constexpr int kernelRunCount = 128;
    static FILE* outFile = nullptr;
}
#define writeLine(...) do { printf(__VA_ARGS__); fprintf(GlobalTestSetup::outFile, __VA_ARGS__); } while (0)

static cudaDeviceProp deviceProperties;

enum class TestType
{
    Add_AtomicPerValuePerThread,
    Add_AtomicPerThread,
    Add_ReduceAddSyncPerWarp,
    Add_AtomicSharedPerThread,
    Add_SharedUniqueEntryPerThread,
    Add_SharedWithReduceAddSyncPerWarp,
    Add_CPUSingleThreaded,
    Maximum
};

static const char* testTypeNames[] = 
{
    "Add_AtomicPerValuePerThread",
    "Add_AtomicPerThread",
    "Add_ReduceAddSyncPerWarp",
    "Add_AtomicSharedPerThread",
    "Add_SharedUniqueEntryPerThread",
    "Add_SharedWithReduceAddSyncPerWarp",
    "Add_CPUSingleThreaded"
};
static_assert((sizeof(testTypeNames) / sizeof(testTypeNames[0])) == (int)TestType::Maximum, "Size Mismatch");

struct AverageTimer
{
    float minimum = FLT_MAX;
    float maximum = 0.0f;
    float total = 0.0f;
    int count = 0;// -1024; // Ignore first x results 

    void add(float f)
    {
        count++;
        if (count >= 0)
        {
            minimum = std::min<float>(minimum, f);
            maximum = std::max<float>(maximum, f);
            total += f;
        }
    }

    float average() const
    {
        if (count == 0) return NAN;
        return total / static_cast<float>(count);
    }

    void print() const
    {
        writeLine("%12.4f, %12.4f, %12.4f, %10i", average(), minimum, maximum, count);
    }
};

using KernelFunction = void (*)(int*, const int*);

template<unsigned int VALUES_PER_THREAD>
__global__ void Add_AtomicPerValuePerThread(int* output, const int* input)
{
    const unsigned int workIndex = (threadIdx.x + (blockDim.x * blockIdx.x)) * VALUES_PER_THREAD;

    for (unsigned int i = 0; i < VALUES_PER_THREAD; i++)
    {
        int value = input[workIndex + i];
        atomicAdd(&output[0], value);
    }
}

template<unsigned int VALUES_PER_THREAD>
__global__ void Add_AtomicPerThread(int* output, const int* input)
{
    const unsigned int workIndex = (threadIdx.x + (blockDim.x * blockIdx.x)) * VALUES_PER_THREAD;

    int total = 0;    
    for (unsigned int i = 0; i < VALUES_PER_THREAD; i++)
    {
        total += input[workIndex + i];
    }
    atomicAdd(&output[0], total);
}

template<unsigned int VALUES_PER_THREAD>
__global__ void Add_ReduceAddSyncPerWarp(int* output, const int* input)
{
   const unsigned int workIndex = (threadIdx.x + (blockDim.x * blockIdx.x)) * VALUES_PER_THREAD;

    int total = 0;
    for (unsigned int i = 0; i < VALUES_PER_THREAD; i++)
    {
        total += input[workIndex + i];
    }

    // Sum of all 32 threads in a given warp
    int blockTotal = __reduce_add_sync(0xFFFFFFFF, total);

    // First of every 32 threads atomically increments final output
    if ((threadIdx.x & 31) == 0)
    {
        atomicAdd(&output[0], blockTotal);
    }
}

// Here every thread atomically increments shared memory, then 1 thread from the block does a final atomic increment.
template<unsigned int VALUES_PER_THREAD>
__global__ void Add_AtomicSharedPerThread(int* output, const int* input)
{
    __shared__ int sharedData;
    if (threadIdx.x == 0)
    {
        sharedData = 0;
    }
    __syncthreads();

    const unsigned int workIndex = (threadIdx.x + (blockDim.x * blockIdx.x)) * VALUES_PER_THREAD;

    int total = 0;
    for (unsigned int i = 0; i < VALUES_PER_THREAD; i++)
    {
        total += input[workIndex + i];
    }

    atomicAdd(&sharedData, total);

    __syncthreads();

    if (threadIdx.x == 0)
    {
        atomicAdd(&output[0], sharedData);
    }
}

// Here instead of atomically incrementing a single shared data between threads, each increments its own shared value
// Then the final thread loops over this and sums them.
template<unsigned int VALUES_PER_THREAD>
__global__ void Add_SharedUniqueEntryPerThread(int* output, const int* input) // Global atomic increments = Total Threads / Block Size
{
    constexpr int SHARED_DATA_LENGTH = 1024;
    __shared__ int sharedData[SHARED_DATA_LENGTH];

    const unsigned int workIndex = (threadIdx.x + (blockDim.x * blockIdx.x)) * VALUES_PER_THREAD;

    int total = 0;
    for (unsigned int i = 0; i < VALUES_PER_THREAD; i++)
    {
        total += input[workIndex + i];
    }
    sharedData[threadIdx.x] = total;
    
    __syncthreads();

    if (threadIdx.x == 0) // First thread in the block loops over all shared data.
    {
        int blockTotal = 0;
        for (int i = 0; i < blockDim.x; i++)
        {
            blockTotal += sharedData[i];
        }
        atomicAdd(&output[0], blockTotal);
    }
}

// Here we attempt to reduce the final workload of a single thread while using shared memory
template<unsigned int VALUES_PER_THREAD, unsigned int BLOCK_SIZE>
__global__ void Add_SharedWithReduceAddSyncPerWarp(int* output, const int* input) // Global atomic increments = Total Threads / Block Size
{
    constexpr int SHARED_DATA_LENGTH = (BLOCK_SIZE / 32) > 0 ? (BLOCK_SIZE / 32) : 1;
    __shared__ int sharedData[SHARED_DATA_LENGTH];

    const unsigned int workIndex = (threadIdx.x + (blockDim.x * blockIdx.x)) * VALUES_PER_THREAD;

    int total = 0;
    for (unsigned int i = 0; i < VALUES_PER_THREAD; i++)
    {
        total += input[workIndex + i];
    }

    int warpTotal = __reduce_add_sync(0xFFFFFFFF, total);

    if ((threadIdx.x & 31) == 0) // Each warp sums all threads in that warp.
    {
        // Divide by warp count
        sharedData[threadIdx.x / 32] = warpTotal;
    }
   
    __syncthreads();

    if (threadIdx.x == 0)
    {
        int blockTotal = 0;
        for (unsigned int i = 0; i < SHARED_DATA_LENGTH; i++)
        {
            blockTotal += sharedData[i];
        }

        atomicAdd(&output[0], blockTotal);
    }
}

float CPUReferenceSingleThreaded(int* input, int arraySize, int expectedArraySumValue)
{
    std::chrono::high_resolution_clock::time_point startTime = std::chrono::high_resolution_clock::now();

    int total = 0;

    for (volatile size_t runCount = 0; runCount < GlobalTestSetup::kernelRunCount; runCount++)
    {
        for (volatile int i = 0; i < arraySize; i++)
        {
            total += input[i];
        }
    }

    float timeMS = std::chrono::duration<float>(std::chrono::high_resolution_clock::now() - startTime).count() * 1000.0f;

    if (total != expectedArraySumValue)
    {
        printf("CPU Reference Counting Error\n");
    }

    return timeMS;
}

struct TestScenarioBase
{
    AverageTimer timer;
    virtual void runTest(cudaStream_t stream, int* outputData, int* inputData) = 0;
    virtual void getMinGridSizeAndBlockSize(int* minGridSize, int* blockSize) const = 0;
    virtual std::string name() const = 0;
    virtual TestType getTestType() const = 0;
    virtual unsigned int getGridSize() const = 0;
    virtual unsigned int getTotalWarps() const = 0;
    virtual void print() const = 0;
};
using TestScenarioList = std::vector<std::unique_ptr<TestScenarioBase>>;

template<TestType TEST_TYPE, unsigned int VALUES_PER_THREAD, unsigned int BLOCK_SIZE>
struct TestScenario final : public TestScenarioBase
{
    void runTest(cudaStream_t stream, int* outputData, int* inputData) override
    {
        const unsigned int gridSize = getGridSize();

        if (gridSize == 0)
            return;

        KernelFunction fnc = getFunction();

        for (size_t runCount = 0; runCount < GlobalTestSetup::kernelRunCount; runCount++)
        {
            fnc <<< gridSize, BLOCK_SIZE, 0, stream >>> (outputData, inputData);
        }
    }

    KernelFunction getFunction() const
    {
        if constexpr (TEST_TYPE == TestType::Add_AtomicPerValuePerThread)
        {
            return Add_AtomicPerValuePerThread<VALUES_PER_THREAD>;
        }
        else if constexpr (TEST_TYPE == TestType::Add_AtomicPerThread)
        {
            return Add_AtomicPerThread<VALUES_PER_THREAD> ;
        }
        else if constexpr (TEST_TYPE == TestType::Add_ReduceAddSyncPerWarp)
        {
            return Add_ReduceAddSyncPerWarp<VALUES_PER_THREAD>;
        }
        else if constexpr (TEST_TYPE == TestType::Add_AtomicSharedPerThread)
        {
            return Add_AtomicSharedPerThread<VALUES_PER_THREAD>;
        }
        else if constexpr (TEST_TYPE == TestType::Add_SharedUniqueEntryPerThread)
        {
            return Add_SharedUniqueEntryPerThread<VALUES_PER_THREAD>;
        }
        else if constexpr (TEST_TYPE == TestType::Add_SharedWithReduceAddSyncPerWarp)
        {
            return Add_SharedWithReduceAddSyncPerWarp<VALUES_PER_THREAD, BLOCK_SIZE>;
        }
        else
        {
            printf("Missing Test Entry\n");
            __debugbreak();            
            return nullptr;
        }
    }

    void getMinGridSizeAndBlockSize(int* minGridSize, int* blockSize) const override
    {
        cudaCheck(cudaOccupancyMaxPotentialBlockSize(minGridSize, blockSize, getFunction()));
    }

    float getOccupancy(int gridSize, int blockSize) const
    {
        if (TEST_TYPE == TestType::Add_CPUSingleThreaded)
            return 1.0f;

        // Ignoring memory and register constraints currently
        const int threadBlocksPerSM = deviceProperties.maxThreadsPerMultiProcessor / blockSize;
        const float threadOccupancy = std::min(1.0f, static_cast<float>(blockSize * threadBlocksPerSM) / static_cast<float>(deviceProperties.maxThreadsPerMultiProcessor));

        const int maximumThreadsActive = deviceProperties.maxBlocksPerMultiProcessor * blockSize;
        const float blockOccupancy = std::min(1.0f,static_cast<float>(maximumThreadsActive) / static_cast<float>(deviceProperties.maxThreadsPerMultiProcessor));

        return std::min(threadOccupancy, blockOccupancy);
    }

    std::string name() const override
    {
        char cbfr[512];
        sprintf_s(cbfr, "%30s<%7u,%4u>", testTypeNames[(size_t)TEST_TYPE], VALUES_PER_THREAD, BLOCK_SIZE);
        return std::string(cbfr);
    }

    TestType getTestType() const override
    {
        return TEST_TYPE;
    }

    unsigned int getGridSize() const override
    {
        if (TEST_TYPE == TestType::Add_CPUSingleThreaded)
            return 1;

        const unsigned int gridSize = GlobalTestSetup::arraySize / (BLOCK_SIZE * VALUES_PER_THREAD);
        return gridSize;
    }

    unsigned int getTotalWarps() const override
    {
        if (TEST_TYPE == TestType::Add_CPUSingleThreaded)
            return 1;

        unsigned int warpsPerBlock = BLOCK_SIZE / 32;
        return getGridSize() * warpsPerBlock;
    }

    void print() const override
    {
        float occupancy = getOccupancy(getGridSize(), (int)BLOCK_SIZE);
        writeLine("%50s, %12u, %12u, ", name().c_str(), getGridSize(), getTotalWarps());
        timer.print();
        writeLine(", %12.5f", occupancy);
        writeLine("\n");
    }
};



void runCUDATests(TestScenarioList& testScenarios, int millisecondsPerTest)
{
    const int arraySize = GlobalTestSetup::arraySize;

    std::vector<int> arrayData;
    arrayData.resize(arraySize);
    int expectedArraySumValue = 0;
    int* cudaDataInput;
    int* cudaDataOutput;
    
    srand(time(NULL));
    for (int i = 0; i < arraySize; i++)
    {
        const int randomInt = rand() % 16;
        arrayData[i] = randomInt;
        expectedArraySumValue += randomInt;
    }

    expectedArraySumValue *= GlobalTestSetup::kernelRunCount;

    cudaCheck(cudaMalloc((void**)&cudaDataInput, arraySize * sizeof(int)));

    // Copy input vectors from host memory to GPU buffers.
    cudaCheck(cudaMemcpy(cudaDataInput, arrayData.data(), arraySize * sizeof(int), cudaMemcpyHostToDevice));

    cudaCheck(cudaMalloc((void**)&cudaDataOutput, sizeof(int)));

    cudaStream_t stream;
    cudaCheck(cudaStreamCreate(&stream), "Failed To Create Stream");

    cudaEvent_t startEvent, endEvent;
    cudaCheck(cudaEventCreate(&startEvent));
    cudaCheck(cudaEventCreate(&endEvent));

    for (std::unique_ptr<TestScenarioBase>& scenario : testScenarios)
    {
#ifdef USE_NVTX
        nvtx3::scoped_range nvtxScopedRange("Scenario: %s", scenario->name().c_str());
#endif

        std::chrono::steady_clock::time_point startTestTime = std::chrono::steady_clock::now();

        // Run each test for millisecondsPerTest
        while ((std::chrono::steady_clock::now() - startTestTime) < std::chrono::milliseconds(millisecondsPerTest))
        {
#ifdef USE_NVTX
            nvtx3::scoped_range nvtxScopedRange("Scenario Run");
#endif

            if (scenario->getTestType() == TestType::Add_CPUSingleThreaded)
            {
                float timeMS = CPUReferenceSingleThreaded(arrayData.data(), arraySize, expectedArraySumValue);
                scenario->timer.add(timeMS);
            }
            else // GPU Tests
            {
                // Initialise output memory to zero
                const int zeroInt = 0;
                cudaCheck(cudaMemcpy(cudaDataOutput, &zeroInt, sizeof(int), cudaMemcpyHostToDevice));

                // Launch GPU Work
                {
                    cudaCheck(cudaEventRecord(startEvent, stream));

                    scenario->runTest(stream, cudaDataOutput, cudaDataInput);

                    cudaCheck(cudaGetLastError(), "Kernel Launch Failed");

                    cudaCheck(cudaEventRecord(endEvent, stream));
                }

                // cudaDeviceSynchronize waits for the kernel to finish, and returns
                // any errors encountered during the launch.
                cudaCheck(cudaDeviceSynchronize());
                cudaCheck(cudaStreamSynchronize(stream));

                float timeMS = 0.0f;
                cudaCheck(cudaEventElapsedTime(&timeMS, startEvent, endEvent));

                // Copy output vector from GPU buffer to host memory.
                int returnedValue = 0;
                cudaCheck(cudaMemcpy(&returnedValue, cudaDataOutput, sizeof(int), cudaMemcpyDeviceToHost));

                if (returnedValue != expectedArraySumValue)
                {
                    printf("Test has returned erroneous value: %s\n", scenario->name().c_str());
                    printf("Returned Value Was %i - Expected: %i\n", returnedValue, expectedArraySumValue);
                    __debugbreak();
                }

                scenario->timer.add(timeMS);
            }
        }

        scenario->print();
    }  

    cudaCheck(cudaEventDestroy(startEvent));
    cudaCheck(cudaEventDestroy(endEvent));
    cudaCheck(cudaStreamDestroy(stream));

    cudaCheck(cudaFree(cudaDataOutput));
    cudaCheck(cudaFree(cudaDataInput));
}

void enumerateDevices()
{
    int deviceCount = 0;
    cudaCheck(cudaGetDeviceCount(&deviceCount));
    for (int deviceNo = 0; deviceNo < deviceCount; deviceNo++)
    {
        cudaError_t cudaStatus;

        cudaStatus = cudaGetDeviceProperties(&deviceProperties, deviceNo);
        if (cudaStatus != cudaSuccess)
        {
            continue;
        }
        std::cout << "Device " << deviceNo << ":\n";
        std::cout << "  " << "Name:                        " << &deviceProperties.name[0] << "\n";
        std::cout << "  " << "WarpSize:                    " << deviceProperties.warpSize << "\n";
        std::cout << "  " << "MaxThreadsPerBlock:          " << deviceProperties.maxThreadsPerBlock << "\n";
        std::cout << "  " << "MaxGridSize(X):              " << deviceProperties.maxGridSize[0] << "\n";
        std::cout << "  " << "MaxGridSize(Y):              " << deviceProperties.maxGridSize[1] << "\n";
        std::cout << "  " << "MaxGridSize(Z):              " << deviceProperties.maxGridSize[2] << "\n";
        std::cout << "  " << "MaxThreadsDim(X):            " << deviceProperties.maxThreadsDim[0] << "\n";
        std::cout << "  " << "MaxThreadsDim(Y):            " << deviceProperties.maxThreadsDim[1] << "\n";
        std::cout << "  " << "MaxThreadsDim(Z):            " << deviceProperties.maxThreadsDim[2] << "\n";
        std::cout << "  " << "SharedMemPerBlock:           " << deviceProperties.sharedMemPerBlock << "\n";
        std::cout << "  " << "SharedMemPerMultiprocessor:  " << deviceProperties.sharedMemPerMultiprocessor << "\n";
        std::cout << "  " << "MaxThreadsPerMultiProcessor: " << deviceProperties.maxThreadsPerMultiProcessor << "\n";
        std::cout << "  " << "MaxBlocksPerMultiProcessor:  " << deviceProperties.maxBlocksPerMultiProcessor << "\n";
        std::cout << "  " << "MultiProcessorCount:         " << deviceProperties.multiProcessorCount << "\n";

        cudaDevResource devResource;
        cudaCheck(cudaDeviceGetDevResource(deviceNo, &devResource, cudaDevResourceTypeSm));
        std::cout << "  " << "SMCount:                     " << devResource.sm.smCount << "\n";
        std::cout << "  " << "MinSMPartitionSize:          " << devResource.sm.minSmPartitionSize << "\n";
        std::cout << "  " << "SMCoscheduledAlignment:      " << devResource.sm.smCoscheduledAlignment << "\n";
        cudaCheck(cudaDeviceGetDevResource(deviceNo, &devResource, cudaDevResourceTypeWorkqueueConfig));
        std::cout << "  " << "WQConcurrencyLimit:          " << devResource.wqConfig.wqConcurrencyLimit << "\n";

        std::cout << "\n";
    }
}

int main()
{
#ifdef USE_NVTX
    NVTX3_FUNC_RANGE();
#endif

    // Open output file
    {
        char outFileName[512];
        sprintf_s(outFileName, "Results_%ix%i.txt", GlobalTestSetup::arraySize, GlobalTestSetup::kernelRunCount);
        GlobalTestSetup::outFile = fopen(outFileName, "w");
        if (GlobalTestSetup::outFile == nullptr)
        {
            printf("Failed to open file %s for write\n", outFileName);
            return 1;
        }
    }

    TestScenarioList testScenarios;

    testScenarios.emplace_back(new TestScenario<TestType::Add_CPUSingleThreaded, 1, 1>());

    // Special tests
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 32, 32>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 128, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 512, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 1024, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 2048, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 4096, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 8192, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 16384, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, GlobalTestSetup::arraySize / 32768, 512>());

    // 768 Tests
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 8, 1>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 8, 1>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 8, 1>());

    // 1 sum per thread - differing block sizes
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 1, 32>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 1, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 1, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 1, 1024>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 1, 32>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 1, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 1, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 1, 1024>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 1, 32>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 1, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 1, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 1, 1024>());

    // Increasing thread sum sizes @ block size = 512
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 4, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 8, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 16, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 32, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 64, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 128, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 256, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 512, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 1024, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 2048, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 4096, 512>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 4, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 8, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 16, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 32, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 64, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 128, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 256, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 512, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 1024, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 2048, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 4096, 512>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 4, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 8, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 16, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 32, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 64, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 128, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 256, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 512, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 1024, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 2048, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 4096, 512>());

    // 64 block size tests
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 1, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 2, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 4, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 8, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 16, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerValuePerThread, 32, 64>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 1, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 2, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 4, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 8, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 16, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicPerThread, 32, 64>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 1, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 2, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 4, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 8, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 16, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_ReduceAddSyncPerWarp, 32, 64>());

    // Shared Tests
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 1, 32>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 4, 32>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 16, 32>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 1, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 4, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 16, 64>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 1, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 4, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 16, 128>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 4, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 8, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 16, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 32, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 64, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 128, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 256, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 512, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 1024, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 2048, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 4096, 512>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 1, 1024>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 32, 1024>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 128, 1024>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_AtomicSharedPerThread, 512, 1024>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 1, 32>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 1, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 1, 1024>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 32, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 64, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 128, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 512, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 1024, 64>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 1, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 4, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 8, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 16, 128>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 1, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 4, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedUniqueEntryPerThread, 16, 512>());


    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 1, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 4, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 8, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 16, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 32, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 128, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 512, 64>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 1024, 64>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 1, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 4, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 8, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 16, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 32, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 128, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 512, 128>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 1024, 128>());

    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 1, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 4, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 8, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 16, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 32, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 128, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 512, 512>());
    testScenarios.emplace_back(new TestScenario<TestType::Add_SharedWithReduceAddSyncPerWarp, 1024, 512>());

    enumerateDevices();

    std::cout << "GlobalTestSetup::arraySize: " << GlobalTestSetup::arraySize << std::endl;
    std::cout << "GlobalTestSetup::kernelRunCount: " << GlobalTestSetup::kernelRunCount << std::endl;

    cudaCheck(cudaSetDevice(0));

    // Print Header

    auto print_headers = []()
        {
            writeLine("%50s, %12s, %12s, %12s, %12s, %12s, %10s, %13s\n", "Name < ValuesPerThread, BlockSize >", "Grid Size", "Total Warps", "Average", "Min", "Max", "Run Count", "Occupancy");
        };
    print_headers();


    // Run tests
    {
        runCUDATests(testScenarios, 5000);
    }

    std::sort(testScenarios.begin(), testScenarios.end(), [](auto& a, auto& b) -> bool
        {
            return a->timer.average() < b->timer.average();
        });

    writeLine("\nSorted By Average Results: \n");
    print_headers();
    for (size_t i = 0; i < testScenarios.size(); i++)
    {
        testScenarios[i]->print();
    }

    // cudaDeviceReset must be called before exiting in order for profiling and
    // tracing tools such as Nsight and Visual Profiler to show complete traces.
    cudaCheck(cudaDeviceReset());

    if (GlobalTestSetup::outFile)
    {
        fclose(GlobalTestSetup::outFile);
        GlobalTestSetup::outFile = nullptr;
    }

    return 0;
}
