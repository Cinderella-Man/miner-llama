#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/kq-mask.cuh"
#include "ggml-cuda/range-mask.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fork-switches.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvf-pascal.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-pascal.cuh"
#include "ggml-cuda/mmvq-pascal-glu.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/moe-tail.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/gdn-fused.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/hc-fused.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/moe-persistent.cuh"
#include "ggml-cuda/hop-mailbox.cuh"
#include "ggml-cuda/hop-timing.cuh"
#include "ggml-cuda/hop-nccl.cuh"
#include "ggml-cuda/keepalive.cuh"
#include "ggml-cuda/keepalive-trace.h"
#include "ggml-cuda/graph-force.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <deque>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}




static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    ggml_cuda_keepalive_quiesce();
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}






// GGML_CUDA_CPY_HOP_TYPES=0: CPY IQ4_NL -> F32, F32 -> Q6_K and Q6_K -> F32 (the card hops' casts) are not claimed, so the
// scheduler runs them on the CPU, as upstream
static bool ggml_cuda_cpy_hop_types_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_CPY_HOP_TYPES", 1) != 0;
    return enabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Miner Llama (C1025): the NVML probe's log line. A monotonic clock in microseconds (ggml_time_us needs ggml_time_init
// on Windows, which may not have run yet) and the process's resident memory in KiB (-1 without /proc/self/statm).
static int64_t ggml_cuda_nvml_clock_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long ggml_cuda_rss_kib() {
#if defined(__linux__)
    FILE * f = fopen("/proc/self/statm", "r");
    if (f == nullptr) {
        return -1;
    }
    long size = 0;
    long resident = -1;
    if (fscanf(f, "%ld %ld", &size, &resident) != 2) {
        resident = -1;
    }
    fclose(f);
    return resident < 0 ? -1 : resident * (sysconf(_SC_PAGESIZE) / 1024);
#else
    return -1;
#endif // defined(__linux__)
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Miner Llama (C1025): whether a card reads NVML's answer below (should_use_fp32_acc: a card with fast BF16 other
    // than GB10). If none does, GGML_CUDA_NVML_PROBE unset skips the probe.
    bool nvml_answer_read = false;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int cc = 100*prop.major + 10*prop.minor;
        nvml_answer_read = nvml_answer_read || (cc != GGML_CUDA_CC_GB10 && fast_bf16_hardware_available(cc));
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Miner Llama (C1025): NVML (the driver's management library) is opened and initialised only to pick the cuBLAS
    // accumulation of quantized products on cards with fast BF16 (Quadro and RTX brands), so the probe is skipped when
    // no card would read its answer: then every device's choice is the same without it. GGML_CUDA_NVML_PROBE=1 probes
    // always (upstream), =0 never (cards with fast BF16 then choose as when NVML is missing). One INFO line either way.
    const char * nvml_probe_env = getenv("GGML_CUDA_NVML_PROBE");
    int nvml_probe_mode = -1; // -1: the rule above, 0: never, 1: always
    if (nvml_probe_env != nullptr && nvml_probe_env[0] != '\0') {
        if (strcmp(nvml_probe_env, "0") == 0 || strcmp(nvml_probe_env, "1") == 0) {
            nvml_probe_mode = nvml_probe_env[0] - '0';
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_NVML_PROBE=\"%s\" (0 or 1)\n", __func__, nvml_probe_env);
        }
    }
    const bool nvml_probe = nvml_probe_mode == -1 ? nvml_answer_read : nvml_probe_mode == 1;
    const int64_t nvml_t0   = ggml_cuda_nvml_clock_us();
    const long    nvml_rss0 = ggml_cuda_rss_kib();
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(nvml_probe ? LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32) : nullptr);
    if (nvml_probe && !library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(nvml_probe ? dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL) : nullptr);
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;
    const bool    nvml_loaded   = library != nullptr;
    const int64_t nvml_t1       = ggml_cuda_nvml_clock_us();
    const long    nvml_rss1     = ggml_cuda_rss_kib();

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int64_t nvml_t2 = ggml_cuda_nvml_clock_us();
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
    if (nvml_probe) {
        const int64_t nvml_t3   = ggml_cuda_nvml_clock_us();
        const long    nvml_rss3 = ggml_cuda_rss_kib();
        std::string fp32_acc_devices;
        for (int id = 0; id < info.device_count; ++id) {
            if (info.devices[id].prefer_fp32_acc) {
                fp32_acc_devices += (fp32_acc_devices.empty() ? "" : ",") + std::to_string(id);
            }
        }
        const auto rss_mib = [](long kib0, long kib1) { return kib0 < 0 || kib1 < 0 ? 0.0 : (kib1 - kib0) / 1024.0; };
        GGML_LOG_INFO("%s: NVML probe ran (%s): library %s, nvmlInit %s; open and init %.1f ms, shutdown and close %.1f ms;"
                      " host RSS %+.1f MiB after init, %+.1f MiB after close; BF16 accumulation for quantized cuBLAS on devices: %s\n",
                      __func__, nvml_probe_mode == 1 ? "GGML_CUDA_NVML_PROBE=1" : "a device has fast BF16",
                      nvml_loaded ? "loaded" : "not found", nvml_initialized ? "ok" : "failed",
                      (nvml_t1 - nvml_t0) / 1000.0, (nvml_t3 - nvml_t2) / 1000.0,
                      rss_mib(nvml_rss0, nvml_rss1), rss_mib(nvml_rss0, nvml_rss3),
                      fp32_acc_devices.empty() ? "none" : fp32_acc_devices.c_str());
    } else {
        GGML_LOG_INFO("%s: NVML probe skipped (%s)\n", __func__,
                      nvml_probe_mode == 0 ? "GGML_CUDA_NVML_PROBE=0" : "no device has fast BF16; GGML_CUDA_NVML_PROBE=1 runs it");
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_keepalive_quiesce();
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            ggml_cuda_keepalive_quiesce();
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        ggml_cuda_keepalive_quiesce();
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
            ggml_cuda_keepalive_quiesce();
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }

    size_t used() const override {
        return pool_used;
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// ---- card hops: a staged copy between two cards without peer access (GGML_CUDA_HOP_STAGED) -------------------------
//
// Without peer access the driver stages a cudaMemcpyPeerAsync through host memory itself, both legs on the source
// card's stream. GGML_CUDA_HOP_STAGED=1 makes the staging explicit, as upstream's host-staged all-reduce does: per
// boundary (source card -> this card) a ring of pinned host slots; per chunk a D2H on the source card's stream into a
// slot, an event, this card's stream waiting on it, the H2D, and an event that frees the slot. With two chunks the
// second chunk's D2H (on the source card's link) overlaps the first chunk's H2D (on this card's link). Every copy the
// scheduler makes between two CUDA cards takes this path while it is on; the bytes are copied exactly.
//   GGML_CUDA_HOP_STAGED   0 (default): cudaMemcpyPeerAsync, as before; 1: the staged hop between cards without peer
//                          access; 2: also between cards with peer access (for checks on boards that have it)
//   GGML_CUDA_HOP_CHUNKS   chunks per hop, 1..16 (default 2); a hop larger than that many slots takes more chunks
//   GGML_CUDA_HOP_SLOTS    host slots per boundary, 2..64 (default 4)
//   GGML_CUDA_HOP_SLOT_KB  KiB per slot, 4..65536 (default 256): a boundary holds slots x KiB of pinned host memory,
//                          allocated on its first hop (1 MiB by default, 8 MiB for nine cards)
//   GGML_CUDA_HOP_STREAM   where the H2D runs: 0 on this card's compute stream; 1 (default) there for hops that fit
//                          the ring (decode, verify passes) and on a copy stream of this card for larger ones (prompt
//                          micro-batches), so that a slot frees once its H2D is done instead of after this card's
//                          current work, and the source card's stream does not wait for it; 2 the copy stream always.
//                          On the copy stream the H2D first waits on the scheduler's guard for the input copy it
//                          writes (hop_guard), and this card's compute stream waits on the last H2D
// A line per boundary is logged when its ring is made, and its counts when the context is freed.

struct ggml_cuda_hop_ring {
    int    dev_src     = -1; // the backends' (possibly virtual) devices
    int    dev_dst     = -1;
    int    n_chunks    = 2;
    int    n_slots     = 4;
    size_t slot_size   = 0;
    int    stream_mode = 1;
    char * host        = nullptr; // n_slots * slot_size bytes, pinned, portable

    int next = 0; // the slot the next chunk fills

    std::vector<cudaEvent_t> filled;  // on dev_src: the D2H into the slot is done
    std::vector<cudaEvent_t> drained; // on dev_dst: the H2D out of the slot is done

    cudaStream_t copy_stream = nullptr; // on dev_dst, made on first use
    cudaEvent_t  copy_done   = nullptr; // on dev_dst: the copy stream's last H2D of a hop

    int64_t n_hops = 0, n_bytes = 0, n_chunk_copies = 0, n_on_copy_stream = 0, n_guarded = 0;
};

static int ggml_cuda_hop_env(const char * name, int def, int lo, int hi) {
    const char * env = getenv(name);
    if (env == nullptr || *env == '\0') {
        return def;
    }
    return std::min(std::max(atoi(env), lo), hi);
}

// whether a copy between two backends on different physical cards takes the staged hop
static bool ggml_cuda_hop_staged_on(ggml_backend_cuda_context * ctx_dst, int dev_src, int src_physical, int dst_physical) {
    if (ctx_dst->hop_staged < 0) {
        ctx_dst->hop_staged = ggml_cuda_hop_env("GGML_CUDA_HOP_STAGED", 0, 0, 2);
    }
    if (ctx_dst->hop_staged == 0 || dev_src < 0 || dev_src >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    if (ctx_dst->hop_staged >= 2) {
        return true;
    }
    if (ctx_dst->hop_peer[dev_src] == 0) {
        int can = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can, dst_physical, src_physical));
        ctx_dst->hop_peer[dev_src] = can ? 2 : 1;
    }
    return ctx_dst->hop_peer[dev_src] == 1;
}

// whether a copy between two backends on different physical cards takes the mailbox (GGML_CUDA_HOP_MAILBOX,
// hop-mailbox.cuh): 1 between cards without peer access, 2 between any two
static bool ggml_cuda_hop_mailbox_on(ggml_backend_cuda_context * ctx_dst, int dev_src, int src_physical, int dst_physical) {
    if (ctx_dst->hop_mailbox < 0) {
        ctx_dst->hop_mailbox = ggml_cuda_hop_env("GGML_CUDA_HOP_MAILBOX", 0, 0, 2);
    }
    if (ctx_dst->hop_mailbox == 0 || dev_src < 0 || dev_src >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    if (ctx_dst->hop_mailbox >= 2) {
        return true;
    }
    if (ctx_dst->hop_peer[dev_src] == 0) {
        int can = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can, dst_physical, src_physical));
        ctx_dst->hop_peer[dev_src] = can ? 2 : 1;
    }
    return ctx_dst->hop_peer[dev_src] == 1;
}

static ggml_cuda_hop_ring * ggml_cuda_hop_ring_get(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst) {
    ggml_cuda_hop_ring *& r = ctx_dst->hop_rings[ctx_src->device];
    if (r != nullptr) {
        return r;
    }
    r = new ggml_cuda_hop_ring;
    r->dev_src     = ctx_src->device;
    r->dev_dst     = ctx_dst->device;
    r->n_chunks    = ggml_cuda_hop_env("GGML_CUDA_HOP_CHUNKS",  2,   1,    16);
    r->n_slots     = ggml_cuda_hop_env("GGML_CUDA_HOP_SLOTS",   4,   2,    64);
    r->slot_size   = (size_t) ggml_cuda_hop_env("GGML_CUDA_HOP_SLOT_KB", 256, 4, 65536) * 1024;
    r->stream_mode = ggml_cuda_hop_env("GGML_CUDA_HOP_STREAM",  1,   0,     2);

    // GGML_CUDA_HOP_WC (2026-11-28, Q1946): bit 0 allocates the ring's slots write-combined. The host never reads them
    // (both legs are the cards' copies), and write-combined memory is not snooped, which the runtime reference says can
    // speed transfers over PCIe on some systems. Bit 1 does the same for the mailbox's slots and gate buffers
    // (hop-mailbox.cu). Default 0: as before
    const bool wc = (ggml_cuda_hop_env("GGML_CUDA_HOP_WC", 0, 0, 3) & 1) != 0;

    ggml_cuda_set_device(r->dev_dst);
    ggml_cuda_keepalive_quiesce();
    CUDA_CHECK(cudaHostAlloc((void **) &r->host, (size_t) r->n_slots * r->slot_size,
            cudaHostAllocPortable | (wc ? cudaHostAllocWriteCombined : 0)));
    r->drained.resize(r->n_slots);
    for (auto & e : r->drained) {
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&r->copy_done, cudaEventDisableTiming));
    ggml_cuda_set_device(r->dev_src);
    r->filled.resize(r->n_slots);
    for (auto & e : r->filled) {
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }

    GGML_LOG_INFO("%s: card hop %s -> %s staged through %d pinned%s slots of %zu KiB, %d chunks, copy stream mode %d\n",
            __func__, ctx_src->name.c_str(), ctx_dst->name.c_str(), r->n_slots, wc ? " write-combined" : "",
            r->slot_size / 1024, r->n_chunks, r->stream_mode);
    return r;
}

// copies nbytes from src (on ctx_src's card) to dst (on ctx_dst's card) through the ring; afterwards ctx_dst's stream
// is ordered after the copy, as the scheduler expects of cpy_tensor_async
static void ggml_cuda_hop_copy(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst,
        ggml_cuda_hop_ring & r, char * dst, const char * src, const size_t nbytes) {
    if (nbytes == 0) {
        return;
    }
    size_t chunk = (nbytes + r.n_chunks - 1) / r.n_chunks;
    chunk = std::min(GGML_PAD(chunk, 256), r.slot_size);
    const size_t n = (nbytes + chunk - 1) / chunk;

    const bool on_copy_stream = r.stream_mode == 2 || (r.stream_mode == 1 && n > (size_t) r.n_slots);

    cudaStream_t s_src = ctx_src->stream();
    cudaStream_t s_dst = ctx_dst->stream();
    if (on_copy_stream) {
        ggml_cuda_set_device(r.dev_dst);
        if (r.copy_stream == nullptr) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&r.copy_stream, cudaStreamNonBlocking));
        }
        s_dst = r.copy_stream;
        // the copy stream must not write the input copy while an earlier evaluation on this card still reads it: the
        // scheduler made the compute stream wait on that guard just before this copy
        if (ctx_dst->hop_guard != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(s_dst, ctx_dst->hop_guard, 0));
            r.n_guarded++;
        }
        r.n_on_copy_stream++;
    }
    ctx_dst->hop_guard = nullptr;

    for (size_t i = 0; i < n; ++i) {
        const size_t off = i*chunk;
        const size_t len = std::min(chunk, nbytes - off);
        const int    s   = r.next;
        r.next = (r.next + 1) % r.n_slots;
        char * slot = r.host + (size_t) s*r.slot_size;

        ggml_cuda_set_device(r.dev_src);
        CUDA_CHECK(cudaStreamWaitEvent(s_src, r.drained[s], 0)); // the slot's previous H2D is done
        CUDA_CHECK(cudaMemcpyAsync(slot, src + off, len, cudaMemcpyDeviceToHost, s_src));
        CUDA_CHECK(cudaEventRecord(r.filled[s], s_src));

        ggml_cuda_set_device(r.dev_dst);
        CUDA_CHECK(cudaStreamWaitEvent(s_dst, r.filled[s], 0));
        CUDA_CHECK(cudaMemcpyAsync(dst + off, slot, len, cudaMemcpyHostToDevice, s_dst));
        CUDA_CHECK(cudaEventRecord(r.drained[s], s_dst));
    }
    if (on_copy_stream) {
        CUDA_CHECK(cudaEventRecord(r.copy_done, s_dst));
        CUDA_CHECK(cudaStreamWaitEvent(ctx_dst->stream(), r.copy_done, 0));
    }

    r.n_hops++;
    r.n_bytes += nbytes;
    r.n_chunk_copies += n;
}

static void ggml_cuda_hop_ring_free(ggml_cuda_hop_ring * r, const std::string & name_dst) {
    GGML_LOG_INFO("%s: card hop CUDA%d -> %s: %" PRId64 " staged hops, %.2f MiB, %" PRId64 " chunks, %" PRId64
            " on the copy stream (%" PRId64 " behind the scheduler's guard)\n", __func__, r->dev_src, name_dst.c_str(),
            r->n_hops, r->n_bytes / 1048576.0, r->n_chunk_copies, r->n_on_copy_stream, r->n_guarded);
    // every chunk's H2D waited on its D2H, so the slots' last H2Ds end the ring's work
    ggml_cuda_set_device(r->dev_dst);
    for (cudaEvent_t e : r->drained) {
        CUDA_CHECK(cudaEventSynchronize(e));
        CUDA_CHECK(cudaEventDestroy(e));
    }
    if (r->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(r->copy_stream));
        CUDA_CHECK(cudaStreamDestroy(r->copy_stream));
    }
    CUDA_CHECK(cudaEventDestroy(r->copy_done));
    ggml_cuda_set_device(r->dev_src);
    for (cudaEvent_t e : r->filled) {
        CUDA_CHECK(cudaEventSynchronize(e));
        CUDA_CHECK(cudaEventDestroy(e));
    }
    ggml_cuda_keepalive_quiesce();
    CUDA_CHECK(cudaFreeHost(r->host));
    delete r;
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });
    ggml_cuda_keepalive_quiesce();
    ggml_cuda_hop_timing_report(); // GGML_CUDA_HOP_TIMING: everything so far at every context freed; nothing when off
    ggml_cuda_hop_nccl_report();   // GGML_CUDA_HOP_NCCL: the hops so far, communicators kept; nothing when off

    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        if (hop_mailboxes[i] != nullptr) {
            ggml_cuda_hop_mailbox_free(hop_mailboxes[i], this);
            hop_mailboxes[i] = nullptr;
        }
        if (hop_rings[i] != nullptr) {
            ggml_cuda_hop_ring_free(hop_rings[i], name);
            hop_rings[i] = nullptr;
        }
    }
    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (q8_1_row.buf != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(q8_1_row.buf));
    }
    ggml_cuda_moe_persistent_free(*this);
    if (fattn_pascal.counters != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(fattn_pascal.counters));
    }
    if (fattn_sparse_pascal.counters != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(fattn_sparse_pascal.counters));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        void       * dst;
        const void * src;
        size_t       n;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        memcpy(c->dst, c->src, c->n);
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
        const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
        std::vector<upload_chunk> chunks;
        chunks.reserve(n_rows * chunks_per_row);

        cudaStream_t strm[2] = { stream, staged_stream };

        for (size_t r = 0; r < n_rows; r++) {
            for (size_t c = 0; c < chunks_per_row; c++) {
                const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                const int s = (r*chunks_per_row + c) % 2;
                char *    h = staged_host_buf + s*chunk_size;

                chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        ggml_cuda_keepalive_quiesce();
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

// GGML_CUDA_KEEPALIVE_EAGER (C811): before work the backend runs on a card outside a graph (a set, get, memset or copy:
// the driver's own copy and memset kernels, or this backend's, may launch for the first time there); device: the
// backend's device, kind: ggml_cuda_keepalive_outside_kind
static void ggml_cuda_keepalive_outside_dev(int device, int kind, size_t size) {
    if (ggml_cuda_keepalive_eager_level() >= 1) {
        ggml_cuda_keepalive_outside(ggml_cuda_get_physical_device(device), kind, size);
    }
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_MEMSET, size);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_SET, size);
#ifdef GGML_USE_HIP
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_GET, size);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_SET, size * n_copies);
#ifdef GGML_USE_HIP
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_GET, size * n_copies);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_keepalive_eager_level() >= 1) {
        size_t total = 0;
        for (size_t i = 0; i < n_tensors; i++) {
            total += sizes[i];
        }
        ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_SET, total);
    }

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_keepalive_eager_level() >= 1) {
        size_t total = 0;
        for (size_t i = 0; i < n_tensors; i++) {
            total += sizes[i];
        }
        ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_GET, total);
    }

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            ggml_cuda_keepalive_outside_dev(dst_ctx->device, GGML_CUDA_KEEPALIVE_OUT_COPY, ggml_nbytes(src));
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            ggml_cuda_keepalive_outside_dev(src_ctx->device, GGML_CUDA_KEEPALIVE_OUT_SEND, ggml_nbytes(src));
            ggml_cuda_keepalive_outside_dev(dst_ctx->device, GGML_CUDA_KEEPALIVE_OUT_RECV, ggml_nbytes(src));
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            ggml_cuda_keepalive_outside_dev(dst_ctx_i->device, GGML_CUDA_KEEPALIVE_OUT_COPY, ggml_nbytes(srcs[i]));
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            ggml_cuda_keepalive_outside_dev(src_ctx->device, GGML_CUDA_KEEPALIVE_OUT_SEND, ggml_nbytes(srcs[i]));
            ggml_cuda_keepalive_outside_dev(dst_ctx_i->device, GGML_CUDA_KEEPALIVE_OUT_RECV, ggml_nbytes(srcs[i]));
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_outside_dev(ctx->device, GGML_CUDA_KEEPALIVE_OUT_MEMSET, buffer->size);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, split, none}) to one of
    // try_allreduce_{nccl, internal, split, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, split needs both, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // GGML_CUDA_ALLREDUCE=split: tensors below this size go through ar_pipeline, the rest through NCCL.
    size_t                      split_bytes = 0;

    // Asynchronous all-reduce (used by the meta backend with GGML_META_ASYNC_AR=1): allreduce_tensor_async() runs a
    // tensor of the NCCL lane on a per-device communication stream, after the work enqueued so far on the compute
    // stream, and records event `slot`; wait(slot) makes the compute streams wait for it.
    static constexpr int        ASYNC_SLOTS = 64;
    bool                        async_ready = false;
    cudaStream_t                async_stream[GGML_CUDA_MAX_DEVICES] = {};
    cudaEvent_t                 async_ev_compute[GGML_CUDA_MAX_DEVICES] = {};
    cudaEvent_t                 async_ev[GGML_CUDA_MAX_DEVICES][ASYNC_SLOTS] = {};
    void *                      async_buf[GGML_CUDA_MAX_DEVICES] = {};  // BF16 staging; one per device, the stream is in order
    size_t                      async_buf_size[GGML_CUDA_MAX_DEVICES] = {};

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
        for (size_t i = 0; async_ready && i < dev_ids.size(); ++i) {
            ggml_cuda_set_device(dev_ids[i]);
            CUDA_CHECK(cudaStreamSynchronize(async_stream[i]));
            if (async_buf[i]) {
                CUDA_CHECK(cudaFree(async_buf[i]));
            }
            for (int k = 0; k < ASYNC_SLOTS; ++k) {
                CUDA_CHECK(cudaEventDestroy(async_ev[i][k]));
            }
            CUDA_CHECK(cudaEventDestroy(async_ev_compute[i]));
            CUDA_CHECK(cudaStreamDestroy(async_stream[i]));
        }
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// Tensors with at least this many elements are reduced by NCCL in BF16, smaller ones in FP32.  The default is a
// heuristic for RTX 4090s connected via 16x PCIe 4.0; GGML_CUDA_NCCL_BF16_MIN_NE=<elements> overrides it (0: always
// BF16, e.g. for links through host memory, where the bytes cost more than the conversion at every size).
static int64_t ggml_backend_cuda_nccl_bf16_min_ne(size_t n_ranks) {
    static const char * env = getenv("GGML_CUDA_NCCL_BF16_MIN_NE");
    if (env != nullptr) {
        return (int64_t) strtoll(env, nullptr, 0);
    }
    return n_ranks <= 2 ? 32768 : n_ranks == 3 ? 131072 : 262144;
}

// AllReduce via NCCL. F32 tensors are reduced as FP32 if they are small and as BF16 if they are large
// (bandwidth-bound), then converted back to FP32. F16 and BF16 tensors are reduced in their own type.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    // the reductions below read and write F32, other types take the generic implementation of the meta backend
    if (tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For F16/BF16 tensors and for small F32 tensors, simply reduce them in their own type (the size: see
    // ggml_backend_cuda_nccl_bf16_min_ne).
    const bool small = ne < ggml_backend_cuda_nccl_bf16_min_ne(n_ranks);
    if (type != GGML_TYPE_F32 || small) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large F32 tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- one variant per backend (split: two).  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

#ifdef GGML_USE_NCCL
// Two lanes: small tensors through the internal all-reduce (latency), large ones through NCCL (bandwidth).
static bool ggml_backend_cuda_comm_try_allreduce_split(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    if (ggml_nbytes(tensors[0]) < comm_ctx->split_bytes && ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors)) {
        return true;
    }
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_async_init(ggml_backend_cuda_comm_context * c) {
    if (c->async_ready) {
        return;
    }
    int prio_lo = 0;
    int prio_hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    for (size_t i = 0; i < c->dev_ids.size(); ++i) {
        ggml_cuda_set_device(c->dev_ids[i]);
        CUDA_CHECK(cudaStreamCreateWithPriority(&c->async_stream[i], cudaStreamNonBlocking, prio_hi));
        CUDA_CHECK(cudaEventCreateWithFlags(&c->async_ev_compute[i], cudaEventDisableTiming));
        for (int k = 0; k < c->ASYNC_SLOTS; ++k) {
            CUDA_CHECK(cudaEventCreateWithFlags(&c->async_ev[i][k], cudaEventDisableTiming));
        }
    }
    c->async_ready = true;
}

// Enqueues the all-reduce of `tensors` and records event `slot` after it.  A tensor on the NCCL lane (nccl, or
// split above its cut) is reduced on the communication streams, after the work enqueued so far on the compute
// streams, so the compute streams can go on with independent work; anything else runs on the compute streams as
// usual.  Returns false when the caller has to run its own fallback (as try_allreduce does).
static bool ggml_backend_cuda_comm_allreduce_tensor_async(void * comm_ctx_v, struct ggml_tensor ** tensors, int slot) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * c = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(slot >= 0 && slot < c->ASYNC_SLOTS);
    ggml_backend_cuda_comm_async_init(c);
    const size_t n_backends = c->backends.size();
    const int64_t ne = ggml_nelements(tensors[0]);
#ifdef GGML_USE_NCCL
    const bool nccl_lane = !c->comms.empty() && c->world_size == 0 && tensors[0]->type == GGML_TYPE_F32 &&
        (c->try_allreduce == ggml_backend_cuda_comm_try_allreduce_nccl ||
         (c->try_allreduce == ggml_backend_cuda_comm_try_allreduce_split && ggml_nbytes(tensors[0]) >= c->split_bytes));
    if (nccl_lane && ne > 0) {
        const bool   use_bf16 = ne >= ggml_backend_cuda_nccl_bf16_min_ne(c->n_ranks());
        const size_t nbytes   = (size_t) ne * (use_bf16 ? sizeof(nv_bfloat16) : sizeof(float));
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
        void * buf[GGML_CUDA_MAX_DEVICES] = {};
        for (size_t i = 0; i < n_backends; ++i) {
            GGML_ASSERT(ggml_nelements(tensors[i]) == ne && ggml_is_contiguously_allocated(tensors[i]));
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[i]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            cudaStream_t s = c->async_stream[i];
            if (use_bf16 && c->async_buf_size[i] < nbytes) {
                CUDA_CHECK(cudaStreamSynchronize(s));
                if (c->async_buf[i]) {
                    CUDA_CHECK(cudaFree(c->async_buf[i]));
                }
                CUDA_CHECK(cudaMalloc(&c->async_buf[i], nbytes));
                c->async_buf_size[i] = nbytes;
            }
            buf[i] = use_bf16 ? c->async_buf[i] : tensors[i]->data;
            CUDA_CHECK(cudaEventRecord(c->async_ev_compute[i], cuda_ctx->stream()));
            CUDA_CHECK(cudaStreamWaitEvent(s, c->async_ev_compute[i]));
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                CUDA_CHECK(cudaMemsetAsync(buf[i], 0, nbytes, s));
            } else if (use_bf16) {
                to_bf16(tensors[i]->data, (nv_bfloat16 *) buf[i], ne, s);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            NCCL_CHECK(ncclAllReduce(buf[i], buf[i], ne, use_bf16 ? ncclBfloat16 : ncclFloat, ncclSum, c->comms[i],
                                     c->async_stream[i]));
        }
        NCCL_CHECK(ncclGroupEnd());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[i]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            cudaStream_t s = c->async_stream[i];
            if (use_bf16) {
                to_fp32(buf[i], (float *) tensors[i]->data, ne, s);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaEventRecord(c->async_ev[i][slot], s));
        }
        return true;
    }
#endif // GGML_USE_NCCL
    const bool ok = c->try_allreduce(c, tensors);
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaEventRecord(c->async_ev[i][slot], cuda_ctx->stream()));
    }
    return ok;
}

// The compute streams wait for the all-reduce recorded as `slot`.
static void ggml_backend_cuda_comm_wait(void * comm_ctx_v, int slot) {
    auto * c = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (c == nullptr || !c->async_ready) {
        return;
    }
    for (size_t i = 0; i < c->backends.size(); ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), c->async_ev[i][slot]));
    }
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// GGML_CUDA_ALLREDUCE=split: NCCL and the internal pipeline both, chosen per tensor by size.
static void ggml_backend_cuda_comm_init_split(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    ggml_backend_cuda_comm_init_nccl(ret);
    if (ret->try_allreduce != ggml_backend_cuda_comm_try_allreduce_nccl) {
        return;  // NCCL did not start: the chain already fell back
    }
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (!ret->ar_pipeline) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("split AllReduce: internal pipeline init failed (n_devices != 2?); NCCL only\n");
        return;
    }
    const char * s = getenv("GGML_CUDA_ALLREDUCE_SPLIT");
    // Default 256 KiB: on a Tesla V100 (PCIe 3.0 x4) + RTX 3090 through host memory the lanes cross at about 16
    // tokens of a 5120-wide model (320 KiB); with 1 MiB, batches of 24-48 tokens stayed on the slower lane.
    ret->split_bytes = s ? (size_t) strtoull(s, nullptr, 0) : ((size_t) 256 << 10);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_split;
    GGML_LOG_INFO("split AllReduce: tensors below %zu bytes internal, from there NCCL\n", ret->split_bytes);
#else
    GGML_LOG_WARN("split AllReduce needs NCCL; internal only\n");
    ggml_backend_cuda_comm_init_internal(ret);
#endif // GGML_USE_NCCL
}

// Top-level init.  Picks one of the init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "split") {
            ggml_backend_cuda_comm_init_split(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cuda_keepalive_quiesce();
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_KQ_MASK:
            ggml_cuda_op_kq_mask(ctx, dst);
            break;
        case GGML_OP_RANGE_MASK:
            ggml_cuda_op_range_mask(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_op_mul_mat(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_GDN_CONV:
            ggml_cuda_op_gdn_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_MOE_TAIL:
            ggml_cuda_op_moe_tail(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_cuda_profile_host_flush(int device); // GGML_CUDA_PROFILE_HOST (C877)

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_keepalive_log(ggml_cuda_get_physical_device(cuda_ctx->device));
    ggml_cuda_profile_host_flush(cuda_ctx->device);

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_keepalive_outside_dev(cuda_ctx->device, GGML_CUDA_KEEPALIVE_OUT_SET, size);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_keepalive_outside_dev(cuda_ctx->device, GGML_CUDA_KEEPALIVE_OUT_GET, size);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_keepalive_outside_dev(cuda_ctx->device, GGML_CUDA_KEEPALIVE_OUT_SET, size * n_copies);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_keepalive_outside_dev(cuda_ctx->device, GGML_CUDA_KEEPALIVE_OUT_GET, size * n_copies);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            ggml_cuda_keepalive_outside_dev(cuda_ctx_dst->device, GGML_CUDA_KEEPALIVE_OUT_COPY, ggml_nbytes(dst));
        } else {
            // GGML_CUDA_KEEPALIVE_EAGER: both cards (the mailbox launches a kernel on each)
            ggml_cuda_keepalive_outside_dev(cuda_ctx_src->device, GGML_CUDA_KEEPALIVE_OUT_SEND, ggml_nbytes(dst));
            ggml_cuda_keepalive_outside_dev(cuda_ctx_dst->device, GGML_CUDA_KEEPALIVE_OUT_RECV, ggml_nbytes(dst));
        }
        // GGML_CUDA_HOP_TIMING (hop-timing.cuh): a stamp on each side of a hop between two cards; -1 and nothing
        // enqueued when off
        const int hop_t = src_physical == dst_physical ? -1 :
            ggml_cuda_hop_timing_begin(cuda_ctx_src->device, cuda_ctx_src->stream(), cuda_ctx_dst->device, ggml_nbytes(dst));
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else if (ggml_cuda_hop_nccl_takes(src_physical, dst_physical, ggml_nbytes(dst)) &&
                   ggml_cuda_hop_nccl_copy(src_physical, cuda_ctx_src->stream(), dst_physical, cuda_ctx_dst->stream(),
                           dst->data, src->data, ggml_nbytes(dst))) {
            // GGML_CUDA_HOP_NCCL (hop-nccl.cuh): NCCL's send and receive; the receive runs on the destination's stream.
            // Copies it does not take fall through to the mailbox, the staged hop or the peer copy
            ggml_cuda_hop_timing_end(hop_t, cuda_ctx_dst->device, cuda_ctx_dst->stream(), 3);
            return true;
        } else if (ggml_cuda_hop_mailbox_on(cuda_ctx_dst, cuda_ctx_src->device, src_physical, dst_physical) &&
                   ggml_cuda_hop_mailbox_copy(cuda_ctx_src, cuda_ctx_dst, (char *) dst->data, (const char *) src->data, ggml_nbytes(dst))) {
            // GGML_CUDA_HOP_MAILBOX: a kernel on each card through this boundary's mailbox; the destination's stream is
            // ordered after it. Copies it does not take fall through to the staged hop or the peer copy
            ggml_cuda_hop_timing_end(hop_t, cuda_ctx_dst->device, cuda_ctx_dst->stream(), 2);
            return true;
        } else if (ggml_cuda_hop_staged_on(cuda_ctx_dst, cuda_ctx_src->device, src_physical, dst_physical)) {
            // GGML_CUDA_HOP_STAGED: through this boundary's pinned ring; the destination's stream is ordered after it
            ggml_cuda_hop_ring * ring = ggml_cuda_hop_ring_get(cuda_ctx_src, cuda_ctx_dst);
            ggml_cuda_hop_copy(cuda_ctx_src, cuda_ctx_dst, *ring, (char *) dst->data, (const char *) src->data, ggml_nbytes(dst));
            ggml_cuda_hop_timing_end(hop_t, cuda_ctx_dst->device, cuda_ctx_dst->stream(), 1);
            return true;
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
        ggml_cuda_hop_timing_end(hop_t, cuda_ctx_dst->device, cuda_ctx_dst->stream(), 0);
    } else {
        // src and dst are on the same backend
        ggml_cuda_keepalive_outside_dev(cuda_ctx_src->device, GGML_CUDA_KEEPALIVE_OUT_COPY, ggml_nbytes(dst));
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    // the stream is idle: an earlier guard is no longer needed (a staged hop's copy stream is behind it already)
    cuda_ctx->hop_guard = nullptr;

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

// GGML_CUDA_GRAPHS_FORCE=1 (C702, graph-force.h): a batched graph is captured whenever its properties change, without
// the warm-up of two unchanged calls. Off by default
static bool ggml_cuda_graphs_force() {
    static const bool enabled = [] {
        const bool on = ggml_cuda_env_flag("GGML_CUDA_GRAPHS_FORCE");
        if (on) {
            GGML_LOG_INFO("%s: GGML_CUDA_GRAPHS_FORCE: batched graphs are captured at every change (devices with VMM)\n", __func__);
        }
        return on;
    }();
    return enabled;
}

// GGML_CUDA_GRAPHS_FORCE: whether this graph is captured at every change instead of after the warm-up (graph-force.h).
// Not on a device without VMM, whose legacy pool on a failed allocation synchronizes the device and drops every
// captured graph, which no capture survives; not with concurrent streams (GGML_CUDA_GRAPH_OPT), whose pools and cuBLAS
// handles are made per stream
static bool ggml_cuda_graph_force_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    return ggml_cuda_info().devices[cuda_ctx->device].vmm && cuda_ctx->stream_context().concurrent_events.empty() &&
           ggml_cuda_graph_force_eligible(cgraph->nodes, cgraph->n_nodes, MMVQ_MAX_BATCH_SIZE);
}

// GGML_CUDA_GRAPHS_PATCH reads capture chains with the CUDA 12 graph API and sets kernel nodes through the driver API
// (linked with VMM; not mapped for HIP or MUSA)
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12000 && CUDART_VERSION < 13000
#define GGML_CUDA_GRAPHS_PATCH_API
#endif

// GGML_CUDA_GRAPHS_PATCH=1 (C779, graph-patch.h; with GGML_CUDA_GRAPHS_FORCE=1): a graph the force switch would capture
// again, whose properties changed in a few nodes, has those nodes' groups re-dispatched into a scratch capture and their
// CUDA nodes' parameters set in the executables, which then replay. GGML_CUDA_GRAPHS_PATCH_WINDOW (32): a group is
// re-dispatched when a changed node lies within this many nodes after its first one (a fusion decision reads ahead);
// GGML_CUDA_GRAPHS_PATCH_MAX (100): the most nodes, in percent of the graph's, re-dispatched instead of a full capture
// (which in patch mode instantiates its executables anew, so a lower limit can cost more than it saves).
// C826: a node's structure is its kind and its sources' kinds, so a rotated input copy changes parameters only; a
// memset or memcpy whose executable holds its new parameters is not set; a refused update is logged by call and node.
// Off by default; without the force switch it does nothing
static bool ggml_cuda_graphs_patch() {
    static const bool enabled = [] {
#ifdef GGML_CUDA_GRAPHS_PATCH_API
        const bool on = ggml_cuda_env_flag("GGML_CUDA_GRAPHS_PATCH") && ggml_cuda_graphs_force();
#else
        const bool on = false;
#endif // GGML_CUDA_GRAPHS_PATCH_API
        if (on) {
            GGML_LOG_INFO("%s: GGML_CUDA_GRAPHS_PATCH: a forced graph whose properties changed in a few nodes is patched "
                          "and replayed (window %d nodes, at most %d%% of the nodes re-dispatched)\n", __func__,
                          ggml_cuda_env_int("GGML_CUDA_GRAPHS_PATCH_WINDOW", 32), ggml_cuda_env_int("GGML_CUDA_GRAPHS_PATCH_MAX", 100));
        } else if (ggml_cuda_env_flag("GGML_CUDA_GRAPHS_PATCH")) {
            GGML_LOG_WARN("%s: GGML_CUDA_GRAPHS_PATCH needs GGML_CUDA_GRAPHS_FORCE=1 and a CUDA 12 build: ignored\n", __func__);
        }
        return on;
    }();
    return enabled;
}

static int ggml_cuda_graphs_patch_window() {
    static const int w = std::max(0, ggml_cuda_env_int("GGML_CUDA_GRAPHS_PATCH_WINDOW", 32));
    return w;
}

static int ggml_cuda_graphs_patch_max() {
    static const int m = std::min(100, std::max(0, ggml_cuda_env_int("GGML_CUDA_GRAPHS_PATCH_MAX", 100)));
    return m;
}

// GGML_CUDA_GRAPHS_PATCH: the process's counts, logged every 64 decisions as a warning (llama-server prints it at its
// default verbosity): evaluations patched (and the groups, ggml nodes and CUDA nodes they re-dispatched) and full
// captures by reason (a graph's first is "not_ready"). The graph profile labels a patched evaluation "patch"
// (C826: after the reasons, the memset and memcpy nodes left as they were because the executable held their new
// parameters; and a second line naming every refused update so far by call, node type, ggml op and CUDA error, each
// also logged in full, with the node and its parameters, the first time it occurs)
struct ggml_cuda_graphs_patch_stats {
    std::mutex mutex;
    uint64_t   by_reason[GGML_CUDA_GRAPH_PATCH_REASON_COUNT] = {};
    uint64_t   n_groups = 0, n_nodes = 0, n_cuda_nodes = 0, n_kept = 0, n_decisions = 0;
    std::map<std::string, uint64_t> refused; // "<call> <node type> <ggml op> <CUDA error name>": how many times
};

static ggml_cuda_graphs_patch_stats & ggml_cuda_graphs_patch_stats_get() {
    static ggml_cuda_graphs_patch_stats s;
    return s;
}

static void ggml_cuda_graphs_patch_count(const int reason, const uint64_t groups, const uint64_t nodes, const uint64_t cuda_nodes,
        const uint64_t kept) {
    ggml_cuda_graphs_patch_stats & s = ggml_cuda_graphs_patch_stats_get();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.by_reason[reason]++;
    s.n_groups     += groups;
    s.n_nodes      += nodes;
    s.n_cuda_nodes += cuda_nodes;
    s.n_kept       += kept;
    if (++s.n_decisions % 64 == 0) {
        std::string why;
        for (int r = GGML_CUDA_GRAPH_PATCH_NOT_READY; r < GGML_CUDA_GRAPH_PATCH_REASON_COUNT; r++) {
            why += " " + std::string(ggml_cuda_graph_patch_reason_name(r)) + " " + std::to_string(s.by_reason[r]);
        }
        GGML_LOG_WARN("GGML_CUDA_GRAPHS_PATCH: %" PRIu64 " of %" PRIu64 " captures patched (%" PRIu64 " groups, %" PRIu64
                      " ggml nodes, %" PRIu64 " CUDA nodes set); captured in full:%s; memset and memcpy nodes kept %" PRIu64 "\n",
                      s.by_reason[GGML_CUDA_GRAPH_PATCH_NONE], s.n_decisions, s.n_groups, s.n_nodes, s.n_cuda_nodes, why.c_str(),
                      s.n_kept);
        if (!s.refused.empty()) {
            std::string list;
            for (const auto & kv : s.refused) {
                list += (list.empty() ? " " : "; ") + kv.first + " " + std::to_string(kv.second);
            }
            GGML_LOG_WARN("GGML_CUDA_GRAPHS_PATCH: refused updates:%s\n", list.c_str());
        }
    }
}

#ifdef GGML_CUDA_GRAPHS_PATCH_API
// C826: a parameter update CUDA refused (the patch then falls back to a full capture, reason "api"). key: the call, the
// node's type, the group's ggml op and the CUDA error's name; the first of each key is logged with the rest
static void ggml_cuda_graphs_patch_refused(const std::string & key, const std::string & rest) {
    ggml_cuda_graphs_patch_stats & s = ggml_cuda_graphs_patch_stats_get();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.refused[key]++ == 0) {
        GGML_LOG_WARN("GGML_CUDA_GRAPHS_PATCH: CUDA refused %s: %s\n", key.c_str(), rest.c_str());
    }
}
#endif // GGML_CUDA_GRAPHS_PATCH_API

// C826: a structure change other than the node count, the first 16 of the process: the node and the field that changed
static void ggml_cuda_graphs_patch_note_structure(const ggml_cgraph * cgraph, const int i, const ggml_cuda_graph_patch_kind_diff & d) {
    static std::atomic<int> n_noted{0};
    if (n_noted.fetch_add(1, std::memory_order_relaxed) >= 16) {
        return;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    const std::string where = d.src < 0 ? std::string("the node") :
        d.src == GGML_CUDA_GRAPH_PATCH_N_SRC - 1 ? std::string("its view source") : "its source " + std::to_string(d.src);
    GGML_LOG_WARN("GGML_CUDA_GRAPHS_PATCH: structure changed at node %d of %d (%s, %s): %s of %s\n", i, cgraph->n_nodes,
                  node->name, ggml_op_desc(node), ggml_cuda_graph_patch_field_name(d.field), where.c_str());
}

// C826: a node's kind and its sources' kinds (graph-patch.h), for GGML_CUDA_GRAPHS_PATCH's structure check
static_assert(GGML_CUDA_GRAPH_PATCH_N_SRC == GGML_MAX_SRC + 1, "graph-patch.h: the sources and the view source");
static void ggml_cuda_graph_patch_kind_of(const ggml_tensor * node, ggml_cuda_graph_patch_node_kind & k) {
    k = ggml_cuda_graph_patch_node_kind();
    k.op    = node->op;
    k.type  = node->type;
    k.flags = node->flags;
    for (int j = 0; j < GGML_CUDA_GRAPH_PATCH_N_SRC; j++) {
        const ggml_tensor * s = j < GGML_MAX_SRC ? node->src[j] : node->view_src;
        if (s != nullptr) {
            k.src[j].type   = s->type;
            k.src[j].op     = s->op;
            k.src[j].flags  = s->flags;
            k.src[j].buffer = s->buffer;
            k.src[j].extra  = s->extra;
        }
    }
}

#ifdef GGML_CUDA_GRAPHS_PATCH_API
// GGML_CUDA_GRAPHS_PATCH: the chain's last node now, while the stream captures (null before its first node); false
// when the capture is not a chain (more than one node to depend on)
static bool ggml_cuda_graph_capture_tail(cudaStream_t stream, cudaGraphNode_t & tail) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t * deps = nullptr;
    size_t n_deps = 0;
    if (cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &n_deps) != cudaSuccess ||
            status != cudaStreamCaptureStatusActive || n_deps > 1) {
        (void) cudaGetLastError();
        return false;
    }
    tail = n_deps == 1 ? deps[0] : nullptr;
    return true;
}

// GGML_CUDA_GRAPHS_PATCH: a captured graph's nodes in launch order; false unless they form one chain (a single root,
// each node with at most one dependent), as a single stream's capture does
static bool ggml_cuda_graph_chain(cudaGraph_t g, std::vector<cudaGraphNode_t> & chain) {
    chain.clear();
    size_t n = 0;
    if (cudaGraphGetNodes(g, nullptr, &n) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (n == 0) {
        return true;
    }
    size_t n_roots = 0;
    if (cudaGraphGetRootNodes(g, nullptr, &n_roots) != cudaSuccess || n_roots != 1) {
        (void) cudaGetLastError();
        return false;
    }
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphGetRootNodes(g, &node, &n_roots));
    chain.reserve(n);
    while (node != nullptr && chain.size() < n) {
        chain.push_back(node);
        size_t n_dep = 0;
        if (cudaGraphNodeGetDependentNodes(node, nullptr, &n_dep) != cudaSuccess || n_dep > 1) {
            (void) cudaGetLastError();
            return false;
        }
        cudaGraphNode_t next = nullptr;
        if (n_dep == 1) {
            CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, &next, &n_dep));
        }
        node = next;
    }
    return node == nullptr && chain.size() == n;
}
#else
static bool ggml_cuda_graph_capture_tail(cudaStream_t, cudaGraphNode_t &) {
    return false;
}
static bool ggml_cuda_graph_chain(cudaGraph_t, std::vector<cudaGraphNode_t> &) {
    return false;
}
#endif // GGML_CUDA_GRAPHS_PATCH_API

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // GGML_CUDA_GRAPHS_PATCH (C779): which nodes changed, and whether only their parameters did (graph-patch.h)
    const bool track = ggml_cuda_graphs_patch();
    if (track) {
        graph->node_changed.assign(cgraph->n_nodes, 0);
        graph->node_structure_changed = false;
    }

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
        graph->node_structure_changed = track;
    }
    if (track && graph->node_kinds.size() != (size_t) cgraph->n_nodes) {
        res = true;
        graph->node_kinds.resize(cgraph->n_nodes);
        graph->node_structure_changed = true;
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(cgraph->nodes[i])) {
            prop.extra_data = scratch->data;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
                prop.node_src_type[j] = cgraph->nodes[i]->src[j]->type;
            }
        }

        if (track) {
            // C826: the structure is the node's kind and its sources' kinds; a source that is another tensor of the
            // same kind (the scheduler's rotating input copies) changes the node's properties, not its structure
            ggml_cuda_graph_patch_node_kind kind;
            ggml_cuda_graph_patch_kind_of(cgraph->nodes[i], kind);
            const ggml_cuda_graph_patch_kind_diff diff = graph->node_structure_changed ? ggml_cuda_graph_patch_kind_diff() :
                ggml_cuda_graph_patch_kind_compare(graph->node_kinds[i], kind);
            if (graph->node_structure_changed || diff.field != GGML_CUDA_GRAPH_PATCH_FIELD_NONE ||
                    memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
                if (!graph->node_structure_changed && diff.field != GGML_CUDA_GRAPH_PATCH_FIELD_NONE) {
                    ggml_cuda_graphs_patch_note_structure(cgraph, i, diff);
                    graph->node_structure_changed = true;
                }
                graph->node_changed[i] = 1;
                graph->node_props[i] = prop;
                graph->node_kinds[i] = kind;
                res = true;
            }
        } else if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// GGML_CUDA_GRAPHS_PATCH: a full capture's recording of its groups, chunk by chunk
struct ggml_cuda_graph_patch_rec {
    bool                         ok = false; // recording, and every chunk so far was a chain cut into its groups
    size_t                       g0 = 0;     // the current chunk's first group
    std::vector<cudaGraphNode_t> tails;      // after each of the current chunk's groups, the chain's last node
};

// end the capture of chunk `idx`, update or create its executable and launch it. While rec records (patch mode), the
// executable is instantiated anew from the captured graph, which is kept (its nodes name the executable's), and the
// chunk's chain is cut into the groups recorded since the last chunk
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx,
        ggml_cuda_graph_patch_rec * rec = nullptr) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (rec != nullptr && rec->ok) {
        if (idx < graph->instances.size()) {
            CUDA_CHECK(cudaGraphExecDestroy(graph->instances[idx]));
            graph->instances[idx] = {};
        } else {
            GGML_ASSERT(idx == graph->instances.size());
            graph->instances.emplace_back();
        }
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
        if (graph->patch_templates.size() <= idx) {
            graph->patch_templates.resize(idx + 1, nullptr);
            graph->patch_chains.resize(idx + 1);
        }
        if (graph->patch_templates[idx] != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(graph->patch_templates[idx]));
        }
        graph->patch_templates[idx] = cuda_graph;
        rec->ok = ggml_cuda_graph_chain(cuda_graph, graph->patch_chains[idx]) &&
                  ggml_cuda_graph_patch_ranges(graph->patch_chains[idx], rec->tails, graph->patch_groups, rec->g0);
        rec->g0 = graph->patch_groups.size();
        rec->tails.clear();
        CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
        return;
    }

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
}
#endif // USE_CUDA_GRAPH

// GGML_CUDA_PROFILE=<file>: times every launch group (one node, or one group of fused nodes) of every graph evaluation
// with CUDA events recorded between the groups and writes one CSV line per group to <file>. Under stream capture the
// events become event-record nodes of the CUDA graph, so graph launches are timed as they run (the profiler leaves
// CUDA graphs on). NVIDIA's profilers refuse the CMP mining GPUs (P106 and others); this works on any GPU. The stream
// is synchronized after every evaluation, and each event adds a little GPU time: on a P106 est. 7-9 us a group, so
// small groups profile at several times their real time (Q681).
//
// GGML_CUDA_PROFILE_MODE picks what is timed (Q681); the CUDA graphs stay on in every mode:
//   group       the default above, unchanged
//   layer       an event where the layer of the launch groups changes (one segment per layer and card, plus
//               "input", "output" and "other"), and an event pair around the whole evaluation
//   sample=<N>  an event pair around every N-th launch group, the first one rotating by one per evaluation of the
//               same graph, so N evaluations in a row time every group once; under CUDA graphs each of the N phases
//               keeps its own captured executables (N times the graph memory; every phase is captured once after
//               each warm-up), and an event pair around the whole evaluation
//   graph       only an event pair around the whole evaluation (every chunk of a replayed CUDA graph)
// These modes do not synchronize: an evaluation's events are read when the same graph (and phase) is evaluated
// again, which in decoding is a token later, so the last evaluation of each graph is never written. An evaluation
// whose last event has not completed by then is written as one "(not ready)" line, and a replay of graphs captured
// before the loop last ran eagerly (whose events no longer match the spans) as one "(unmatched)" line, both with
// group -1. Their file has the columns
//   device,eval,host_ms,group,label,us,mode,graph,phase,how,groups,eval_groups,eval_us
// with one line per timed span: host_ms when the evaluation was enqueued (ms since the profiler started); group the
// span's first launch group; label the group's label (sample), "layer <n>"/"input"/"output"/"other" (layer) or
// "graph"; us the span's GPU time; graph the graph's number on its device; phase the sampling phase; how "replay"
// (a launch of captured CUDA graphs), "capture" or "eager"; groups the span's launch groups; eval_groups the
// evaluation's; eval_us the GPU time of the whole evaluation. scripts/prof_summary.py reads both formats.
struct ggml_cuda_profile_span {
    int ev_start;   // index into events
    int ev_end;
    int group;      // first launch group
    int n_groups;
};

struct ggml_cuda_profile_graph {
    std::vector<cudaEvent_t> events;  // group mode: events[k] before group k, events[k + 1] after it
    std::vector<std::string> labels;  // group mode: one per launch group; the other modes: one per span
    // the light modes
    std::vector<ggml_cuda_profile_span> spans;
    int          n_groups      = 0;       // launch groups when the loop last ran (eager or under capture)
    bool         loop_captured = false;   // the loop last ran under capture: replays record these spans' events
    int          graph_id      = -1;
    cudaEvent_t  ev_eval[2]    = { nullptr, nullptr };  // around the whole evaluation, never inside a capture
    bool         pending       = false;   // an evaluation whose events are not read yet
    bool         pending_ok    = false;   // its in-graph events match `spans`
    int64_t      pending_eval  = 0;
    double       pending_host_ms = 0.0;
    const char * pending_how   = "";
};

struct ggml_cuda_profile_state {
    FILE * f = nullptr;
    std::mutex mutex;
    ggml_cuda_profile_mode mode = GGML_CUDA_PROFILE_MODE_GROUP;
    int sample_n = 1;
    // (context, graph key, sampling phase); the phase is 0 outside sample mode
    std::map<std::tuple<const void *, const void *, int>, ggml_cuda_profile_graph> graphs;
    std::map<int, int64_t> n_eval;                                                         // per device
    std::map<std::pair<const void *, const void *>, int64_t> n_graph_eval;  // per (context, graph key): sample phases
    std::map<std::pair<const void *, const void *>, int> graph_ids;
    std::map<int, int> n_graph_ids;                                         // per device
    double last_flush_ms = 0.0;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    double now_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};

static ggml_cuda_profile_state * ggml_cuda_profile() {
    static ggml_cuda_profile_state * state = []() -> ggml_cuda_profile_state * {
        const char * path = getenv("GGML_CUDA_PROFILE");
        if (path == nullptr || path[0] == '\0') {
            return nullptr;
        }
        const char * mode_env = getenv("GGML_CUDA_PROFILE_MODE");
        ggml_cuda_profile_mode mode;
        int sample_n;
        if (!ggml_cuda_profile_parse_mode(mode_env, mode, sample_n)) {
            GGML_ABORT("GGML_CUDA_PROFILE_MODE=%s: expected group, layer, sample=<1..%d> or graph",
                       mode_env, GGML_CUDA_PROFILE_SAMPLE_MAX);
        }
        ggml_cuda_profile_state * st = new ggml_cuda_profile_state;
        st->mode     = mode;
        st->sample_n = sample_n;
        st->f = fopen(path, "w");
        GGML_ASSERT(st->f != nullptr);
        if (mode == GGML_CUDA_PROFILE_MODE_GROUP) {
            fprintf(st->f, "device,eval,host_ms,group,label,us\n");
            GGML_LOG_INFO("%s: timing every launch group into %s\n", __func__, path);
        } else {
            setvbuf(st->f, nullptr, _IOFBF, 1 << 20);
            fprintf(st->f, "device,eval,host_ms,group,label,us,mode,graph,phase,how,groups,eval_groups,eval_us\n");
            GGML_LOG_INFO("%s: GGML_CUDA_PROFILE_MODE=%s%s: timing %s into %s, no synchronization\n", __func__,
                          ggml_cuda_profile_mode_name(mode),
                          mode == GGML_CUDA_PROFILE_MODE_SAMPLE ? ("=" + std::to_string(sample_n)).c_str() : "",
                          mode == GGML_CUDA_PROFILE_MODE_LAYER  ? "each layer's launch groups" :
                          mode == GGML_CUDA_PROFILE_MODE_SAMPLE ? "every N-th launch group, rotating" :
                                                                  "whole evaluations",
                          path);
        }
        return st;
    }();
    return state;
}

static bool ggml_cuda_profile_light(const ggml_cuda_profile_state * prof) {
    return prof != nullptr && prof->mode != GGML_CUDA_PROFILE_MODE_GROUP;
}

// "blk.12.ffn_up_exps.weight" -> "ffn_up_exps", "attn_norm-12" -> "attn_norm"
static std::string ggml_cuda_profile_name(const char * name) {
    std::string n = name;
    if (n.rfind("blk.", 0) == 0) {
        const size_t dot = n.find('.', 4);
        n = dot == std::string::npos ? n : n.substr(dot + 1);
    }
    const size_t w = n.rfind(".weight");
    if (w != std::string::npos) {
        n = n.substr(0, w);
    }
    const size_t dash = n.rfind('-');
    if (dash != std::string::npos && dash + 1 < n.size() && n.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
        n = n.substr(0, dash);
    }
    for (char & c : n) {
        if (c == ',' || c == ' ') {
            c = '_';
        }
    }
    return n;
}

// The ops of nodes i0..i1, then each matrix product's weight name, type and shape (K x N), e.g.
// "MUL_MAT_ID+MUL_MAT_ID+GLU ffn_up_exps:q5_0:2048x512 ffn_gate_exps:q5_0:2048x512"
static std::string ggml_cuda_profile_label(const ggml_cgraph * cgraph, const int i0, const int i1) {
    std::string ops;
    std::string weights;
    for (int i = i0; i <= i1; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (!ops.empty()) {
            ops += "+";
        }
        ops += ggml_op_desc(node);
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] != nullptr) {
            const ggml_tensor * w = node->src[0];
            weights += " " + ggml_cuda_profile_name(w->name) + ":" + ggml_type_name(w->type) + ":" +
                std::to_string(w->ne[0]) + "x" + std::to_string(w->ne[1]);
        }
    }
    if (weights.empty()) {
        weights = " " + ggml_cuda_profile_name(cgraph->nodes[i0]->name);
    }
    return ops + weights;
}

static void ggml_cuda_profile_record(ggml_cuda_profile_graph & pg, const size_t k, cudaStream_t stream) {
    while (pg.events.size() <= k) {
        cudaEvent_t ev;
        CUDA_CHECK(cudaEventCreate(&ev));
        pg.events.push_back(ev);
    }
    // under stream capture only an external event-record node records at every graph launch
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive) {
        CUDA_CHECK(cudaEventRecordWithFlags(pg.events[k], stream, cudaEventRecordExternal));
    } else {
        CUDA_CHECK(cudaEventRecord(pg.events[k], stream));
    }
}

static void ggml_cuda_profile_write(ggml_cuda_profile_state * prof, ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    std::lock_guard<std::mutex> lock(prof->mutex);
    const ggml_cuda_profile_graph & pg = prof->graphs[{ cuda_ctx, graph_key, 0 }];
    const int64_t eval = prof->n_eval[cuda_ctx->device]++;
    const double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof->t0).count();
    for (size_t k = 0; k < pg.labels.size(); ++k) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, pg.events[k], pg.events[k + 1]));
        fprintf(prof->f, "%d,%" PRId64 ",%.3f,%zu,%s,%.2f\n", cuda_ctx->device, eval, host_ms, k, pg.labels[k].c_str(), 1000.0 * ms);
    }
    fflush(prof->f);
}

// The light modes. The layer of a node: its name, else a source weight's "blk.<n>." name.
static int ggml_cuda_profile_layer(const ggml_tensor * node) {
    const int layer = ggml_cuda_profile_layer_of_name(node->name);
    if (layer != GGML_CUDA_PROFILE_LAYER_UNKNOWN) {
        return layer;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (node->src[j] != nullptr) {
            const int w = ggml_cuda_profile_layer_of_weight(node->src[j]->name);
            if (w != GGML_CUDA_PROFILE_LAYER_UNKNOWN) {
                return w;
            }
        }
    }
    return GGML_CUDA_PROFILE_LAYER_UNKNOWN;
}

// sample mode: the phase of this evaluation of the graph (0 in the other modes)
static int ggml_cuda_profile_next_phase(ggml_cuda_profile_state * prof, ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    if (prof->mode != GGML_CUDA_PROFILE_MODE_SAMPLE) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(prof->mutex);
    return (int) (prof->n_graph_eval[{ cuda_ctx, graph_key }]++ % prof->sample_n);
}

// writes the pending evaluation of pg: every span's GPU time, or one "(not ready)" line if its last event has not
// completed (nothing waits for it); called with prof->mutex held
static void ggml_cuda_profile_light_write(ggml_cuda_profile_state * prof, ggml_cuda_profile_graph & pg, const int device, const int phase) {
    pg.pending = false;
    const char * mode = ggml_cuda_profile_mode_name(prof->mode);
    const cudaError_t st = cudaEventQuery(pg.ev_eval[1]);
    if (st == cudaErrorNotReady) {
        (void) cudaGetLastError(); // not an error
    } else {
        CUDA_CHECK(st);
    }
    if (st == cudaErrorNotReady || !pg.pending_ok) {
        fprintf(prof->f, "%d,%" PRId64 ",%.3f,-1,%s,0.00,%s,%d,%d,%s,0,0,-1\n", device, pg.pending_eval,
                pg.pending_host_ms, st == cudaErrorNotReady ? "(not ready)" : "(unmatched)", mode, pg.graph_id, phase,
                pg.pending_how);
        return;
    }
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, pg.ev_eval[0], pg.ev_eval[1]));
    const double eval_us = 1000.0 * ms;
    if (prof->mode == GGML_CUDA_PROFILE_MODE_GRAPH) {
        fprintf(prof->f, "%d,%" PRId64 ",%.3f,0,graph,%.2f,%s,%d,%d,%s,%d,%d,%.2f\n", device, pg.pending_eval,
                pg.pending_host_ms, eval_us, mode, pg.graph_id, phase, pg.pending_how, pg.n_groups, pg.n_groups, eval_us);
    } else {
        for (size_t j = 0; j < pg.spans.size(); ++j) {
            const ggml_cuda_profile_span & sp = pg.spans[j];
            CUDA_CHECK(cudaEventElapsedTime(&ms, pg.events[sp.ev_start], pg.events[sp.ev_end]));
            fprintf(prof->f, "%d,%" PRId64 ",%.3f,%d,%s,%.2f,%s,%d,%d,%s,%d,%d,%.2f\n", device, pg.pending_eval,
                    pg.pending_host_ms, sp.group, pg.labels[j].c_str(), 1000.0 * ms, mode, pg.graph_id, phase,
                    pg.pending_how, sp.n_groups, pg.n_groups, eval_us);
        }
    }
    const double now = prof->now_ms();
    if (now - prof->last_flush_ms >= 1000.0) {
        fflush(prof->f);
        prof->last_flush_ms = now;
    }
}

// at the start of an evaluation, before any capture begins: write this graph and phase's previous evaluation, which
// re-recording its events would overwrite, then record the evaluation's start event
static ggml_cuda_profile_graph * ggml_cuda_profile_light_begin(ggml_cuda_profile_state * prof, ggml_backend_cuda_context * cuda_ctx, const void * graph_key, const int phase) {
    std::lock_guard<std::mutex> lock(prof->mutex);
    ggml_cuda_profile_graph & pg = prof->graphs[{ cuda_ctx, graph_key, phase }];
    if (pg.ev_eval[0] == nullptr) {
        CUDA_CHECK(cudaEventCreate(&pg.ev_eval[0]));
        CUDA_CHECK(cudaEventCreate(&pg.ev_eval[1]));
        const std::pair<const void *, const void *> key(cuda_ctx, graph_key);
        auto [it, inserted] = prof->graph_ids.try_emplace(key, 0);
        if (inserted) {
            it->second = prof->n_graph_ids[cuda_ctx->device]++;
        }
        pg.graph_id = it->second;
    }
    if (pg.pending) {
        ggml_cuda_profile_light_write(prof, pg, cuda_ctx->device, phase);
    }
    CUDA_CHECK(cudaEventRecord(pg.ev_eval[0], cuda_ctx->stream()));
    return &pg;
}

// after the evaluation's last launch: record its end event; it is written at the next evaluation of the same graph
static void ggml_cuda_profile_light_end(ggml_cuda_profile_state * prof, ggml_backend_cuda_context * cuda_ctx, ggml_cuda_profile_graph * pg, const char * how) {
    std::lock_guard<std::mutex> lock(prof->mutex);
    CUDA_CHECK(cudaEventRecord(pg->ev_eval[1], cuda_ctx->stream()));
    pg->pending         = true;
    // a replay records the events of the capture; if the loop ran eagerly since, `spans` describes something else
    pg->pending_ok      = strcmp(how, "replay") != 0 || pg->loop_captured;
    pg->pending_eval    = prof->n_eval[cuda_ctx->device]++;
    pg->pending_host_ms = prof->now_ms();
    pg->pending_how     = how;
}

// the light modes' events inside one run of the evaluation loop (eager or under capture); a replay of the captured
// graphs records the same events at the same places, so the spans built here describe every replay
struct ggml_cuda_profile_loop {
    ggml_cuda_profile_state    * prof   = nullptr;
    ggml_cuda_profile_graph    * pg     = nullptr;
    ggml_backend_cuda_context  * cuda_ctx = nullptr;
    int  phase   = 0;
    int  k       = 0;      // launch groups so far
    int  n_ev    = 0;      // events recorded so far
    bool sampled = false;  // sample mode: the group being launched is timed
    ggml_cuda_profile_layer_plan plan;

    ggml_cuda_profile_loop(ggml_cuda_profile_state * prof, ggml_cuda_profile_graph * pg, ggml_backend_cuda_context * cuda_ctx, const int phase, const bool capturing) :
        prof(prof), pg(pg), cuda_ctx(cuda_ctx), phase(phase) {
        if (pg == nullptr) {
            return;
        }
        pg->spans.clear();
        pg->labels.clear();
        pg->loop_captured = capturing;
        if (prof->mode == GGML_CUDA_PROFILE_MODE_LAYER) {
            plan.begin();
            record();
        }
    }

    void record() {
        ggml_cuda_profile_record(*pg, n_ev++, cuda_ctx->stream());
    }

    // before launch group k, whose first node is cgraph->nodes[i]
    void before(const ggml_cgraph * cgraph, const int i) {
        if (pg == nullptr) {
            return;
        }
        if (prof->mode == GGML_CUDA_PROFILE_MODE_LAYER) {
            if (plan.group(ggml_cuda_profile_layer(cgraph->nodes[i]))) {
                record();
            }
        } else if (prof->mode == GGML_CUDA_PROFILE_MODE_SAMPLE) {
            sampled = ggml_cuda_profile_sampled(k, prof->sample_n, phase);
            if (sampled) {
                record();
            }
        }
    }

    // after launch group k, nodes i0..i1
    void after(const ggml_cgraph * cgraph, const int i0, const int i1) {
        if (pg == nullptr) {
            return;
        }
        if (sampled) {
            record();
            pg->spans.push_back({ n_ev - 2, n_ev - 1, k, 1 });
            pg->labels.push_back(ggml_cuda_profile_label(cgraph, i0, i1));
            sampled = false;
        }
        k++;
    }

    void end() {
        if (pg == nullptr) {
            return;
        }
        if (prof->mode == GGML_CUDA_PROFILE_MODE_LAYER) {
            if (plan.end()) {
                record();
            }
            for (size_t j = 0; j < plan.segs.size(); ++j) {
                const ggml_cuda_profile_layer_plan::segment & s = plan.segs[j];
                pg->spans.push_back({ (int) j, (int) j + 1, s.first, s.n_groups });
                pg->labels.push_back(ggml_cuda_profile_layer_label(s.layer));
            }
        }
        pg->n_groups = k;
    }
};

// GGML_CUDA_GRAPHS_PATCH: the bytes the stream's pool holds now (0 before its first use, which this does not cause)
static size_t ggml_cuda_pool_used_now(const ggml_backend_cuda_context * cuda_ctx) {
    const std::unique_ptr<ggml_cuda_pool> & p = cuda_ctx->pools[cuda_ctx->device][cuda_ctx->curr_stream_no];
    return p ? p->used() : 0;
}

// patch_record (GGML_CUDA_GRAPHS_PATCH, a capture only): the capture records each dispatch group's nodes, the pool's use
// before it and the CUDA nodes it made, so that later evaluations can be patched (ggml_cuda_graph_patch)
static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key, ggml_cuda_profile_graph * prof_light_graph, const int prof_phase, const bool patch_record = false) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;

    // GGML_CUDA_GRAPHS_PATCH: the recording of this capture; a capture that does not record leaves no templates, and
    // the executables it updates are not patched until a recording capture
    ggml_cuda_graph_patch_rec patch_rec;
    if (use_cuda_graph && cuda_graph_update_required && ggml_cuda_graphs_patch()) {
        graph->patch_ready = false;
        graph->patch_groups.clear();
        graph->patch_node_group.clear();
        graph->patch_gather.clear();
        if (patch_record) {
            patch_rec.ok = true;
            graph->patch_node_group.assign(cgraph->n_nodes, -1);
            graph->patch_gather.assign(cgraph->n_nodes, 0);
        } else if (!graph->patch_templates.empty()) {
            graph->patch_drop_templates(0);
        }
    }
    // a dispatch group [i, i + k] made while recording; pool_before: the pool's use before it
    const auto patch_note = [&](const int i, const int k, const size_t pool_before, const bool q8_clean) {
        if (!patch_rec.ok) {
            return;
        }
        cudaGraphNode_t tail = nullptr;
        if (!q8_clean || pool_before == SIZE_MAX || !ggml_cuda_graph_capture_tail(cuda_ctx->stream(), tail)) {
            patch_rec.ok = false;
            return;
        }
        ggml_cuda_graph_patch_group g;
        g.start     = i;
        g.end       = i + k;
        g.chunk     = (uint32_t) n_chunks;
        g.pool_used = pool_before;
        for (int j = i; j <= i + k; j++) {
            graph->patch_node_group[j] = (int32_t) graph->patch_groups.size();
        }
        graph->patch_groups.push_back(g);
        patch_rec.tails.push_back(tail);
    };
#else
    GGML_UNUSED(patch_record);
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            ggml_cuda_profile_state * prof = ggml_cuda_profile();
            ggml_cuda_profile_graph * prof_graph = nullptr;
            if (prof && prof->mode == GGML_CUDA_PROFILE_MODE_GROUP) {
                std::lock_guard<std::mutex> lock(prof->mutex);
                prof_graph = &prof->graphs[{ cuda_ctx, graph_key, 0 }];
                prof_graph->labels.clear();
                ggml_cuda_profile_record(*prof_graph, 0, cuda_ctx->stream());
            }
            // the loop runs under capture only when graphs are used
            ggml_cuda_profile_loop prof_loop(prof, prof_light_graph, cuda_ctx, prof_phase, use_cuda_graph);

            cuda_ctx->q8_1_row.src = nullptr;
            cuda_ctx->q8_1_row.n_written = cuda_ctx->q8_1_row.n_written_add = 0;
            cuda_ctx->q8_1_row.n_read = cuda_ctx->q8_1_row.n_quantized = 0;

            // a node that writes over the row the Q8_1 copy was made from makes the copy stale
            const auto q8_1_row_check = [&](const int first, const int last, const ggml_tensor * set_by_step) {
                const ggml_tensor * src = cuda_ctx->q8_1_row.src;
                if (src == nullptr || src != set_by_step) {
                    return; // none, or just written by this step
                }
                const char * s0 = (const char *) src->data;
                const char * s1 = s0 + ggml_nbytes(src);
                for (int j = first; j <= last; ++j) {
                    const ggml_tensor * n = cgraph->nodes[j];
                    const char * n0 = (const char *) n->data;
                    if (n0 != nullptr && n0 < s1 && s0 < n0 + ggml_nbytes(n)) {
                        cuda_ctx->q8_1_row.src = nullptr;
                        return;
                    }
                }
            };

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++, &patch_rec);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // a recurrent state gather whose gated_delta_net reads the cache row itself
                if (ggml_cuda_gdn_state_gather_skipped(cgraph, i)) {
#ifdef USE_CUDA_GRAPH
                    if (patch_record) {
                        graph->patch_gather[i] = 1;
                    }
#endif // USE_CUDA_GRAPH
                    continue;
                }

                const ggml_tensor * q8_1_row_before = cuda_ctx->q8_1_row.src;
#ifdef USE_CUDA_GRAPH
                const size_t patch_pool = patch_rec.ok ? ggml_cuda_pool_used_now(cuda_ctx) : 0;
#endif // USE_CUDA_GRAPH
                prof_loop.before(cgraph, i);
                ggml_cuda_internal_async_join(*cuda_ctx, node);

                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
                    prof_loop.after(cgraph, i, i + nodes_to_skip);
                    q8_1_row_check(i, i + nodes_to_skip, q8_1_row_before);
                    for (int j = i; cuda_ctx->moe_persistent.check_dst && j <= i + nodes_to_skip; ++j) {
                        ggml_cuda_moe_persistent_check_node(*cuda_ctx, cgraph->nodes[j]);
                    }
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    if (prof_graph) {
                        prof_graph->labels.push_back(ggml_cuda_profile_label(cgraph, i, i + nodes_to_skip));
                        ggml_cuda_profile_record(*prof_graph, prof_graph->labels.size(), cuda_ctx->stream());
                    }
#ifdef USE_CUDA_GRAPH
                    patch_note(i, nodes_to_skip, patch_pool, q8_1_row_before == nullptr);
#endif // USE_CUDA_GRAPH
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                prof_loop.after(cgraph, i, i);
#ifdef USE_CUDA_GRAPH
                patch_note(i, 0, patch_pool, q8_1_row_before == nullptr);
#endif // USE_CUDA_GRAPH
                q8_1_row_check(i, i, q8_1_row_before);
                if (cuda_ctx->moe_persistent.check_dst) {
                    ggml_cuda_moe_persistent_check_node(*cuda_ctx, node);
                }

                if (prof_graph) {
                    prof_graph->labels.push_back(ggml_cuda_profile_label(cgraph, i, i));
                    ggml_cuda_profile_record(*prof_graph, prof_graph->labels.size(), cuda_ctx->stream());
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
            ggml_cuda_moe_persistent_end_graph(*cuda_ctx);
            prof_loop.end();

            static const bool norm_q8_debug = [] {
                const char * env = getenv("GGML_CUDA_NORM_Q8_DEBUG");
                return env != nullptr && atoi(env) != 0;
            }();
            if (norm_q8_debug) {
                const auto & r = cuda_ctx->q8_1_row;
                GGML_LOG_INFO("%s: %s: %d nodes: %d norms wrote a Q8_1 row (%d with the residual add), "
                              "%d single-token products read one, %d quantized their activations\n", __func__,
                              cuda_ctx->name.c_str(), cgraph->n_nodes, r.n_written, r.n_written_add, r.n_read, r.n_quantized);
            }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++, &patch_rec);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            // GGML_CUDA_GRAPHS_PATCH: ready when every chunk was recorded and no persistent MoE layer ran (its kernel
            // keeps state on the host); otherwise nothing is patched until the next recording capture
            if (patch_record) {
                if (patch_rec.ok && cuda_ctx->moe_persistent.n_layers == 0 && graph->patch_templates.size() >= n_chunks) {
                    if (graph->patch_templates.size() > n_chunks) {
                        graph->patch_drop_templates(n_chunks);
                    }
                    graph->patch_ready = true;
                } else {
                    graph->patch_drop_templates(0);
                }
            }
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }

    if (ggml_cuda_profile_state * prof = ggml_cuda_profile(); prof && prof->mode == GGML_CUDA_PROFILE_MODE_GROUP) {
        ggml_cuda_profile_write(prof, cuda_ctx, graph_key);
    }
}

#ifdef USE_CUDA_GRAPH
#ifdef GGML_CUDA_GRAPHS_PATCH_API
// C826: a memset's or memcpy's parameters, compared field by field and described for the log
static bool ggml_cuda_graph_patch_same(const cudaMemsetParams & a, const cudaMemsetParams & b) {
    return a.dst == b.dst && a.pitch == b.pitch && a.value == b.value && a.elementSize == b.elementSize &&
           a.width == b.width && a.height == b.height;
}

static bool ggml_cuda_graph_patch_same(const cudaPitchedPtr & a, const cudaPitchedPtr & b) {
    return a.ptr == b.ptr && a.pitch == b.pitch && a.xsize == b.xsize && a.ysize == b.ysize;
}

static bool ggml_cuda_graph_patch_same(const cudaMemcpy3DParms & a, const cudaMemcpy3DParms & b) {
    return a.srcArray == b.srcArray && a.srcPos.x == b.srcPos.x && a.srcPos.y == b.srcPos.y && a.srcPos.z == b.srcPos.z &&
           ggml_cuda_graph_patch_same(a.srcPtr, b.srcPtr) && a.dstArray == b.dstArray && a.dstPos.x == b.dstPos.x &&
           a.dstPos.y == b.dstPos.y && a.dstPos.z == b.dstPos.z && ggml_cuda_graph_patch_same(a.dstPtr, b.dstPtr) &&
           a.extent.width == b.extent.width && a.extent.height == b.extent.height && a.extent.depth == b.extent.depth &&
           a.kind == b.kind;
}

static std::string ggml_cuda_graph_patch_desc(const cudaMemsetParams & p) {
    char buf[160];
    snprintf(buf, sizeof(buf), "width %zu height %zu element %u pitch %zu value %u", p.width, p.height, p.elementSize,
             p.pitch, p.value);
    return buf;
}

static std::string ggml_cuda_graph_patch_desc(const cudaMemcpy3DParms & p) {
    char buf[200];
    snprintf(buf, sizeof(buf), "extent %zux%zux%zu kind %d src pitch %zu dst pitch %zu%s", p.extent.width,
             p.extent.height, p.extent.depth, (int) p.kind, p.srcPtr.pitch, p.dstPtr.pitch,
             p.srcArray != nullptr || p.dstArray != nullptr ? " (an array)" : "");
    return buf;
}

static std::string ggml_cuda_graph_patch_desc(const CUDA_KERNEL_NODE_PARAMS & p) {
    char buf[160];
    snprintf(buf, sizeof(buf), "grid %ux%ux%u block %ux%ux%u shared %u", p.gridDimX, p.gridDimY, p.gridDimZ,
             p.blockDimX, p.blockDimY, p.blockDimZ, p.sharedMemBytes);
    return buf;
}

static std::string ggml_cuda_graph_patch_err(const cudaError_t e) {
    return cudaGetErrorName(e);
}

static std::string ggml_cuda_graph_patch_err(const CUresult e) {
    const char * name = nullptr;
    return cuGetErrorName(e, &name) == CUDA_SUCCESS && name != nullptr ? std::string(name) : "CUresult " + std::to_string((int) e);
}
#endif // GGML_CUDA_GRAPHS_PATCH_API

// GGML_CUDA_GRAPHS_PATCH (C779, graph-patch.h): an evaluation the force plan would capture again is patched instead.
// The groups near its changed nodes (ggml_cuda_graph_patch_dirty) are re-dispatched, in order, into one scratch capture;
// each must fuse the nodes it fused and make CUDA nodes of the kinds it made, from the pool use it had, and their
// parameters are set in the executables, which then replay as if captured from this evaluation's properties. Returns
// GGML_CUDA_GRAPH_PATCH_NONE when they do, else why not: the caller captures in full, which records again. n_groups,
// n_nodes and n_cuda: the groups, ggml nodes and CUDA nodes re-dispatched and set; n_kept: the memset and memcpy nodes
// whose new parameters the executable held already, left as they were (C826)
static int ggml_cuda_graph_patch(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_cuda_graph * graph,
        int & n_groups, int & n_nodes, int & n_cuda, int & n_kept) {
    n_groups = n_nodes = n_cuda = n_kept = 0;
#ifdef GGML_CUDA_GRAPHS_PATCH_API
    const int n = cgraph->n_nodes;
    if (graph->patch_node_group.size() != (size_t) n || graph->patch_gather.size() != (size_t) n ||
            graph->node_changed.size() != (size_t) n) {
        return graph->node_structure_changed ? GGML_CUDA_GRAPH_PATCH_STRUCTURE : GGML_CUDA_GRAPH_PATCH_NOT_READY;
    }
    int n_dirty_nodes = 0;
    const std::vector<int> dirty = ggml_cuda_graph_patch_dirty(graph->patch_groups, graph->patch_node_group,
        graph->node_changed, ggml_cuda_graphs_patch_window(), n_dirty_nodes);
    int r = ggml_cuda_graph_patch_precheck(graph->patch_ready, graph->node_structure_changed, graph->instances.size(),
        graph->patch_templates.size(), n_dirty_nodes, n, ggml_cuda_graphs_patch_max());
    if (r != GGML_CUDA_GRAPH_PATCH_NONE) {
        return r;
    }

    // the loop's skips stay as recorded: a changed node it skipped is skipped still, and every state gather (whose
    // decision reads nodes up to 256 ahead) is or is not skipped as before
    for (int i = 0; i < n; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        const bool passive = ggml_cuda_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
        if (graph->node_changed[i] && graph->patch_node_group[i] < 0 && !graph->patch_gather[i] && !passive) {
            return GGML_CUDA_GRAPH_PATCH_SKIP;
        }
        if (node->op == GGML_OP_GET_ROWS && graph->patch_node_group[i] < 0 && !passive) {
            if (ggml_cuda_gdn_state_gather_skipped(cgraph, i) != (graph->patch_gather[i] != 0)) {
                return GGML_CUDA_GRAPH_PATCH_SKIP;
            }
        } else if (node->op == GGML_OP_GET_ROWS && graph->patch_node_group[i] >= 0 &&
                   graph->patch_groups[graph->patch_node_group[i]].start == i && ggml_cuda_gdn_state_gather_skipped(cgraph, i)) {
            return GGML_CUDA_GRAPH_PATCH_SKIP;
        }
    }

    cudaStream_t stream = cuda_ctx->stream();
    ggml_cuda_keepalive_graph_begin(ggml_cuda_get_physical_device(cuda_ctx->device), true);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));

    std::vector<cudaGraphNode_t> tails;
    tails.reserve(dirty.size());
    for (const int g : dirty) {
        const ggml_cuda_graph_patch_group & grp = graph->patch_groups[g];
        const int i = grp.start;
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                ggml_cuda_gdn_state_gather_skipped(cgraph, i)) {
            r = GGML_CUDA_GRAPH_PATCH_SKIP;
            break;
        }
        if (ggml_cuda_pool_used_now(cuda_ctx) != grp.pool_used) {
            r = GGML_CUDA_GRAPH_PATCH_POOL;
            break;
        }
        cuda_ctx->q8_1_row.src = nullptr;
        const int k = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
        if (k == 0) {
            const bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
            if (!ok) {
                GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
            }
            GGML_ASSERT(ok);
        }
        cudaGraphNode_t tail = nullptr;
        if (k != grp.end - grp.start || cuda_ctx->moe_persistent.n_layers != 0) {
            r = GGML_CUDA_GRAPH_PATCH_FUSE;
            break;
        }
        if (!ggml_cuda_graph_capture_tail(stream, tail)) {
            r = GGML_CUDA_GRAPH_PATCH_NODES;
            break;
        }
        tails.push_back(tail);
    }
    cuda_ctx->q8_1_row.src = nullptr;

    cudaGraph_t scratch = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream, &scratch));
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }

    if (r == GGML_CUDA_GRAPH_PATCH_NONE) {
        std::vector<cudaGraphNode_t> chain;
        std::vector<ggml_cuda_graph_patch_group> made(dirty.size());
        if (!ggml_cuda_graph_chain(scratch, chain) || !ggml_cuda_graph_patch_ranges(chain, tails, made, 0)) {
            r = GGML_CUDA_GRAPH_PATCH_NODES;
        }
        // the kinds first, so that no executable is touched unless every node maps
        for (size_t d = 0; r == GGML_CUDA_GRAPH_PATCH_NONE && d < dirty.size(); d++) {
            const ggml_cuda_graph_patch_group & grp = graph->patch_groups[dirty[d]];
            if (made[d].count != grp.count || grp.chunk >= graph->instances.size() ||
                    grp.chunk >= graph->patch_chains.size() || grp.first + grp.count > graph->patch_chains[grp.chunk].size()) {
                r = GGML_CUDA_GRAPH_PATCH_NODES;
                break;
            }
            for (uint32_t j = 0; j < grp.count; j++) {
                cudaGraphNodeType ts = cudaGraphNodeTypeEmpty, td = cudaGraphNodeTypeEmpty;
                CUDA_CHECK(cudaGraphNodeGetType(chain[made[d].first + j], &ts));
                CUDA_CHECK(cudaGraphNodeGetType(graph->patch_chains[grp.chunk][grp.first + j], &td));
                if (ts != td || (ts != cudaGraphNodeTypeKernel && ts != cudaGraphNodeTypeMemset && ts != cudaGraphNodeTypeMemcpy)) {
                    r = GGML_CUDA_GRAPH_PATCH_NODES;
                    break;
                }
            }
        }
        // the parameters: kernels through the driver API, whose node calls also take the kernels that libraries
        // launch with it (cuBLAS), which the runtime's cudaGraphKernelNodeGetParams refuses. C826: a memset or memcpy
        // whose new parameters equal its template node's (which hold the executable's) is left as it is; else it is
        // set in the executable and then in the template (ggml_cuda_graph_patch_action_for). A refused call is logged
        // by call, node type, ggml op and CUDA error (ggml_cuda_graphs_patch_refused)
        for (size_t d = 0; r == GGML_CUDA_GRAPH_PATCH_NONE && d < dirty.size(); d++) {
            const ggml_cuda_graph_patch_group & grp = graph->patch_groups[dirty[d]];
            cudaGraphExec_t exec = graph->instances[grp.chunk];
            for (uint32_t j = 0; j < grp.count; j++) {
                cudaGraphNode_t src = chain[made[d].first + j];
                cudaGraphNode_t dst = graph->patch_chains[grp.chunk][grp.first + j];
                cudaGraphNodeType t = cudaGraphNodeTypeEmpty;
                CUDA_CHECK(cudaGraphNodeGetType(src, &t));
                const char * call = nullptr; // the refused call
                std::string  err, desc;
                int          act  = GGML_CUDA_GRAPH_PATCH_SET_EXEC;
                if (t == cudaGraphNodeTypeKernel) {
                    CUDA_KERNEL_NODE_PARAMS p;
                    CUresult e = cuGraphKernelNodeGetParams(src, &p);
                    if (e != CUDA_SUCCESS) {
                        call = "cuGraphKernelNodeGetParams";
                    } else {
                        desc = ggml_cuda_graph_patch_desc(p);
                        e = cuGraphExecKernelNodeSetParams(exec, dst, &p);
                        call = e != CUDA_SUCCESS ? "cuGraphExecKernelNodeSetParams" : nullptr;
                    }
                    err = call != nullptr ? ggml_cuda_graph_patch_err(e) : std::string();
                } else if (t == cudaGraphNodeTypeMemset) {
                    cudaMemsetParams p, held;
                    memset(&p, 0, sizeof(p));
                    memset(&held, 0, sizeof(held));
                    cudaError_t e = cudaGraphMemsetNodeGetParams(src, &p);
                    call = e != cudaSuccess ? "cudaGraphMemsetNodeGetParams" : nullptr;
                    if (call == nullptr) {
                        e = cudaGraphMemsetNodeGetParams(dst, &held);
                        call = e != cudaSuccess ? "cudaGraphMemsetNodeGetParams/template" : nullptr;
                    }
                    if (call == nullptr) {
                        act  = ggml_cuda_graph_patch_action_for(false, ggml_cuda_graph_patch_same(p, held));
                        desc = "new " + ggml_cuda_graph_patch_desc(p) + ", held " + ggml_cuda_graph_patch_desc(held);
                    }
                    if (call == nullptr && act == GGML_CUDA_GRAPH_PATCH_SET_BOTH) {
                        e = cudaGraphExecMemsetNodeSetParams(exec, dst, &p);
                        call = e != cudaSuccess ? "cudaGraphExecMemsetNodeSetParams" : nullptr;
                        if (call == nullptr) {
                            e = cudaGraphMemsetNodeSetParams(dst, &p);
                            call = e != cudaSuccess ? "cudaGraphMemsetNodeSetParams/template" : nullptr;
                        }
                    }
                    err = call != nullptr ? ggml_cuda_graph_patch_err(e) : std::string();
                } else {
                    cudaMemcpy3DParms p, held;
                    memset(&p, 0, sizeof(p));
                    memset(&held, 0, sizeof(held));
                    cudaError_t e = cudaGraphMemcpyNodeGetParams(src, &p);
                    call = e != cudaSuccess ? "cudaGraphMemcpyNodeGetParams" : nullptr;
                    if (call == nullptr) {
                        e = cudaGraphMemcpyNodeGetParams(dst, &held);
                        call = e != cudaSuccess ? "cudaGraphMemcpyNodeGetParams/template" : nullptr;
                    }
                    if (call == nullptr) {
                        act  = ggml_cuda_graph_patch_action_for(false, ggml_cuda_graph_patch_same(p, held));
                        desc = "new " + ggml_cuda_graph_patch_desc(p) + ", held " + ggml_cuda_graph_patch_desc(held);
                    }
                    if (call == nullptr && act == GGML_CUDA_GRAPH_PATCH_SET_BOTH) {
                        e = cudaGraphExecMemcpyNodeSetParams(exec, dst, &p);
                        call = e != cudaSuccess ? "cudaGraphExecMemcpyNodeSetParams" : nullptr;
                        if (call == nullptr) {
                            e = cudaGraphMemcpyNodeSetParams(dst, &p);
                            call = e != cudaSuccess ? "cudaGraphMemcpyNodeSetParams/template" : nullptr;
                        }
                    }
                    err = call != nullptr ? ggml_cuda_graph_patch_err(e) : std::string();
                }
                if (call != nullptr) {
                    (void) cudaGetLastError();
                    const ggml_tensor * first = cgraph->nodes[grp.start];
                    const char * type_name = t == cudaGraphNodeTypeKernel ? "kernel" : t == cudaGraphNodeTypeMemset ? "memset" : "memcpy";
                    char where[200];
                    snprintf(where, sizeof(where), "node \"%s\" (%d of %d, group of %d ggml nodes), chunk %u, CUDA node %u of %zu: ",
                             first->name, grp.start, n, grp.end - grp.start + 1, grp.chunk, grp.first + j,
                             graph->patch_chains[grp.chunk].size());
                    ggml_cuda_graphs_patch_refused(std::string(call) + " " + type_name + " " + ggml_op_desc(first) + " " + err,
                                                   where + desc);
                    r = GGML_CUDA_GRAPH_PATCH_API;
                    break;
                }
                if (act == GGML_CUDA_GRAPH_PATCH_KEEP) {
                    n_kept++;
                } else {
                    n_cuda++;
                }
            }
        }
    }
    CUDA_CHECK(cudaGraphDestroy(scratch));

    if (r != GGML_CUDA_GRAPH_PATCH_NONE) {
        // an executable may hold some of the new parameters: the full capture that follows instantiates anew
        graph->patch_ready = false;
        return r;
    }
    n_groups = (int) dirty.size();
    n_nodes  = n_dirty_nodes;
    return GGML_CUDA_GRAPH_PATCH_NONE;
#else
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(graph);
    return GGML_CUDA_GRAPH_PATCH_NOT_READY;
#endif // GGML_CUDA_GRAPHS_PATCH_API
}
#endif // USE_CUDA_GRAPH

// GGML_CUDA_PROFILE_HOST=<file>: one CSV line per graph evaluation: device, evaluation, the host time at entry to and
// exit from the backend's graph_compute (ms since the first evaluation), the GPU time between two CUDA events around
// the evaluation's work, and queued: how many of this card's earlier evaluations were still running on the card when the
// host entered this one. Only two events per evaluation are added. Comparing the GPU chain with the host timeline shows
// whether the GPUs or the host set the time per token.
// By default the host waits at each entry for the card's earlier evaluations and writes them (queued is then 0 or 1, and
// 1 means the host waited). That serializes a pipeline, which queues a card's next evaluation before its last one ends
// (R176: Flint's pipelined preset took 34.98 ms a token under it, 18.09 without).
// GGML_CUDA_PROFILE_HOST_NOWAIT=1 (C877): nothing waits. Each card keeps its evaluations in a queue of event pairs; at
// each entry the host writes, in order, those whose end event has passed (cudaEventQuery) and leaves the rest for a
// later entry. Whatever is left is written when the card's backend is freed, with one log line of counts per card.
// GGML_CUDA_PROFILE_HOST_ANCHORS (C1004; on by default with GGML_CUDA_PROFILE_HOST_NOWAIT=1, 0 turns it off, 1 turns it
// on in the waiting profile too): two more columns, gpu_start_ms and gpu_end_ms, the evaluation's start and end events on
// the card placed on the file's clock, so a pipelined step's map shows where each card sits idle. Each card gets a stream
// of its own that never holds work, and at an entry where the card's newest anchor is older than anchor_ms, an anchor
// event is recorded on that stream and the host's clock read: the card reaches it at once, so its time is the host's
// reading. (The card's compute stream cannot carry the anchor: in a pipeline a later card's stream always holds the next
// input's copy when the host enters it.) Each evaluation's events are placed from the newest anchor the card has reached,
// with cudaEventElapsedTime, which also gives the negative time to an event before the anchor; the anchor is never more
// than a few hundred milliseconds away, so the float keeps microseconds. Nothing waits; the columns are empty until the
// card reaches its first anchor. Each anchor is checked against the one before it (the card's clock against the
// host's), and the counts are logged at the backend's free.
struct ggml_cuda_profile_host_state {
    struct eval_rec {
        const void * ctx    = nullptr; // the backend context that entered it
        cudaEvent_t  start  = nullptr;
        cudaEvent_t  end    = nullptr;
        int64_t      eval   = 0;
        double       enter  = 0.0;
        double       exit   = 0.0;
        int          queued = 0;
        bool         ended  = false;   // its end event is recorded (at exit from graph_compute)
    };
    // GGML_CUDA_PROFILE_HOST_ANCHORS: an event on the card's anchor stream and the host's reading when it was recorded
    struct anchor_rec {
        cudaEvent_t ev = nullptr;
        double      ms = 0.0;
    };
    struct device_state {
        std::deque<eval_rec> recs;                              // entered and not yet written, oldest first
        std::vector<std::pair<cudaEvent_t, cudaEvent_t>> spare; // event pairs written and free again
        int64_t n          = 0; // evaluations entered
        int64_t n_written  = 0;
        int64_t n_queued   = 0; // entries with an earlier evaluation still unwritten
        int64_t n_waited   = 0; // entries at which the host waited
        int     max_queued = 0;
        // GGML_CUDA_PROFILE_HOST_ANCHORS
        cudaStream_t             anchor_stream = nullptr; // never holds work, so the card reaches an anchor at once
        std::deque<anchor_rec>   anchors;                 // recorded, not yet reached by the card, oldest first
        anchor_rec               base;                    // the newest anchor the card has reached (ev null: none yet)
        std::vector<cudaEvent_t> anchor_spare;
        int64_t n_anchors       = 0;
        int64_t n_checked       = 0;   // anchors checked against the one before
        double  sum_dev_us      = 0.0; // card's clock minus host's between two anchors, summed over the checks
        double  sum_span_ms     = 0.0; // the host's time between the two anchors, summed over the checks
        double  max_dev_us      = 0.0; // the largest |card's clock minus host's| at a check
        double  max_dev_span_ms = 0.0; // the time between the two anchors of that check
        double  max_dist_ms     = 0.0; // the farthest an event was placed from its anchor
    };
    // GGML_CUDA_PROFILE_HOST_ANCHORS: a card's new anchor at an entry once its newest is this old
    static constexpr double anchor_ms = 100.0;
    // GGML_CUDA_PROFILE_HOST_NOWAIT: at most this many unwritten evaluations per card; past it the host waits for the
    // oldest (counted in n_waited), so a card that never finishes cannot grow the queue without bound
    static constexpr size_t max_recs = 1024;

    FILE * f       = nullptr;
    bool   nowait  = false;
    bool   anchors = false;
    std::mutex mutex;
    std::map<int, device_state> devices;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    double now_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};

// set once the profile is on, for the flush at a backend's free
static ggml_cuda_profile_host_state * ggml_cuda_profile_host_on = nullptr;

static ggml_cuda_profile_host_state * ggml_cuda_profile_host() {
    static ggml_cuda_profile_host_state * state = []() -> ggml_cuda_profile_host_state * {
        const char * path = getenv("GGML_CUDA_PROFILE_HOST");
        if (path == nullptr || path[0] == '\0') {
            return nullptr;
        }
        ggml_cuda_profile_host_state * st = new ggml_cuda_profile_host_state;
        const char * nowait = getenv("GGML_CUDA_PROFILE_HOST_NOWAIT");
        st->nowait = nowait != nullptr && atoi(nowait) != 0;
        // the anchors follow the no-wait switch unless set (C1004)
        const char * anchors = getenv("GGML_CUDA_PROFILE_HOST_ANCHORS");
        st->anchors = anchors != nullptr && anchors[0] != '\0' ? atoi(anchors) != 0 : st->nowait;
        st->f = fopen(path, "w");
        GGML_ASSERT(st->f != nullptr);
        fprintf(st->f, "device,eval,host_enter_ms,host_exit_ms,gpu_us,queued%s\n", st->anchors ? ",gpu_start_ms,gpu_end_ms" : "");
        // the steady clock's time of the file's 0 ms: LLAMA_STEP_TRACE's header gives its own on the same clock (C405)
        GGML_LOG_INFO("%s: timing every graph evaluation into %s (its 0 ms is %.3f ms on the steady clock), %s%s\n", __func__,
                path, std::chrono::duration<double, std::milli>(st->t0.time_since_epoch()).count(),
                st->nowait ? "without waiting (GGML_CUDA_PROFILE_HOST_NOWAIT=1)" : "waiting for each card's earlier evaluations",
                st->anchors ? ", with each evaluation's start and end on the card (GGML_CUDA_PROFILE_HOST_ANCHORS)" : "");
        ggml_cuda_profile_host_on = st;
        return st;
    }();
    return state;
}

// whether the event has passed, without waiting
static bool ggml_cuda_profile_host_done_event(cudaEvent_t ev) {
    const cudaError_t err = cudaEventQuery(ev);
    if (err == cudaErrorNotReady) {
        (void) cudaGetLastError(); // not an error: clear it so that the next error check does not report it
        return false;
    }
    CUDA_CHECK(err);
    return true;
}

// whether the evaluation's end event has passed, without waiting
static bool ggml_cuda_profile_host_done(const ggml_cuda_profile_host_state::eval_rec & rec) {
    return ggml_cuda_profile_host_done_event(rec.end);
}

// GGML_CUDA_PROFILE_HOST_ANCHORS: the anchors the card has reached, in order, each checked against the one before (the
// card's clock between the two minus the host's) and made the base; called with ph->mutex held
static void ggml_cuda_profile_host_anchor_reached(ggml_cuda_profile_host_state::device_state & ds) {
    while (!ds.anchors.empty() && ggml_cuda_profile_host_done_event(ds.anchors.front().ev)) {
        const ggml_cuda_profile_host_state::anchor_rec a = ds.anchors.front();
        ds.anchors.pop_front();
        if (ds.base.ev != nullptr) {
            float gpu_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ds.base.ev, a.ev));
            const double span_ms = a.ms - ds.base.ms;
            const double dev_us  = 1000.0 * (gpu_ms - span_ms);
            ds.n_checked++;
            ds.sum_dev_us  += dev_us;
            ds.sum_span_ms += span_ms;
            if (std::fabs(dev_us) >= std::fabs(ds.max_dev_us)) {
                ds.max_dev_us      = dev_us;
                ds.max_dev_span_ms = span_ms;
            }
            ds.anchor_spare.push_back(ds.base.ev);
        }
        ds.base = a;
    }
}

// writes the card's oldest unwritten evaluation, whose end event has passed, and keeps its events for reuse; called
// with ph->mutex held
static void ggml_cuda_profile_host_write_front(ggml_cuda_profile_host_state * ph, const int device,
                                               ggml_cuda_profile_host_state::device_state & ds) {
    ggml_cuda_profile_host_state::eval_rec rec = ds.recs.front();
    ds.recs.pop_front();
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, rec.start, rec.end));
    if (!ph->anchors) {
        fprintf(ph->f, "%d,%" PRId64 ",%.3f,%.3f,%.2f,%d\n", device, rec.eval, rec.enter, rec.exit, 1000.0 * ms, rec.queued);
    } else {
        ggml_cuda_profile_host_anchor_reached(ds);
        if (ds.base.ev != nullptr) {
            // from the newest anchor the card has reached, before or after the events (a negative time is exact too)
            float to_start = 0.0f;
            float to_end   = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&to_start, ds.base.ev, rec.start));
            CUDA_CHECK(cudaEventElapsedTime(&to_end,   ds.base.ev, rec.end));
            fprintf(ph->f, "%d,%" PRId64 ",%.3f,%.3f,%.2f,%d,%.3f,%.3f\n", device, rec.eval, rec.enter, rec.exit, 1000.0 * ms,
                    rec.queued, ds.base.ms + to_start, ds.base.ms + to_end);
            ds.max_dist_ms = std::max(ds.max_dist_ms, (double) std::max(std::fabs(to_start), std::fabs(to_end)));
        } else {
            fprintf(ph->f, "%d,%" PRId64 ",%.3f,%.3f,%.2f,%d,,\n", device, rec.eval, rec.enter, rec.exit, 1000.0 * ms, rec.queued);
        }
    }
    ds.spare.emplace_back(rec.start, rec.end);
    ds.n_written++;
}

// GGML_CUDA_PROFILE_HOST_ANCHORS: at an entry, a new anchor on the card's anchor stream once its newest is anchor_ms old;
// called with ph->mutex held, on the card's device
static void ggml_cuda_profile_host_anchor(ggml_cuda_profile_host_state * ph, ggml_cuda_profile_host_state::device_state & ds) {
    const double newest = !ds.anchors.empty() ? ds.anchors.back().ms : ds.base.ev != nullptr ? ds.base.ms : -1e300;
    if (ph->now_ms() - newest < ggml_cuda_profile_host_state::anchor_ms) {
        return;
    }
    if (ds.anchor_stream == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&ds.anchor_stream, cudaStreamNonBlocking));
    }
    ggml_cuda_profile_host_state::anchor_rec a;
    if (!ds.anchor_spare.empty()) {
        a.ev = ds.anchor_spare.back();
        ds.anchor_spare.pop_back();
    } else {
        CUDA_CHECK(cudaEventCreate(&a.ev));
    }
    CUDA_CHECK(cudaEventRecord(a.ev, ds.anchor_stream));
    a.ms = ph->now_ms();
    ds.anchors.push_back(a);
    ds.n_anchors++;
}

// at entry to graph_compute: write the card's earlier evaluations that have finished (by default after waiting for all
// of them), record the start event of this one
static void ggml_cuda_profile_host_enter(ggml_cuda_profile_host_state * ph, ggml_backend_cuda_context * cuda_ctx) {
    std::lock_guard<std::mutex> lock(ph->mutex);
    const int device = cuda_ctx->device;
    ggml_cuda_profile_host_state::device_state & ds = ph->devices[device];

    // the finished ones, in order; the rest (the first one still running and every later one) are queued
    while (!ds.recs.empty() && ds.recs.front().ended && ggml_cuda_profile_host_done(ds.recs.front())) {
        ggml_cuda_profile_host_write_front(ph, device, ds);
    }
    const int queued = (int) ds.recs.size();
    if (queued > 0) {
        ds.n_queued++;
        ds.max_queued = std::max(ds.max_queued, queued);
    }
    // by default wait for every one of them; without waiting only past max_recs, for the oldest
    const size_t keep = ph->nowait ? ggml_cuda_profile_host_state::max_recs - 1 : 0;
    bool waited = false;
    while (ds.recs.size() > keep && ds.recs.front().ended) {
        CUDA_CHECK(cudaEventSynchronize(ds.recs.front().end));
        ggml_cuda_profile_host_write_front(ph, device, ds);
        waited = true;
    }
    ds.n_waited += waited ? 1 : 0;

    if (ph->anchors) {
        ggml_cuda_profile_host_anchor(ph, ds);
    }

    ggml_cuda_profile_host_state::eval_rec rec;
    if (!ds.spare.empty()) {
        rec.start = ds.spare.back().first;
        rec.end   = ds.spare.back().second;
        ds.spare.pop_back();
    } else {
        CUDA_CHECK(cudaEventCreate(&rec.start));
        CUDA_CHECK(cudaEventCreate(&rec.end));
    }
    rec.ctx    = cuda_ctx;
    rec.eval   = ds.n++;
    rec.queued = queued;
    rec.enter  = ph->now_ms();
    CUDA_CHECK(cudaEventRecord(rec.start, cuda_ctx->stream()));
    ds.recs.push_back(rec);
}

// at exit from graph_compute: record the end event of the evaluation this backend context entered
static void ggml_cuda_profile_host_exit(ggml_cuda_profile_host_state * ph, ggml_backend_cuda_context * cuda_ctx) {
    std::lock_guard<std::mutex> lock(ph->mutex);
    ggml_cuda_profile_host_state::device_state & ds = ph->devices[cuda_ctx->device];
    for (auto it = ds.recs.rbegin(); it != ds.recs.rend(); ++it) {
        if (!it->ended && it->ctx == cuda_ctx) {
            CUDA_CHECK(cudaEventRecord(it->end, cuda_ctx->stream()));
            it->exit  = ph->now_ms();
            it->ended = true;
            return;
        }
    }
    GGML_ABORT("%s: CUDA%d: no evaluation entered by this backend", __func__, cuda_ctx->device);
}

// at a backend's free: the card's evaluations not yet written, waited for and written, then the card's counts
static void ggml_cuda_profile_host_flush(const int device) {
    ggml_cuda_profile_host_state * ph = ggml_cuda_profile_host_on;
    if (ph == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(ph->mutex);
    auto it = ph->devices.find(device);
    if (it == ph->devices.end()) {
        return;
    }
    ggml_cuda_profile_host_state::device_state & ds = it->second;
    ggml_cuda_set_device(device);
    while (!ds.recs.empty() && ds.recs.front().ended) {
        CUDA_CHECK(cudaEventSynchronize(ds.recs.front().end));
        ggml_cuda_profile_host_write_front(ph, device, ds);
    }
    fflush(ph->f);
    GGML_LOG_INFO("%s: CUDA%d: %" PRId64 " evaluations, %" PRId64 " written; %" PRId64 " entered with earlier ones "
                  "still running (at most %d), the host waited at %" PRId64 "\n", __func__, device, ds.n, ds.n_written,
                  ds.n_queued, ds.max_queued, ds.n_waited);
    if (ph->anchors) {
        ggml_cuda_profile_host_anchor_reached(ds);
        GGML_LOG_INFO("%s: CUDA%d: %" PRId64 " anchors, events placed at most %.3f ms from theirs; %" PRId64 " checked "
                      "against the one before: card's clock minus host's %.1f us at most (over %.3f ms), %.2f ppm over "
                      "all\n", __func__, device, ds.n_anchors, ds.max_dist_ms, ds.n_checked, ds.max_dev_us,
                      ds.max_dev_span_ms, ds.sum_span_ms > 0.0 ? 1000.0 * ds.sum_dev_us / ds.sum_span_ms : 0.0);
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        // stock llama.cpp captures from Volta on; this fork also on compute capability 6.1 (llama.cpp PR #27721)
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (cc < GGML_CUDA_CC_VOLTA && cc != GGML_CUDA_CC_DP4A) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// GGML_CUDA_KEEPALIVE_EAGER=3 (C866): the ops with sizes along the cache's length (its cells, or the QSA indexer's pools
// and picked pools, which follow from it), which the key leaves out; it keeps every other op whole, as at 1. These ops'
// kernels are picked by their types, head sizes and token counts, never by that length (the top-k mask, the indexer,
// the range and KQ masks, the fill: one kernel per type and head shape), or what the length picks is mixed in instead
// (the attention: ggml_cuda_flash_attn_ext_length_choice; the top-k: ggml_cuda_top_k_path_of)
static bool ggml_cuda_keepalive_depth_op(const ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_TOP_K:
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_RANGE_MASK:
        case GGML_OP_KQ_MASK:
        case GGML_OP_FILL:
            return true;
        default:
            return false;
    }
}

// which of those sizes run along the cache's length, a bit per dimension, of the node (slot 0) or of its source j (slot
// j + 1). By position, not by value: at the warm-up's 256 cells the length equals a 256-wide head, and its 64 pools the
// indexer's 64 heads
static uint32_t ggml_cuda_keepalive_depth_dims(const ggml_tensor * node, const int slot) {
    switch (node->op) {
        // K and V [D, n_kv, heads, seqs], mask [n_kv, tokens, 1, seqs], kv_rows [n_kv]
        case GGML_OP_FLASH_ATTN_EXT:
            return slot == 2 || slot == 3 ? 1u << 1 : slot == 4 || slot == 6 ? 1u << 0 : 0u;
        // the scores [pools, tokens] to the picked [k, tokens]; k is the pools, up to a cap
        case GGML_OP_TOP_K:
            return slot <= 1 ? 1u << 0 : 0u;
        // [n_kv, tokens]: keep [n_kv], top-k [k, tokens], score [pools, tokens], blocks [kpool, pools]
        case GGML_OP_TOP_K_MASK:
            return slot <= 3 ? 1u << 0 : slot == 4 ? 1u << 1 : 0u;
        // [pools, tokens]: k [dim, 1, n_kv] without rows, mask [pools, tokens], rows [pools]
        case GGML_OP_LIGHTNING_INDEXER:
            return slot == 0 || slot == 4 || slot == 5 ? 1u << 0 : slot == 2 && node->src[4] == nullptr ? 1u << 2 : 0u;
        // [n, tokens]
        case GGML_OP_RANGE_MASK:
            return slot == 0 ? 1u << 0 : 0u;
        // [n_kv, tokens, 1, streams]: cells [2, n_kv, streams]
        case GGML_OP_KQ_MASK:
            return slot == 0 ? 1u << 0 : slot == 1 ? 1u << 1 : 0u;
        // one kernel whatever its size
        case GGML_OP_FILL:
            return 0xfu;
        default:
            return 0u;
    }
}

// GGML_CUDA_KEEPALIVE_EAGER (C811): the shapes of an evaluation that runs kernel by kernel, as one number. The kernels
// it launches follow from its nodes' ops, types, shapes, strides and parameters (a kernel picked by a pointer's
// alignment alone is not covered: level 2 acts on every such evaluation).
// no_depth (GGML_CUDA_KEEPALIVE_EAGER=3, C866): in the ops of ggml_cuda_keepalive_depth_op each size along the cache's
// length is one mark, each packed stride another, the attention's n_kv_max (the cells a QSA layer keeps, which grows
// with the cache up to its cap) only whether it is set; then what the length picks on this device is mixed in. So a
// pass that differs from one the card ran only in its depth has the same key and keeps the card's block, while a pass
// at a depth where the attention or the top-k takes other kernels has a new one. The MTP draft's first one-token pass
// past the sparse attention's threshold (n_kv >= _MIN_RATIO x n_kv_max) is such a pass: the sparse kernels take it
// (R191: its first launch waited about 1 s on card 8 with no stop), while the draft's earlier one-token passes, at the
// warm-up's 256 cells, ran the dense ones. Every other op's sizes, and every token count, stay in the key as at 1.
// GGML_CUDA_KEEPALIVE_TRACE (C878, keepalive-trace.h): trace = true also records each field mixed, with what it is, in
// rec; trace = false is the key alone
template <bool trace>
static uint64_t ggml_cuda_keepalive_shapes_impl(const ggml_cgraph * cgraph, const int device, const bool no_depth,
                                                ggml_cuda_ka_trace_rec * rec) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t) cgraph->n_nodes;
    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 31;
    };
    // a field: mixed, and recorded when tracing
    auto put = [&mix, rec](const uint16_t code, const uint64_t v) {
        mix(v);
        if constexpr (trace) {
            rec->put(code, v);
        } else {
            GGML_UNUSED(code);
            GGML_UNUSED(rec);
        }
    };
    // a tensor of such an op: its sizes with those along the cache's length marked, its strides as packed or as they are
    auto mix_depth = [&put](const ggml_tensor * t, const uint32_t dims, const int slot) {
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            put(ggml_cuda_ka_field(GGML_CUDA_KA_F_NE, slot, d), (dims >> d) & 1 ? GGML_CUDA_KA_MARK_DEPTH : (uint64_t) t->ne[d]);
        }
        for (int d = 1; d < GGML_MAX_DIMS; d++) {
            put(ggml_cuda_ka_field(GGML_CUDA_KA_F_NB, slot, d),
                t->nb[d] == t->nb[d - 1]*(size_t) t->ne[d - 1] ? GGML_CUDA_KA_MARK_PACKED : (uint64_t) t->nb[d]);
        }
    };
    if constexpr (trace) {
        rec->n_nodes = cgraph->n_nodes;
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if constexpr (trace) {
            rec->begin_node(i);
        }
        put(ggml_cuda_ka_field(GGML_CUDA_KA_F_OP, 0, 0), (uint64_t) node->op | ((uint64_t) node->type << 16));
        if (no_depth && ggml_cuda_keepalive_depth_op(node->op)) {
            mix_depth(node, ggml_cuda_keepalive_depth_dims(node, 0), 0);
            for (int w = 0; w < (int) (GGML_MAX_OP_PARAMS / sizeof(int32_t)); w++) {
                const int32_t v = ggml_get_op_params_i32(node, w);
                put(ggml_cuda_ka_field(GGML_CUDA_KA_F_PARAM32, 0, w),
                    node->op == GGML_OP_FLASH_ATTN_EXT && w == 4 ? (uint64_t) (v > 0) : (uint64_t) (uint32_t) v);
            }
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * s = node->src[j];
                if (s == nullptr) {
                    continue;
                }
                put(ggml_cuda_ka_field(GGML_CUDA_KA_F_SRC, j + 1, 0), (uint64_t) (j + 1) | ((uint64_t) s->type << 16));
                mix_depth(s, ggml_cuda_keepalive_depth_dims(node, j + 1), j + 1);
            }
            if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                put(ggml_cuda_ka_field(GGML_CUDA_KA_F_FA, 0, 0),
                    GGML_CUDA_KA_MARK_FA ^ ggml_cuda_flash_attn_ext_length_choice(device, node));
            } else if (node->op == GGML_OP_TOP_K) {
                put(ggml_cuda_ka_field(GGML_CUDA_KA_F_TOPK, 0, 0),
                    GGML_CUDA_KA_MARK_TOPK ^ (uint64_t) ggml_cuda_top_k_path_of(device, node));
            }
            continue;
        }
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            put(ggml_cuda_ka_field(GGML_CUDA_KA_F_NE, 0, d), (uint64_t) node->ne[d]);
        }
        for (int d = 1; d < GGML_MAX_DIMS; d++) {
            put(ggml_cuda_ka_field(GGML_CUDA_KA_F_NB, 0, d), (uint64_t) node->nb[d]);
        }
        uint64_t p[GGML_MAX_OP_PARAMS / sizeof(uint64_t)];
        memcpy(p, node->op_params, sizeof(p));
        for (int w = 0; w < (int) (GGML_MAX_OP_PARAMS / sizeof(uint64_t)); w++) {
            put(ggml_cuda_ka_field(GGML_CUDA_KA_F_PARAM64, 0, w), p[w]);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = node->src[j];
            if (s == nullptr) {
                continue;
            }
            put(ggml_cuda_ka_field(GGML_CUDA_KA_F_SRC, j + 1, 0), (uint64_t) (j + 1) | ((uint64_t) s->type << 16));
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                put(ggml_cuda_ka_field(GGML_CUDA_KA_F_NE, j + 1, d), (uint64_t) s->ne[d]);
            }
            for (int d = 1; d < GGML_MAX_DIMS; d++) {
                put(ggml_cuda_ka_field(GGML_CUDA_KA_F_NB, j + 1, d), (uint64_t) s->nb[d]);
            }
        }
    }
    if constexpr (trace) {
        rec->end();
    }
    return h;
}

static uint64_t ggml_cuda_keepalive_shapes(const ggml_cgraph * cgraph, const int device = -1, const bool no_depth = false) {
    return ggml_cuda_keepalive_shapes_impl<false>(cgraph, device, no_depth, nullptr);
}

// GGML_CUDA_KEEPALIVE_TRACE's MiB of recorded fields a card, 0 off; read once
static int ggml_cuda_keepalive_trace_mib() {
    static const int mib = ggml_cuda_keepalive_parse_trace(getenv("GGML_CUDA_KEEPALIVE_TRACE"));
    return mib;
}

// GGML_CUDA_KEEPALIVE_TRACE (C878): the key's record on the card dev (physical), and a line when the key is new to it
static void ggml_cuda_keepalive_trace(const int dev, const int level, const uint64_t key, const ggml_cgraph * cgraph,
                                      ggml_cuda_ka_trace_rec && rec) {
    static std::mutex mutex;
    static ggml_cuda_ka_trace_card cards[GGML_CUDA_MAX_DEVICES];
    static bool announced = false;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (!announced) {
        announced = true;
        GGML_LOG_INFO("%s: GGML_CUDA_KEEPALIVE_TRACE: a line for each key new to a card at GGML_CUDA_KEEPALIVE_EAGER=%d, set "
                      "against the card's nearest earlier key; up to %d MiB of fields kept a card\n", __func__, level,
                      ggml_cuda_keepalive_trace_mib());
    }
    if (ggml_cuda_ka_trace_key_of(rec) != key) {
        GGML_LOG_WARN("%s: CUDA%d: the record of key 0x%016" PRIx64 " does not give the key: the trace misses a field\n",
                      __func__, dev, key);
    }
    const ggml_cuda_ka_trace_diff d = ggml_cuda_ka_trace_add(cards[dev], key, std::move(rec),
                                                             (size_t) ggml_cuda_keepalive_trace_mib() << 20);
    if (!d.fresh) {
        return;
    }
    auto describe = [cgraph](const int32_t i) -> std::string {
        if (i < 0 || i >= cgraph->n_nodes) {
            return "node ?";
        }
        const ggml_tensor * t = cgraph->nodes[i];
        char buf[256];
        snprintf(buf, sizeof(buf), "node %d '%s' (%s %s [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "])", i, t->name,
                 ggml_op_desc(t), ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
        return buf;
    };
    GGML_LOG_INFO("%s: CUDA%d: %s\n", __func__, dev, ggml_cuda_ka_trace_line(d, level, describe).c_str());
}

#ifdef USE_CUDA_GRAPH
// GGML_CUDA_GRAPHS_PATCH: whether this evaluation's profiling leaves the captures as the loop makes them (none, or only
// the events around the whole evaluation)
static bool ggml_cuda_graphs_patch_profile_ok() {
    const ggml_cuda_profile_state * prof = ggml_cuda_profile();
    return prof == nullptr || prof->mode == GGML_CUDA_PROFILE_MODE_GRAPH;
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    // a guard (ggml_backend_cuda_event_wait) holds only for the input copies made right after it
    cuda_ctx->hop_guard = nullptr;

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_moe_persistent_begin_graph(*cuda_ctx);

    ggml_cuda_profile_host_state * prof_host = ggml_cuda_profile_host();
    if (prof_host) {
        ggml_cuda_profile_host_enter(prof_host, cuda_ctx);
    }

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    bool patch_mode                 = false; // GGML_CUDA_GRAPHS_PATCH: this capture records its groups (C779)
    bool patched                    = false; // GGML_CUDA_GRAPHS_PATCH: the executables were patched and replay
    const void * graph_key = nullptr;

    // GGML_CUDA_PROFILE_MODE other than group: sample mode's phase of this evaluation
    ggml_cuda_profile_state * prof = ggml_cuda_profile();
    const bool prof_light = ggml_cuda_profile_light(prof);
    int prof_phase = 0;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (prof_light && prof->mode == GGML_CUDA_PROFILE_MODE_SAMPLE) {
        // the phase's own executables become graph->instances for this evaluation
        prof_phase = ggml_cuda_profile_next_phase(prof, cuda_ctx, graph_key);
        graph->profile_phases.select(graph->instances, prof_phase, prof->sample_n);
    }
    // the persistent MoE kernel's check mode reads its counts on the host after every evaluation
    if (graph->is_enabled() && !ggml_cuda_moe_persistent_check_mode()) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (ggml_cuda_graphs_force() && ggml_cuda_graph_force_capture(cuda_ctx, cgraph)) {
                const ggml_cuda_graph_force_plan plan = ggml_cuda_graph_force_next(cuda_ctx->graphs_force_warm,
                    graph->warmup_complete, graph->capture_gen, properties_changed, graph->instances.empty(),
                    [graph](uint64_t gen) { return graph->profile_phases.stale(gen); });
                use_cuda_graph             = plan.use_graph;
                cuda_graph_update_required = plan.capture;
                // GGML_CUDA_GRAPHS_PATCH (C779): a capture of a few changed nodes becomes a patch and a replay; a full
                // capture records its groups for the next one. Not while a profile adds events inside the captures
                patch_mode = use_cuda_graph && cuda_graph_update_required && ggml_cuda_graphs_patch() &&
                             ggml_cuda_graphs_patch_profile_ok();
            } else if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    graph->capture_gen++;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    // sample mode: a phase's set captured before the latest warm-up has stale pointers
                    cuda_graph_update_required = graph->instances.empty() || graph->profile_phases.stale(graph->capture_gen);
                }
            }
        }
    }
    if (ggml_cuda_graphs_patch()) {
        if (!use_cuda_graph) {
            // an eager evaluation records its properties but leaves the executables as they were
            graph->patch_ready = false;
        } else if (patch_mode) {
            int n_groups = 0, n_nodes = 0, n_cuda = 0, n_kept = 0;
            const int reason = ggml_cuda_graph_patch(cuda_ctx, cgraph, graph, n_groups, n_nodes, n_cuda, n_kept);
            if (reason == GGML_CUDA_GRAPH_PATCH_NONE) {
                cuda_graph_update_required = false; // the executables replay
                patched                    = true;
                patch_mode = false;
            }
            ggml_cuda_graphs_patch_count(reason, n_groups, n_nodes, n_cuda, n_kept);
        }
    }
#else
    if (prof_light) {
        prof_phase = ggml_cuda_profile_next_phase(prof, cuda_ctx, graph_key);
    }
#endif // USE_CUDA_GRAPH

    // GGML_CUDA_KEEPALIVE_EAGER (C811): an evaluation that runs kernel by kernel may launch a kernel for the first time
    // on the card, and under lazy module loading that launch waits for the card's running block (FN85: up to
    // GGML_CUDA_KEEPALIVE_MS). The block is ended first, as before a capture, and its next start follows this work
    if (!use_cuda_graph) {
        const int ka_level = ggml_cuda_keepalive_eager_level();
        if (ka_level >= 0) {
            uint64_t shapes = 0;
            if (ka_level >= 1) {
                // a graph reused as it was (the same uid, unique to each graph built) has the shapes it had: a small
                // cache per thread, by backend and graph; a slot two graphs share only costs a recount. At 3 (C866) the
                // key leaves the cache's length out
                struct ka_slot {
                    uint64_t uid    = 0;
                    uint64_t shapes = 0;
                };
                static thread_local ka_slot ka_cache[256];
                const uintptr_t k = (uintptr_t) cuda_ctx * 0x9e3779b97f4a7c15ull ^
                                    (uintptr_t) (cgraph->n_nodes > 0 ? cgraph->nodes[0] : nullptr);
                ka_slot & slot = ka_cache[(k ^ (k >> 17) ^ (k >> 33)) & 255];
                if (cgraph->uid != 0 && cgraph->uid == slot.uid) {
                    shapes = slot.shapes;
                } else if (ggml_cuda_keepalive_trace_mib() > 0) {
                    // GGML_CUDA_KEEPALIVE_TRACE (C878): the same key, its fields recorded, and a line if it is new to the card
                    ggml_cuda_ka_trace_rec rec;
                    shapes      = ggml_cuda_keepalive_shapes_impl<true>(cgraph, ka_level == 3 ? cuda_ctx->device : -1,
                                                                        ka_level == 3, &rec);
                    slot.uid    = cgraph->uid;
                    slot.shapes = shapes;
                    ggml_cuda_keepalive_trace(ggml_cuda_get_physical_device(cuda_ctx->device), ka_level, shapes, cgraph,
                                              std::move(rec));
                } else {
                    shapes      = ka_level == 3 ? ggml_cuda_keepalive_shapes(cgraph, cuda_ctx->device, true) :
                                                      ggml_cuda_keepalive_shapes(cgraph);
                    slot.uid    = cgraph->uid;
                    slot.shapes = shapes;
                }
            }
            ggml_cuda_keepalive_eager_begin(ggml_cuda_get_physical_device(cuda_ctx->device), shapes);
        }
    }

    // the light modes' start event goes before any capture begins, so it is never a node of a graph
    ggml_cuda_profile_graph * prof_light_graph = prof_light ? ggml_cuda_profile_light_begin(prof, cuda_ctx, graph_key, prof_phase) : nullptr;
    const char * prof_how = !use_cuda_graph ? "eager" : cuda_graph_update_required ? "capture" : patched ? "patch" : "replay";

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        // GGML_CUDA_KEEPALIVE: the card's block is not running while a capture begins
        ggml_cuda_keepalive_graph_begin(ggml_cuda_get_physical_device(cuda_ctx->device), true);
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key, prof_light_graph, prof_phase,
                                         patch_mode && use_cuda_graph && cuda_graph_update_required);

#ifdef USE_CUDA_GRAPH
    if (use_cuda_graph && cuda_graph_update_required) {
        graph->profile_phases.captured(graph->capture_gen);
    }
#endif // USE_CUDA_GRAPH

    if (prof_light_graph) {
        ggml_cuda_profile_light_end(prof, cuda_ctx, prof_light_graph, prof_how);
    }

    if (prof_host) {
        ggml_cuda_profile_host_exit(prof_host, cuda_ctx);
    }

    // GGML_CUDA_KEEPALIVE: a beat for the card's block, started if it is not running (after this work, when
    // GGML_CUDA_KEEPALIVE_EAGER holds the start)
    ggml_cuda_keepalive_graph_end_after(ggml_cuda_get_physical_device(cuda_ctx->device), (void *) cuda_ctx->stream());

    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
        // the scheduler waits so before writing an input copy (ggml_backend_sched_copy_input): a staged hop on a copy
        // stream (GGML_CUDA_HOP_STREAM) waits on the same event
        cuda_ctx->hop_guard = (cudaEvent_t)event->context;
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);

        // the concurrent-stream reordering can move the matmuls past the end of the scratch lifetime
        if (!enable_graph_optimization) {
            ggml_cuda_convert_add_scratch(cgraph, params);
        }

    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    ggml_cuda_keepalive_quiesce();
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    ggml_cuda_keepalive_quiesce();
    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

// params "priority=high": the backend's streams get the device's greatest priority, so that its kernels are scheduled
// ahead of those of default-priority streams (the device's lowest) whenever both have work pending
static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_backend_t backend = ggml_backend_cuda_init(ctx->device);
    if (backend != nullptr && params != nullptr && strstr(params, "priority=high") != nullptr) {
        int least    = 0;
        int greatest = 0;
        ggml_cuda_set_device(ctx->device);
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        ((ggml_backend_cuda_context *) backend->context)->stream_priority = greatest;
    }
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                // the BF16 result paths are not tested on AMD and Moore Threads GPUs
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                // the BF16 result paths are not tested on NVIDIA GPUs below compute capability 8.0
                if (op->type == GGML_TYPE_BF16 && GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE) {
                    return false;
                }
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) &&
                    (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                    ggml_cuda_should_use_mmvf(a, b->type, op->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_N2P:
                    case GGML_TYPE_N3P:
                    case GGML_TYPE_N2P_128:
                    case GGML_TYPE_N3P_128:
                    case GGML_TYPE_Q4_1_64:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_N2P:
                    case GGML_TYPE_N3P:
                    case GGML_TYPE_N2P_128:
                    case GGML_TYPE_N3P_128:
                    case GGML_TYPE_Q4_1_64:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                               op->type == GGML_TYPE_I32) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                // the card hops' 4-bit non-linear and 6-bit casts back to F32 (LLAMA_HOP_CAST=iq4_nl, q6_K)
                if (src0_type == GGML_TYPE_IQ4_NL && src1_type == GGML_TYPE_F32) {
                    return ggml_cuda_cpy_hop_types_enabled();
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q6_K) {
                    return ggml_cuda_cpy_hop_types_enabled();
                }
                if (src0_type == GGML_TYPE_Q6_K && src1_type == GGML_TYPE_F32) {
                    return ggml_cuda_cpy_hop_types_enabled();
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_GDN_CONV:
            return ggml_cuda_gdn_conv_supported(op);
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_MOE_TAIL:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) && op->src[1]->type == GGML_TYPE_I32 &&
                op->src[1]->nb[0] == sizeof(int32_t);
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_KQ_MASK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32 &&
                op->src[0]->nb[1] % 8 == 0 && op->src[0]->nb[2] % 8 == 0 && (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
        case GGML_OP_RANGE_MASK:
            return op->src[0]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[0]) && ggml_nrows(op) <= 65535 &&
                (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_FILL:
            // BF16 is needed by the generic reduction of BF16 partial sums in the meta backend (the NCCL path takes F32 only)
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16;
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

// true if the work recorded before the event has completed, without waiting (ggml_backend_event_query)
static bool ggml_backend_cuda_event_query(ggml_backend_event_t event) {
    const cudaError_t err = cudaEventQuery((cudaEvent_t)event->context);
    if (err == cudaErrorNotReady) {
        // not an error: clear it so that the next error check does not report it
        (void) cudaGetLastError();
        return false;
    }
    CUDA_CHECK(err);
    return true;
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
        // the Pascal single-token kernels (mmvq-pascal.cu) run on some device
        for (int id = 0; id < info.device_count; ++id) {
            if (ggml_cuda_mmvq_pascal_active(info.devices[id].cc)) {
                features.push_back({ "MMVQ_PASCAL", "1"});
                break;
            }
        }
        // the Pascal BF16 matrix-vector kernels (mmvf-pascal.cu) run on some device
        for (int id = 0; id < info.device_count; ++id) {
            if (ggml_cuda_mmvf_pascal_active(info.devices[id].cc)) {
                features.push_back({ "MMVF_PASCAL", "1"});
                break;
            }
        }
        // every device is of compute capability 6.1 (the 5-SM P106-090 rigs this fork targets): llama.cpp then defaults
        // its settings for those rigs (the input layer on the first card, packed input uploads)
        bool all_cc61 = info.device_count > 0;
        for (int id = 0; id < info.device_count; ++id) {
            all_cc61 = all_cc61 && GGML_CUDA_CC_IS_NVIDIA(info.devices[id].cc) && info.devices[id].cc == GGML_CUDA_CC_DP4A;
        }
        if (all_cc61) {
            features.push_back({ "COMPUTE_6_1", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor_async") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor_async;
    }
    if (strcmp(name, "ggml_backend_comm_wait") == 0) {
        return (void *)ggml_backend_cuda_comm_wait;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_event_query") == 0) {
        return (void *)ggml_backend_cuda_event_query;
    }
    if (strcmp(name, "ggml_backend_cuda_keepalive_kick") == 0) {
        return (void *)ggml_backend_cuda_keepalive_kick;
    }
    if (strcmp(name, "ggml_backend_cuda_keepalive_counts") == 0) {
        return (void *)ggml_backend_cuda_keepalive_counts;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
