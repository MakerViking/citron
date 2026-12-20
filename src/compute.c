#include "compute.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_TIMESTAMPS 8192
#define EXTRA_COMMANDS 40

typedef struct { uint64_t device; uint32_t bytes, host; } TransferSpan;

/* One host-visible storage arena. The caller owns offsets (in 32-bit words)
 * and records its dispatch sequence once, then updates inputs and replays it. */
struct Compute {
    int owns_device, profile_mode, recording_mode, wave32, cooperative, edge, edge_open;
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDevice gpu;
    uint32_t bytes, mapped_bytes, family;
    VkBuffer local_buffer, workspace;
    VkDeviceMemory workspace_memory;
    uint32_t workspace_bytes;
    int owns_workspace, borrows_local;
    uint32_t private_mask, shared_mask;
    VkDeviceMemory local_memory;
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    TransferSpan *spans;
    uint32_t span_count, host_table_bytes, host_table_offset, bindings;
    int invalid_transfer;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipelines[256];
    uint32_t pipeline_count;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkCommandPool commands;
    VkCommandBuffer cmd, decode_cmd, prompt_cmd, extra[EXTRA_COMMANDS];
    VkQueryPool timers, host_timers;
    VkFence fence;
    uint32_t trace_id;
    float timestamp_ns;
    uint32_t timed_dispatches;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
};

/* CITRON_PROFILE_HOST=PATH: a host/device timeline for the host-gap study.
 * Every command buffer gets one timestamp pair in its own query slots (first
 * command to last), every chained submission logs host CLOCK_MONOTONIC marks
 * around its submits, host work and wait, and the Ruby side adds its own marks
 * (citron_trace_mark). Device ticks map to host time through
 * VK_KHR_calibrated_timestamps, sampled after each wait, on the first device
 * that offers the CLOCK_MONOTONIC domain. The text log is written at exit and
 * stops growing at TRACE_LOG_MAX entries (256 MiB). Off by default; nothing
 * below runs without the variable. */
#define TRACE_SLOTS (2 * (2 + EXTRA_COMMANDS))
#define TRACE_LOG_MAX ((size_t)1 << 25)
static struct {
    int on, truncated;
    char path[512];
    double *log;
    size_t used, capacity;
    uint32_t contexts;
    PFN_vkGetCalibratedTimestampsKHR calibrate;
    VkDevice calibrated_device;
} trace;

static double trace_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

static void trace_dump(void) {
    if (!trace.log) return;
    FILE *f = fopen(trace.path, "w");
    if (!f) return;
    for (size_t i = 0; i < trace.used;) {
        int kind = (int)trace.log[i];
        if (kind == 1) {
            fprintf(f, "M %d %.0f\n", (int)trace.log[i+1], trace.log[i+2]);
            i += 3;
        } else {
            uint32_t n = (uint32_t)trace.log[i+1];
            fprintf(f, "%s %u", kind == 3 ? "F" : "S", n);
            for (int k = 0; k < 7; ++k) fprintf(f, " %.0f", trace.log[i+2+k]);
            for (uint32_t b = 0; b < n; ++b) {
                const double *x = trace.log + i + 9 + 4*b;
                fprintf(f, " %d:%d:%.0f:%.0f", (int)x[0], (int)x[1], x[2], x[3]);
            }
            fputc('\n', f);
            i += 9 + 4*n;
        }
    }
    fclose(f);
    if (trace.truncated) fprintf(stderr, "citron: host trace stopped at %zu entries\n", trace.used);
}

static int trace_reserve(size_t n) {
    if (trace.used + n <= trace.capacity) return 1;
    if (trace.used + n > TRACE_LOG_MAX) { trace.truncated = 1; return 0; }
    size_t capacity = trace.capacity ? 2*trace.capacity : 1 << 20;
    while (capacity < trace.used + n) capacity *= 2;
    double *log = realloc(trace.log, capacity * sizeof(double));
    if (!log) return 0;
    trace.log = log;
    trace.capacity = capacity;
    return 1;
}

static void trace_init(void) {
    static int done;
    if (done) return;
    done = 1;
    const char *path = getenv("CITRON_PROFILE_HOST");
    if (!path || !path[0] || strlen(path) >= sizeof(trace.path)) return;
    strcpy(trace.path, path);
    trace.on = 1;
    atexit(trace_dump);
}

void citron_trace_mark(int id) {
    if (!trace.on || !trace_reserve(3)) return;
    double *x = trace.log + trace.used;
    x[0] = 1; x[1] = id; x[2] = trace_now();
    trace.used += 3;
}

int citron_trace_enabled(void) { trace_init(); return trace.on; }

static void trace_stamp_begin(Compute *c) {
    if (!c->host_timers) return;
    uint32_t slot = 2u * (uint32_t)c->recording_mode;
    vkCmdResetQueryPool(c->cmd, c->host_timers, slot, 2);
    vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->host_timers, slot);
}

static void trace_stamp_end(Compute *c) {
    if (c->host_timers)
        vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->host_timers, 2u*(uint32_t)c->recording_mode + 1);
}

/* marks: entry, first submit, stage 0, second submit, stage 1, wait.
 * kind 2: a submission the host waited for; kind 3: one queued behind it
 * without a wait (logged at the next wait, once its timestamps exist). */
static void trace_record(Compute **items, const uint32_t *modes, uint32_t total, const double marks[6], int kind) {
    if (!trace.on || !trace_reserve(9 + 4*(size_t)total)) return;
    Compute *c = items[0];
    uint64_t stamps[2], deviation = 0;
    double offset = 0, period = c->timestamp_ns;
    int calibrated = 0;
    if (trace.calibrate && c->device == trace.calibrated_device) {
        VkCalibratedTimestampInfoKHR info[2] = {
            {.sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, .timeDomain = VK_TIME_DOMAIN_DEVICE_KHR},
            {.sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, .timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR}};
        if (trace.calibrate(c->device, 2, info, stamps, &deviation) == VK_SUCCESS) {
            offset = (double)stamps[1] - stamps[0] * period;
            calibrated = 1;
        }
    }
    double *x = trace.log + trace.used;
    x[0] = kind; x[1] = total;
    memcpy(x+2, marks, 6*sizeof(double));
    for (uint32_t b = 0; b < total; ++b) {
        Compute *g = items[b];
        uint32_t mode = modes[b];
        uint64_t ticks[2] = {0, 0};
        double *y = x + 9 + 4*b;
        y[0] = g->trace_id; y[1] = mode; y[2] = y[3] = 0;
        if (calibrated && g->host_timers && g->device == c->device &&
            vkGetQueryPoolResults(g->device, g->host_timers, 2*mode, 2, sizeof(ticks), ticks, sizeof(*ticks),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            y[2] = offset + ticks[0] * period;
            y[3] = offset + ticks[1] * period;
        }
    }
    x[8] = trace_now();
    trace.used += 9 + 4*(size_t)total;
}

#define TRACE_FOLLOW 64
static struct { Compute *items[TRACE_FOLLOW]; uint32_t modes[TRACE_FOLLOW], total; double marks[6]; } trace_follow[4];
static uint32_t trace_follows;

// A submission nobody waited for yet; logged after the next wait.
static void trace_queued(Compute **groups, uint32_t count, uint32_t mode, double entry, double submitted) {
    if (!trace.on || trace_follows == 4 || count > TRACE_FOLLOW) return;
    __typeof__(trace_follow[0]) *f = &trace_follow[trace_follows++];
    for (uint32_t i = 0; i < count; ++i) { f->items[i] = groups[i]; f->modes[i] = mode; }
    f->total = count;
    f->marks[0] = entry;
    for (int k = 1; k < 6; ++k) f->marks[k] = submitted;
}

// A freed context must not stay in a queued record (a failed wait skips the flush).
static void trace_forget(Compute *c) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < trace_follows; ++i) {
        int uses = 0;
        for (uint32_t b = 0; b < trace_follow[i].total; ++b) uses |= trace_follow[i].items[b] == c;
        if (!uses) trace_follow[kept++] = trace_follow[i];
    }
    trace_follows = kept;
}

static void trace_sequence(Compute **groups, const uint32_t *ctx_modes, uint32_t total, const double marks[6]) {
    if (!trace.on) return;
    Compute *items[total];
    uint32_t modes[total];
    for (uint32_t b = 0; b < total; ++b) { items[b] = groups[ctx_modes[2*b]]; modes[b] = ctx_modes[2*b+1]; }
    trace_record(items, modes, total, marks, 2);
    for (uint32_t i = 0; i < trace_follows; ++i)
        trace_record(trace_follow[i].items, trace_follow[i].modes, trace_follow[i].total, trace_follow[i].marks, 3);
    trace_follows = 0;
}

// The extension and a CLOCK_MONOTONIC host domain, on the first device only.
static int trace_calibration_supported(VkInstance instance, VkPhysicalDevice gpu) {
    if (trace.calibrate) return 0;
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, NULL);
    VkExtensionProperties *ext = calloc(n ? n : 1, sizeof(*ext));
    if (!ext) return 0;
    vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, ext);
    int found = 0;
    for (uint32_t i = 0; i < n; ++i)
        if (!strcmp(ext[i].extensionName, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) found = 1;
    free(ext);
    if (!found) return 0;
    PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR domains = (PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR)
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR");
    if (!domains || domains(gpu, &n, NULL) != VK_SUCCESS || !n) return 0;
    VkTimeDomainKHR *list = calloc(n, sizeof(*list));
    if (!list) return 0;
    found = 0;
    if (domains(gpu, &n, list) == VK_SUCCESS)
        for (uint32_t i = 0; i < n; ++i) found |= list[i] == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
    free(list);
    return found;
}

void citron_free(Compute *c) {
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        trace_forget(c);
        vkDestroyQueryPool(c->device, c->timers, NULL);
        vkDestroyQueryPool(c->device, c->host_timers, NULL);
        vkDestroyFence(c->device, c->fence, NULL);
        vkDestroyCommandPool(c->device, c->commands, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        for (uint32_t i = 0; i < c->pipeline_count; ++i)
            vkDestroyPipeline(c->device, c->pipelines[i], NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        if (c->mapped) vkUnmapMemory(c->device, c->memory);
        if (c->owns_workspace) {
            vkDestroyBuffer(c->device, c->workspace, NULL);
            vkFreeMemory(c->device, c->workspace_memory, NULL);
        }
        if (!c->borrows_local) vkDestroyBuffer(c->device, c->local_buffer, NULL);
        vkFreeMemory(c->device, c->local_memory, NULL);
        vkDestroyBuffer(c->device, c->buffer, NULL);
        vkFreeMemory(c->device, c->memory, NULL);
        if (c->owns_device) {
            if (c->device == trace.calibrated_device) {
                trace.calibrate = NULL;
                trace.calibrated_device = VK_NULL_HANDLE;
            }
            vkDestroyDevice(c->device, NULL);
        }
    }
    if (c->owns_device && c->instance) vkDestroyInstance(c->instance, NULL);
    free(c->spans);
    free(c);
}

void citron_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask) {
    c->private_mask = private_mask;
    c->shared_mask = shared_mask;
}

/* A SPIR-V module declares every capability (OpCapability, opcode 17) before
 * any other instruction. Refuse cooperative-matrix modules (capability 6022)
 * on devices without matrix cores, such as RDNA2, instead of handing the
 * driver an invalid module. */
static int uses_cooperative_matrix(const uint32_t *code, size_t length) {
    size_t words = length / 4;
    for (size_t i = 5; i + 1 < words && (code[i] & 0xffff) == 17 && code[i] >> 16; i += code[i] >> 16)
        if (code[i+1] == 6022) return 1;
    return 0;
}

static int add_pipeline(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values, int wave32) {
    if (c->pipeline_count == sizeof(c->pipelines)/sizeof(c->pipelines[0]) || count > 2) return VK_ERROR_TOO_MANY_OBJECTS;
    if (!c->cooperative && uses_cooperative_matrix(code, length)) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkSpecializationMapEntry entries[4] = {{0,0,4},{1,4,4}};
    uint32_t data[4] = {0};
    if (count) memcpy(data, values, count*sizeof(*data));
    if (c->workspace_bytes) {
        entries[count] = (VkSpecializationMapEntry){2, count*4, 4};
        data[count++] = c->private_mask;
        entries[count] = (VkSpecializationMapEntry){3, count*4, 4};
        data[count++] = c->shared_mask;
    }
    VkSpecializationInfo spec = {count, entries, count*4, data};
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = length, .pCode = code};
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(c->device, &sm, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32};
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = c->layout, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = wave32 && c->wave32 ? &wave : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main", .pSpecializationInfo = count ? &spec : NULL}};
    rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, &c->pipelines[c->pipeline_count]);
    vkDestroyShaderModule(c->device, shader, NULL);
    if (rc == VK_SUCCESS) ++c->pipeline_count;
    return rc;
}

int citron_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 0);
}

int citron_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 1);
}

int citron_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave) {
    uint32_t size = c->wave32 ? 32 : 64;
    return add_pipeline(c, code, length, single_wave ? 1 : 0, &size, 1);
}

int citron_add_kernel(Compute *c, const uint32_t *code, size_t length) {
    return citron_add_variant(c, code, length, 0, NULL);
}

#define CHECK(call) do { rc = (call); if (rc != VK_SUCCESS) goto fail; } while (0)
// CPU-written arenas and readback spans live in system memory: the arena is
// copied to device memory by citron_upload, so staging it in VRAM would hold a
// second copy there while it loads, and the CPU writes cached memory faster.
static VkResult create_mapped_buffer(Compute *c,uint32_t bytes) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i=mem.memoryTypeCount;
    int best=-1;
    for (uint32_t j=0;j<mem.memoryTypeCount;j++) {
        VkMemoryPropertyFlags properties=mem.memoryTypes[j].propertyFlags;
        if (!(req.memoryTypeBits & (1u<<j)) || (properties & flags)!=flags) continue;
        int local=(properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0;
        int cached=(properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)!=0;
        int score=2*cached + !local;
        if (score>best) { i=j; best=score; }
    }
    if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->memory));
    CHECK(vkBindBufferMemory(c->device, c->buffer, c->memory, 0));
    c->mapped_bytes = bytes;
    CHECK(vkMapMemory(c->device, c->memory, 0, bytes, 0, &c->mapped));
    return VK_SUCCESS;
fail:
    return rc;
}

/* Upstream's matrix kernels are written for the RDNA3 fragment layout (RDNA4
 * lays fragments out differently, #5). Product names identify RDNA3 under any
 * driver; RADV also names the chip (NAVI3x, or GFX11xx for integrated GPUs). */
static int rdna3(const VkPhysicalDeviceProperties *props) {
    static const char *const names[] = {"RX 7", "PRO W7", "NAVI3", "GFX11"};
    if (props->vendorID != 0x1002) return 0;
    for (size_t i = 0; i < sizeof(names)/sizeof(*names); ++i)
        if (strstr(props->deviceName, names[i])) return 1;
    return 0;
}

/* Upstream selects only RDNA3. This fork also runs on RDNA2 without matrix
 * cores, so prefer an RX 7900 XTX, then another discrete RDNA3 Radeon, then
 * any discrete AMD GPU (e.g. an RX 6900 XT). The default never picks an
 * integrated GPU, which often drives the display at index 0. An explicit
 * index must name an AMD GPU. */
static int device_rank(const VkPhysicalDeviceProperties *props) {
    if (props->vendorID != 0x1002) return 0;
    if (props->deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 1;
    if (strstr(props->deviceName, "7900 XTX")) return 4;
    return rdna3(props) ? 3 : 2;
}

static VkResult select_gpu(VkInstance instance, int index, VkPhysicalDevice *gpu,
                           VkPhysicalDeviceProperties *props, char *error) {
    VkResult rc;
    int best = 0;
    do {
        uint32_t count = 0;
        rc = vkEnumeratePhysicalDevices(instance, &count, NULL);
        if (rc != VK_SUCCESS) return rc;
        if (!count) break;
        VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
        if (!devices) return VK_ERROR_OUT_OF_HOST_MEMORY;
        rc = vkEnumeratePhysicalDevices(instance, &count, devices);
        if (rc == VK_SUCCESS) {
            for (uint32_t i = 0; i < count; ++i) {
                if (index >= 0 && i != (uint32_t)index) continue;
                VkPhysicalDeviceProperties p;
                vkGetPhysicalDeviceProperties(devices[i], &p);
                int rank = device_rank(&p);
                if (index >= 0 && rank == 0) {
                    snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                             "Vulkan GPU %d is %s. Citron requires an AMD Radeon GPU.", index, p.deviceName);
                }
                if (index >= 0 ? rank > 0 : rank >= 2 && rank > best) {
                    best = rank;
                    *gpu = devices[i];
                    *props = p;
                }
            }
        }
        free(devices);
    } while (rc == VK_INCOMPLETE);
    if (rc != VK_SUCCESS) return rc;
    if (best) return VK_SUCCESS;
    if (!error[0]) {
        if (index >= 0)
            snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128, "Vulkan GPU index %d was not found", index);
        else
            strcpy(error, "No discrete AMD Radeon GPU is visible to Vulkan");
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

/* Matrix cores: VK_KHR_cooperative_matrix plus the FP16 arithmetic and 16-bit
 * storage its kernels use. The probe and device creation must agree, or the
 * schedule builder would pick kernels the device then refuses. */
static int cooperative_supported(VkPhysicalDevice gpu) {
    uint32_t n = 0;
    int has_extension = 0;
    vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, NULL);
    VkExtensionProperties *ext = calloc(n ? n : 1, sizeof(*ext));
    if (ext && vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, ext) == VK_SUCCESS)
        for (uint32_t i = 0; i < n; ++i)
            if (!strcmp(ext[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_extension = 1;
    free(ext);
    if (!has_extension) return 0;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &matrix};
    VkPhysicalDeviceVulkan11Features v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12};
    VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11};
    vkGetPhysicalDeviceFeatures2(gpu, &features);
    return matrix.cooperativeMatrix && v12.shaderFloat16 && v11.storageBuffer16BitAccess;
}

/* Report what the schedule builder needs before any arena exists: whether the
 * GPU has matrix cores (VK_KHR_cooperative_matrix) and how much VRAM it has
 * and can still use (VK_EXT_memory_budget). */
int citron_probe(int gpu_index, CitronProbe *out, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128]) {
    device_error[0] = 0;
    memset(out, 0, sizeof(*out));
    VkInstance instance;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkResult rc = vkCreateInstance(&ii, NULL, &instance);
    if (rc != VK_SUCCESS) return rc;
    VkPhysicalDevice gpu;
    VkPhysicalDeviceProperties props;
    rc = select_gpu(instance, gpu_index, &gpu, &props, device_error);
    if (rc == VK_SUCCESS) {
        memcpy(out->name, props.deviceName, sizeof(out->name));
        out->device_id = props.deviceID;
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, NULL);
        VkExtensionProperties *ext = calloc(n ? n : 1, sizeof(*ext));
        int has_budget = 0;
        if (ext && vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, ext) == VK_SUCCESS)
            for (uint32_t i = 0; i < n; ++i)
                if (!strcmp(ext[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) has_budget = 1;
        free(ext);
        out->cooperative = cooperative_supported(gpu);
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mem = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
            .pNext = has_budget ? &budget : NULL};
        vkGetPhysicalDeviceMemoryProperties2(gpu, &mem);
        for (uint32_t h = 0; h < mem.memoryProperties.memoryHeapCount; ++h) {
            if (!(mem.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            VkDeviceSize size = mem.memoryProperties.memoryHeaps[h].size;
            if (size <= out->vram_bytes) continue;
            out->vram_bytes = size;
            out->vram_budget = has_budget ? budget.heapBudget[h] : size;
            out->vram_usage = has_budget ? budget.heapUsage[h] : 0;
        }
    }
    vkDestroyInstance(instance, NULL);
    return rc;
}

int citron_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes) {
    device_error[0] = 0;
    Compute *c = calloc(1, sizeof(*c));
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult rc;
    VkPhysicalDevice gpu;
    uint32_t family = 0;
    int timestamps = 0;
    VkPhysicalDeviceProperties props;
    c->bytes = bytes;
    c->workspace_bytes = workspace_bytes;
    c->host_table_bytes = host_table_bytes;
    if (parent) {
        c->gpu = gpu = parent->gpu;
        c->device = parent->device;
        c->wave32 = parent->wave32;
        c->cooperative = parent->cooperative;
        c->queue = parent->queue;
        family = parent->family;
        timestamps = parent->timestamp_ns > 0;
        vkGetPhysicalDeviceProperties(gpu, &props);
        memcpy(c->name, parent->name, sizeof(c->name));
    } else {
        c->owns_device = 1;
        VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        CHECK(vkCreateInstance(&instance, NULL, &c->instance));
        CHECK(select_gpu(c->instance, gpu_index, &gpu, &props, device_error));
        c->gpu = gpu;
        uint32_t n = 0;
        memcpy(c->name, props.deviceName, sizeof(c->name));
        if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
        VkQueueFamilyProperties *families = calloc(n, sizeof(*families));
        if (!families) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        timestamps = family < n && families[family].timestampValidBits == 64;
        free(families);
        if (family == n) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        float priority = 1;
        VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
        VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (!v13.shaderIntegerDotProduct) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        VkPhysicalDeviceSubgroupSizeControlProperties subgroup = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
        vkGetPhysicalDeviceProperties2(gpu, &props2);
        c->wave32 = v13.subgroupSizeControl && subgroup.minSubgroupSize <= 32 && subgroup.maxSubgroupSize >= 32 &&
                    (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        v13 = (VkPhysicalDeviceVulkan13Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .shaderIntegerDotProduct = VK_TRUE, .subgroupSizeControl = c->wave32};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &matrix};
        VkPhysicalDeviceVulkan11Features v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12};
        features.pNext = &v11;
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (workspace_bytes && !v12.shaderStorageBufferArrayNonUniformIndexing) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        int cooperative = cooperative_supported(gpu);
        c->cooperative = cooperative;
        matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        /* RDNA2 kernels use packed FP16 and 8/16-bit storage without matrix cores. */
        v12 = (VkPhysicalDeviceVulkan12Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .shaderFloat16 = v12.shaderFloat16, .shaderInt8 = v12.shaderInt8,
            .storageBuffer8BitAccess = v12.storageBuffer8BitAccess,
            .shaderStorageBufferArrayNonUniformIndexing = workspace_bytes != 0,
            /* Shaders on the Vulkan memory model use Device scope (atomics,
             * barriers), which needs vulkanMemoryModelDeviceScope as well. */
            .vulkanMemoryModel = v12.vulkanMemoryModel,
            .vulkanMemoryModelDeviceScope = v12.vulkanMemoryModelDeviceScope, .pNext = &matrix};
        v11 = (VkPhysicalDeviceVulkan11Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = v11.storageBuffer16BitAccess, .pNext = &v12};
        if (!cooperative) v12.pNext = NULL;
        v13.pNext = &v11;
        const char *extensions[2];
        uint32_t extension_count = 0;
        if (cooperative) extensions[extension_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
        int calibrate = citron_trace_enabled() && timestamps && trace_calibration_supported(c->instance, gpu);
        if (calibrate) extensions[extension_count++] = VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
        VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .pNext = &v13,
            .enabledExtensionCount = extension_count, .ppEnabledExtensionNames = extensions};
        CHECK(vkCreateDevice(gpu, &di, NULL, &c->device));
        vkGetDeviceQueue(c->device, family, 0, &c->queue);
        if (calibrate) {
            trace.calibrate = (PFN_vkGetCalibratedTimestampsKHR)vkGetDeviceProcAddr(c->device, "vkGetCalibratedTimestampsKHR");
            trace.calibrated_device = c->device;
        }
    }
    c->family = family;
    if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    CHECK(create_mapped_buffer(c,bytes));
    if (shared_buffers>6) { rc=VK_ERROR_INITIALIZATION_FAILED; goto fail; }
    uint32_t bindings = c->bindings = (host_table_bytes ? 2 : 1) + shared_buffers;
    VkDescriptorSetLayoutBinding binding[8];
    for (uint32_t i=0; i<bindings; ++i)
        binding[i] = (VkDescriptorSetLayoutBinding){.binding=i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    if (workspace_bytes) binding[0].descriptorCount = 2;
    VkDescriptorSetLayoutCreateInfo sl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings, .pBindings = binding};
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &c->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &c->layout));
    CHECK(citron_add_kernel(c, code, length));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings + (workspace_bytes != 0)};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, &c->set));
    VkDescriptorBufferInfo db = {c->buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    if (workspace_bytes) {
        if (parent) {
            if (parent->workspace_bytes != workspace_bytes) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
            c->workspace = parent->workspace;
        } else {
            c->owns_workspace = 1;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = workspace_bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->workspace));
            VkMemoryRequirements req;
            VkPhysicalDeviceMemoryProperties mem;
            vkGetBufferMemoryRequirements(c->device, c->workspace, &req);
            vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
            uint32_t i = 0;
            while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
                   !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
            if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
            VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
            CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->workspace_memory));
            CHECK(vkBindBufferMemory(c->device, c->workspace, c->workspace_memory, 0));
        }
        db = (VkDescriptorBufferInfo){c->workspace, 0, workspace_bytes};
        write.dstArrayElement = 1;
        vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    }
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    CHECK(vkCreateCommandPool(c->device, &cp, NULL, &c->commands));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &c->cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c->cmd, &begin));
    c->profile_mode = getenv("CITRON_PROFILE_PROMPT") ? 1 : 0;
    const char *width = getenv("CITRON_PROFILE_VERIFY_WIDTH");
    if (width) {
        // Match Qwen4VerifierGraph::WIDTH_MODES for the recorded windows.
        static const uint8_t modes[] = {2,16,3,17,18,19,4};
        if (width[0] < '2' || width[0] > '8' || width[1]) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
        c->profile_mode = modes[width[0] - '2'];
    }
    c->timestamp_ns = timestamps ? props.limits.timestampPeriod : 0;
    // CITRON_PROFILE_EDGE=1: one timestamp pair per command buffer (first
    // dispatch to end) instead of one per dispatch, which adds no stalls.
    const char *edge = getenv("CITRON_PROFILE_EDGE");
    c->edge = edge && edge[0] == '1';
    if (timestamps && (profile_decode || getenv("CITRON_PROFILE") || c->profile_mode)) {
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = MAX_TIMESTAMPS};
        CHECK(vkCreateQueryPool(c->device, &query, NULL, &c->timers));
        if (c->profile_mode == 0) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    }
    if (timestamps && citron_trace_enabled()) {
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = TRACE_SLOTS};
        CHECK(vkCreateQueryPool(c->device, &query, NULL, &c->host_timers));
        c->trace_id = trace.contexts++;
        trace_stamp_begin(c);
    }
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    *out = c;
    return VK_SUCCESS;
fail:
    citron_free(c);
    return rc;
}

uint32_t citron_mapped_bytes(Compute *c) { return c->mapped_bytes; }
void *citron_mapped(Compute *c) { return c->mapped; }
const char *citron_device_name(Compute *c) { return c->name; }

static void barrier(Compute *c, VkPipelineStageFlags dst, VkAccessFlags access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

void citron_dispatch(Compute *c, const uint32_t params[4], uint32_t groups) {
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

enum { GRID_JOIN = 1, GRID_UNTIMED = 2 };

static void record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth, int flags) {
    int join = flags & GRID_JOIN;
    int timed = c->profile_mode == c->recording_mode && c->timers && c->timed_dispatches < MAX_TIMESTAMPS / 2;
    if (c->edge) {
        if (timed && !c->edge_open && c->timed_dispatches == 0) {
            vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->timers, 0);
            c->edge_open = 1;
        }
        timed = 0;
    }
    if (flags & GRID_UNTIMED) timed = 0;
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[kernel]);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, params);
    vkCmdDispatch(c->cmd, groups, batch, depth);
    if (join) barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches++ + 1);
}

void citron_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,GRID_JOIN);
}

// The following independent dispatch provides the barrier for both grids.
void citron_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,0);
}

// An unjoined helper grid outside the caller's dispatch list (weight
// prefetch). It takes no timestamp slot, so profiles keep one slot per
// listed dispatch; an edge span still opens at it.
void citron_record_helper_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    record_grid(c,kernel,params,groups,1,1,GRID_UNTIMED);
}

void citron_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    citron_record_grid(c, kernel, params, groups, 1, 1);
}

static void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags src_access,
                           VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access,
        .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

// Upload the initialized arena once. Only the per-token input and output ranges
// cross the host bus on replay. The other callers can still use a mapped arena.
static int allocate_local(Compute *c) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->local_memory));
    CHECK(vkBindBufferMemory(c->device, c->local_buffer, c->local_memory, 0));
    return VK_SUCCESS;
fail:
    return rc;
}

// Recurrent-depth passes share weights in the owner's buffer. Each pass
// initializes only its disjoint region for state, parameters, and scratch.
int citron_upload_region(Compute *c, Compute *owner, uint32_t offset) {
    VkResult rc;
    if (offset >= c->bytes || c->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    if (owner) {
        if (!owner->local_buffer || owner->device != c->device || c->bytes > owner->bytes)
            return VK_ERROR_INITIALIZATION_FAILED;
        c->local_buffer = owner->local_buffer;
        c->borrows_local = 1;
    } else {
        CHECK(allocate_local(c));
    }
    VkDescriptorBufferInfo db = {c->local_buffer, 0, c->bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    VkBufferCopy copy = {offset, offset, c->bytes-offset};
    vkCmdCopyBuffer(tmp, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return VK_SUCCESS;
fail:
    return rc;
}

int citron_upload(Compute *c) { return citron_upload_region(c, NULL, 0); }

// Once the device copy is ready, replace the upload allocation with just
// the host-visible ranges used by the recorded command buffers.
int citron_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count) {
    if (!count || !c->local_buffer || c->spans) return VK_ERROR_INITIALIZATION_FAILED;
    TransferSpan *spans=calloc(count,sizeof(*spans));
    if (!spans) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->spans=spans;
    uint32_t bytes=0;
    for (uint32_t i=0;i<count;i++) {
        uint64_t start=ranges[2*i],length=ranges[2*i+1];
        uint32_t limit=start>>32 ? c->workspace_bytes : c->bytes;
        uint32_t offset=(uint32_t)start;
        if (start>>33 || !length || offset>limit || length>limit-offset || length>UINT32_MAX-bytes ||
            (i && start<spans[i-1].device+spans[i-1].bytes)) return VK_ERROR_INITIALIZATION_FAILED;
        spans[i]=(TransferSpan){start,length,bytes};
        bytes+=length;
    }
    if (c->host_table_bytes > UINT32_MAX-bytes) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    c->host_table_offset=bytes;
    VkBuffer upload=c->buffer;
    VkDeviceMemory allocation=c->memory;
    void *mapped=c->mapped;
    c->buffer=VK_NULL_HANDLE;
    c->memory=VK_NULL_HANDLE;
    c->mapped=NULL;
    VkResult rc=create_mapped_buffer(c,bytes+c->host_table_bytes);
    if (rc==VK_SUCCESS)
        for (uint32_t i=0;i<count;i++)
            if (!(spans[i].device>>32))
                memcpy((char *)c->mapped+spans[i].host,(char *)mapped+spans[i].device,spans[i].bytes);
    vkUnmapMemory(c->device,allocation);
    vkDestroyBuffer(c->device,upload,NULL);
    vkFreeMemory(c->device,allocation,NULL);
    if (rc==VK_SUCCESS && c->host_table_bytes) {
        VkDescriptorBufferInfo db={c->buffer,0,bytes+c->host_table_bytes};
        VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=c->set,.dstBinding=1,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&db};
        vkUpdateDescriptorSets(c->device,1,&write,0,NULL);
    }
    c->span_count=count;
    return rc;
}

uint32_t citron_host_table_offset(Compute *c) { return c->host_table_offset; }

static uint32_t transfer_offset(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans) return offset;
    for (uint32_t i=0;i<c->span_count;i++) {
        TransferSpan r=c->spans[i];
        uint64_t delta=offset-r.device;
        if (delta<=r.bytes && bytes<=r.bytes-delta) return r.host+delta;
    }
    return UINT32_MAX;
}

void *citron_transfer_address(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans && (offset > c->mapped_bytes || bytes > c->mapped_bytes - offset)) return NULL;
    uint32_t host=transfer_offset(c,offset,bytes);
    return host==UINT32_MAX ? NULL : (char *)c->mapped+host;
}

// Copy one chunk of occupied KV rows between the device and mapped staging.
int citron_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t n, int upload) {
    uint32_t host = transfer_offset(c, scratch, n);
    if (host == UINT32_MAX || !n || ((n | offset) & 3) ||
        offset > c->bytes || n > c->bytes - offset) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &alloc, &cmd);
    if (rc != VK_SUCCESS) return rc;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    rc = vkBeginCommandBuffer(cmd, &begin);
    if (rc == VK_SUCCESS) {
        memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy copy = {upload ? host : offset, upload ? offset : host, n};
        vkCmdCopyBuffer(cmd, upload ? c->buffer : c->local_buffer, upload ? c->local_buffer : c->buffer, 1, &copy);
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_MEMORY_READ_BIT);
        rc = vkEndCommandBuffer(cmd);
    }
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    if (rc == VK_SUCCESS) rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    if (rc == VK_SUCCESS) rc = vkQueueWaitIdle(c->queue);
    vkFreeCommandBuffers(c->device, c->commands, 1, &cmd);
    return rc;
}

// Upload n input ranges with one barrier on each side, rather than one per
// range: a run's inputs (tokens, positions, PLE rows, rotary positions...)
// are recorded together.
void citron_inputs(Compute *c, const uint64_t *offsets, const uint32_t *bytes, unsigned n) {
    VkBufferCopy local[16], shared[16];
    unsigned nlocal = 0, nshared = 0;
    if (n > 16) { c->invalid_transfer=1; return; }
    for (unsigned i = 0; i < n; ++i) {
        uint32_t host=transfer_offset(c,offsets[i],bytes[i]);
        if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
        VkBufferCopy copy = {host, (uint32_t)offsets[i], bytes[i]};
        if (offsets[i] >> 32) shared[nshared++] = copy; else local[nlocal++] = copy;
    }
    // A shared input may reuse bytes just read by the preceding group's
    // compute dispatches or residual copy. Order the overwrite after both.
    if (nshared)
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (nlocal) vkCmdCopyBuffer(c->cmd, c->buffer, c->local_buffer, nlocal, local);
    if (nshared) vkCmdCopyBuffer(c->cmd, c->buffer, c->workspace, nshared, shared);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void citron_input(Compute *c, uint64_t offset, uint32_t bytes) { citron_inputs(c, &offset, &bytes, 1); }

void citron_output(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    VkBufferCopy copy = {(uint32_t)offset, host, bytes};
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, offset>>32 ? c->workspace : c->local_buffer, c->buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

/* Copy between the mapped host arena and device memory inside the recorded
 * schedule. Bit 32 of the device offset selects the workspace. Unlike
 * citron_input, the host offset is explicit, so many host ranges (such as
 * one vision layer's weights after another) can stream into one reused
 * device slot. CITRON_COPY_TO_HOST reads back instead. CITRON_COPY_DEFER
 * leaves the transfer unordered against the following dispatches until
 * citron_transfer_join, so the copy can overlap independent compute. */
// The buffer holding device address [device, device+bytes) (bit 32 selects
// the workspace), or VK_NULL_HANDLE when the range is empty or out of bounds.
static VkBuffer device_range(Compute *c, uint64_t device, uint32_t bytes, uint32_t *offset) {
    VkBuffer buffer = device >> 32 ? c->workspace : c->local_buffer;
    uint32_t limit = device >> 32 ? c->workspace_bytes : c->bytes;
    *offset = (uint32_t)device;
    if (device >> 33 || !buffer || !bytes || *offset > limit || bytes > limit - *offset) return VK_NULL_HANDLE;
    return buffer;
}

void citron_copy_host(Compute *c, uint64_t host, uint64_t device, uint32_t bytes, uint32_t flags) {
    uint32_t offset;
    VkBuffer target = device_range(c, device, bytes, &offset);
    if (c->spans || !target || host > c->mapped_bytes || bytes > c->mapped_bytes - host) { c->invalid_transfer = 1; return; }
    if (flags & CITRON_COPY_TO_HOST) {
        VkBufferCopy copy = {offset, host, bytes};
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBuffer(c->cmd, target, c->buffer, 1, &copy);
        // Later dispatches and copies may overwrite the source range (a stage
        // tap of the residual, say), so they also wait for this read.
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_HOST_READ_BIT);
        return;
    }
    // Earlier dispatches may still read or write the slot being replaced.
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferCopy copy = {host, offset, bytes};
    vkCmdCopyBuffer(c->cmd, c->buffer, target, 1, &copy);
    if (!(flags & CITRON_COPY_DEFER)) citron_transfer_join(c);
}

void citron_transfer_join(Compute *c) {
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

/* Replace the primary schedule of a context that records only that one
 * (the vision encoder re-records when the image grid changes). The caller
 * guarantees the queue is idle, as after any citron_run. */
int citron_restart(Compute *c) {
    if (c->decode_cmd || c->prompt_cmd) return VK_ERROR_INITIALIZATION_FAILED;
    vkFreeCommandBuffers(c->device, c->commands, 1, &c->cmd);
    c->cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->cmd);
    if (rc != VK_SUCCESS) return rc;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc != VK_SUCCESS) return rc;
    c->invalid_transfer = 0;
    c->timed_dispatches = 0;
    if (c->timers && c->profile_mode == 0) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    trace_stamp_begin(c);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    return VK_SUCCESS;
}

int citron_finish(Compute *c) {
    if (c->invalid_transfer) return VK_ERROR_INITIALIZATION_FAILED;
    if (c->edge_open && c->profile_mode == c->recording_mode && c->timers) {
        vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->timers, 1);
        c->timed_dispatches = 1;
    }
    c->edge_open = 0;
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    trace_stamp_end(c);
    return vkEndCommandBuffer(c->cmd);
}

int citron_run(Compute *c) {
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    VkResult rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(c->queue) : rc;
}

int citron_last_times(Compute *c, double *ms, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < n; ++i) ms[i] = (ticks[2*i+1]-ticks[2*i]) * (double)c->timestamp_ns / 1e6;
    return n;
}

// Absolute device times in ns: start and end of each timed dispatch.
int citron_last_ticks(Compute *c, double *ns, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < 2*n; ++i) ns[i] = ticks[i] * (double)c->timestamp_ns;
    return n;
}

// Bind another arena on the same device for read-only shader access.
int citron_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src) {
    if (binding < (dst->host_table_bytes ? 2u : 1u) || binding >= dst->bindings ||
        dst->device != src->device || !src->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorBufferInfo db = {src->local_buffer, 0, src->bytes};
    VkWriteDescriptorSet write = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=dst->set,
        .dstBinding=binding, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&db};
    vkUpdateDescriptorSets(dst->device,1,&write,0,NULL);
    return VK_SUCCESS;
}

void citron_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes) {
    uint32_t from, to;
    VkBuffer source = device_range(src, output, bytes, &from), target = device_range(dst, input, bytes, &to);
    if (!source || !target) { dst->invalid_transfer = 1; return; }
    // The input is already in place: one barrier orders the producer's writes
    // before this group's dispatches and its input uploads (citron_inputs)
    // after the earlier reads of the bytes they replace.
    if (source == target && from == to) {
        memory_barrier(dst->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        return;
    }
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    // Overlapping tensor lifetimes are packed independently in adjacent
    // groups. Vulkan copies may not overlap, so move toward the free end.
    uint32_t step = source != target ? bytes : (from > to ? from-to : to-from);
    for (uint32_t done=0; done<bytes;) {
        uint32_t count=bytes-done < step ? bytes-done : step;
        uint32_t offset=to>from ? bytes-done-count : done;
        VkBufferCopy copy = {from+offset,to+offset,count};
        vkCmdCopyBuffer(dst->cmd, source, target, 1, &copy);
        done+=count;
        if (done<bytes)
            memory_barrier(dst->cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

// Record a second schedule against the same resident weights and recurrent state.
int citron_begin_prompt(Compute *c) {
    c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->prompt_cmd);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->prompt_cmd;
    c->recording_mode = 1;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == 1 && c->timers) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    if (rc == VK_SUCCESS) trace_stamp_begin(c);
    return rc;
}

// Extra reusable schedules share the resident arena (verification widths and
// state copies). Each chain submission selects the same slot in every group.
int citron_begin_extra(Compute *c, unsigned slot) {
    if (slot >= EXTRA_COMMANDS || c->extra[slot]) return VK_ERROR_INITIALIZATION_FAILED;
    if (!c->decode_cmd) c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->extra[slot]);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->extra[slot];
    c->recording_mode = (int)slot + 2;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == c->recording_mode && c->timers)
        vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    if (rc == VK_SUCCESS) trace_stamp_begin(c);
    return rc;
}

// The verifier copies disjoint live/saved state ranges under one dependency.
void citron_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count) {
    if (!count) return;
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(c->cmd, c->local_buffer, c->local_buffer, count, copies);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

// Submit complete device-side schedules in order, with a single host wait for
// the result. A speculative round can restore, checkpoint and verify here.
// With work, stage 0 runs once only the first split groups of the last step
// are queued and stage 1 once everything is, so host input preparation (for
// the rest, or for the next call) overlaps the device instead of the wait.
static int run_sequence(Compute **groups, uint32_t count, const uint32_t *steps, uint32_t n,
                        uint32_t split, int (*work)(void *, int), void *arg) {
    if (!count || !n || n > 3) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmds[n * count];
    uint32_t ctx_modes[2 * n * count];
    double marks[6] = {0};
    if (trace.on) marks[0] = trace_now();
    uint32_t total = 0;
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t length = steps[2*s], mode = steps[2*s+1];
        if (!length || length > count || mode >= 2 + EXTRA_COMMANDS) return VK_ERROR_INITIALIZATION_FAILED;
        for (uint32_t i = 0; i < length; ++i) {
            Compute *c = groups[i];
            VkCommandBuffer cmd = mode >= 2 ? c->extra[mode-2] :
                                  mode == 1 ? c->prompt_cmd : (c->decode_cmd ? c->decode_cmd : c->cmd);
            if (!cmd) return VK_ERROR_INITIALIZATION_FAILED;
            ctx_modes[2*total] = i;
            ctx_modes[2*total+1] = mode;
            cmds[total++] = cmd;
        }
    }
    uint32_t last = steps[2*(n-1)];
    if (work && split > last) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t first = work ? total - last + split : total;
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = first, .pCommandBuffers = cmds};
    VkResult rc = first ? vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE) : VK_SUCCESS;
    if (rc != VK_SUCCESS) return rc;
    if (trace.on) marks[1] = marks[2] = marks[3] = marks[4] = trace_now();
    if (work) {
        // On failure the queued prefix still completes before the caller unwinds.
        if (work(arg, 0)) { vkQueueWaitIdle(groups[0]->queue); return VK_SUCCESS; }
        if (trace.on) marks[2] = trace_now();
        if (first < total) {
            submit.commandBufferCount = total - first;
            submit.pCommandBuffers = cmds + first;
            rc = vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE);
        }
        if (trace.on) marks[3] = marks[4] = trace_now();
        if (rc == VK_SUCCESS && work(arg, 1)) { vkQueueWaitIdle(groups[0]->queue); return VK_SUCCESS; }
        if (trace.on) marks[4] = trace_now();
    }
    VkResult idle = vkQueueWaitIdle(groups[0]->queue);
    if (trace.on) {
        marks[5] = trace_now();
        if (rc == VK_SUCCESS && idle == VK_SUCCESS) trace_sequence(groups, ctx_modes, total, marks);
    }
    return rc == VK_SUCCESS ? idle : rc;
}

int citron_run_chain(Compute **groups, uint32_t count, int mode, uint32_t split, int (*work)(void *, int), void *arg) {
    uint32_t step[] = {count,(uint32_t)mode};
    return run_sequence(groups,count,step,1,split,work,arg);
}

// Feature injection writes committed K/V. Queue it immediately before the
// forecast, so the CPU only waits for the completed candidate lattice.
int citron_run_draft(Compute *c, uint32_t inject_mode) {
    if (inject_mode!=2 && inject_mode!=3) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[]={1,inject_mode,1,0};
    return run_sequence(&c,1,steps,2,0,NULL,NULL);
}

// Queue the drafter's injection (if any) and forecast, then the given target
// groups' schedule (the previous verification's deferred restore), and wait
// only for the drafter. The restore runs on the device while the host builds
// the proposals; the queue still orders it after the forecast and before the
// next verification, exactly as when it is submitted with that verification.
int citron_run_draft_follow(Compute *c, uint32_t inject_mode, Compute **groups, uint32_t count, uint32_t mode,
                            int (*work)(void *, int), void *arg) {
    if ((inject_mode && inject_mode != 2 && inject_mode != 3) || !count || count > TRACE_FOLLOW || mode < 2 || mode >= 2 + EXTRA_COMMANDS)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer draft[2], follow[count];
    uint32_t n = 0;
    if (inject_mode && !(draft[n++] = c->extra[inject_mode-2])) return VK_ERROR_INITIALIZATION_FAILED;
    if (!(draft[n++] = c->decode_cmd ? c->decode_cmd : c->cmd)) return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < count; ++i)
        if (groups[i]->queue != c->queue || !(follow[i] = groups[i]->extra[mode-2])) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult rc;
    if (!c->fence) {
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if ((rc = vkCreateFence(c->device, &fi, NULL, &c->fence)) != VK_SUCCESS) return rc;
    } else if ((rc = vkResetFences(c->device, 1, &c->fence)) != VK_SUCCESS) return rc;
    double marks[6] = {0}, follow_marks[6] = {0};
    if (trace.on) marks[0] = trace_now();
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = n, .pCommandBuffers = draft};
    if ((rc = vkQueueSubmit(c->queue, 1, &submit, c->fence)) != VK_SUCCESS) return rc;
    if (trace.on) follow_marks[0] = marks[1] = marks[2] = marks[3] = marks[4] = trace_now();
    // work(arg, 0): the drafter is queued; work(arg, 1): so are the groups.
    // The caller drops what each submission consumed only once it is queued.
    int failed = work && work(arg, 0);
    if (!failed) {
        submit.commandBufferCount = count;
        submit.pCommandBuffers = follow;
        rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
        if (rc == VK_SUCCESS && work) failed = work(arg, 1);
    }
    if (trace.on) follow_marks[1] = follow_marks[2] = follow_marks[3] = follow_marks[4] = follow_marks[5] = trace_now();
    // On any failure after the first submit the drafter still completes before the caller unwinds.
    VkResult waited = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, UINT64_MAX);
    if (failed) return rc == VK_SUCCESS ? waited : rc;
    if (trace.on && rc == VK_SUCCESS && waited == VK_SUCCESS) {
        marks[5] = trace_now();
        uint32_t modes[2] = {inject_mode, 0};
        Compute *items[2] = {c, c};
        // Earlier queued submissions completed before this one.
        uint32_t queued = trace_follows;
        trace_follows = 0;
        if (inject_mode) trace_record(items, modes, 2, marks, 2);
        else trace_record(items, modes + 1, 1, marks, 2);
        for (uint32_t i = 0; i < queued; ++i)
            trace_record(trace_follow[i].items, trace_follow[i].modes, trace_follow[i].total, trace_follow[i].marks, 3);
        trace_queued(groups, count, mode, follow_marks[0], follow_marks[1]);
    }
    return rc == VK_SUCCESS ? waited : rc;
}

// Queue one schedule of the first count groups without waiting for it. A
// later wait on the queue (any run, or the drafter's fence, whose signal
// covers all earlier submissions) completes it; the caller must not rewrite
// its host inputs before then.
int citron_queue_chain(Compute **groups, uint32_t count, uint32_t mode) {
    if (!count || mode >= 2 + EXTRA_COMMANDS) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmds[count];
    for (uint32_t i = 0; i < count; ++i) {
        Compute *c = groups[i];
        cmds[i] = mode >= 2 ? c->extra[mode-2] : mode == 1 ? c->prompt_cmd : (c->decode_cmd ? c->decode_cmd : c->cmd);
        if (!cmds[i] || c->queue != groups[0]->queue) return VK_ERROR_INITIALIZATION_FAILED;
    }
    double entry = trace.on ? trace_now() : 0;
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = count, .pCommandBuffers = cmds};
    VkResult rc = vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE);
    if (rc == VK_SUCCESS) trace_queued(groups, count, mode, entry, trace.on ? trace_now() : 0);
    return rc;
}

// Prefix restoration is optional and belongs to the next target read. The
// selected experts themselves are discovered entirely inside the FFN shaders.
int citron_run_target(Compute **groups, uint32_t count, int head, uint32_t mode, int restore, int checkpoint,
                      uint32_t split, int (*work)(void *, int), void *arg) {
    if (count < 2 || restore < -1 || (restore > 13 && restore != 24)) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[6], n = 0, trunk = count-1;
    if (restore >= 0) { steps[2*n] = trunk; steps[2*n+1] = (uint32_t)restore; ++n; }
    if (checkpoint) { steps[2*n] = trunk; steps[2*n+1] = 5; ++n; }
    steps[2*n] = head ? count : trunk;
    steps[2*n+1] = mode;
    return run_sequence(groups,count,steps,n+1,split,work,arg);
}
