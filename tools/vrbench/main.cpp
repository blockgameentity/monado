// vrbench: an OpenXR + Vulkan client that loads the runtime the way VRChat
// does: a main thread that burns CPU time per frame, a GPU load, busy worker
// threads, and a moving scene. Reports frame times; --csv dumps every frame.
#include <vulkan/vulkan.h>
#include <time.h>
#define XR_USE_TIMESPEC
#define XR_USE_GRAPHICS_API_VULKAN
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>
#include <unistd.h>

#include "shader_vert.h"
#include "shader_frag.h"

// What else the machine was doing, so results from different days can be judged.
struct Load {
    double busy = 0, total = 0;  // jiffies over all CPUs
    double own = 0;              // this process, ms
    double stall = 0;            // PSI: us during which some task waited for a CPU
    double at = 0;               // ms
    double avg1 = 0;
};

static std::atomic<bool> g_stop{false};
static void on_sig(int) { g_stop = true; }

static double clock_ms(clockid_t c) {
    timespec ts;
    clock_gettime(c, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}
static double now_ms() { return clock_ms(CLOCK_MONOTONIC); }

#define XR(x) do { XrResult r_ = (x); if (XR_FAILED(r_)) { fprintf(stderr, "%s:%d %s failed: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s failed: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)

struct Opts {
    double cpu_ms = 8, cpu_sd = 1, gpu_ms = 4, scale = 1.0, duration = 20, warmup = 5;
    int workers = 0;
    double worker_duty = 1.0;
    std::string csv, label;
    bool wall = false;  // --cpu-wall
};

static void usage() {
    puts("vrbench [options]\n"
         "  --cpu-ms F      mean main-thread CPU time per frame (default 8)\n"
         "  --cpu-wall      count wall time instead: preemption then costs nothing\n"
         "  --cpu-sd F      standard deviation of it (default 1)\n"
         "  --gpu-ms F      target GPU time per frame, 0 = no load (default 4)\n"
         "  --workers N     busy worker threads (default 0)\n"
         "  --worker-duty F fraction of each ms the workers spin, 0..1 (default 1)\n"
         "  --scale F       swapchain size relative to the runtime's recommendation (default 1)\n"
         "  --duration S    seconds to run (default 20)\n"
         "  --warmup S      seconds ignored in the statistics (default 5)\n"
         "  --csv FILE      per-frame timings\n"
         "  --label TEXT    name printed with the result");
}

static Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { usage(); exit(1); } return argv[++i]; };
        if (a == "--cpu-ms") o.cpu_ms = atof(next());
        else if (a == "--cpu-sd") o.cpu_sd = atof(next());
        else if (a == "--cpu-wall") o.wall = true;
        else if (a == "--gpu-ms") o.gpu_ms = atof(next());
        else if (a == "--workers") o.workers = atoi(next());
        else if (a == "--worker-duty") o.worker_duty = atof(next());
        else if (a == "--scale") o.scale = atof(next());
        else if (a == "--duration") o.duration = atof(next());
        else if (a == "--warmup") o.warmup = atof(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--label") o.label = next();
        else { usage(); exit(a == "--help" || a == "-h" ? 0 : 1); }
    }
    return o;
}

struct Rec {
    double t_wake = 0;     // xrWaitFrame returned (ms since start)
    double wait = 0;       // time blocked in xrWaitFrame
    double cpu = 0;        // main-thread burn
    double draw = 0;       // acquire + record + submit + release
    double end = 0;        // xrEndFrame
    double gpu = NAN;      // GPU time of our commands
    double margin = NAN;   // predicted display time minus submit time
    double period = 0;     // predictedDisplayPeriod
    double interval = NAN; // since the previous wake
};

static Load read_load() {
    Load l;
    if (FILE* f = fopen("/proc/stat", "r")) {
        double v[8] = {};  // user nice system idle iowait irq softirq steal
        if (fscanf(f, "cpu %lf %lf %lf %lf %lf %lf %lf %lf", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7) == 8) {
            for (double x : v) l.total += x;
            l.busy = l.total - v[3] - v[4];
        }
        fclose(f);
    }
    if (FILE* f = fopen("/proc/pressure/cpu", "r")) {
        if (fscanf(f, "some avg10=%*f avg60=%*f avg300=%*f total=%lf", &l.stall) != 1) l.stall = 0;
        fclose(f);
    }
    if (FILE* f = fopen("/proc/loadavg", "r")) {
        if (fscanf(f, "%lf", &l.avg1) != 1) l.avg1 = 0;
        fclose(f);
    }
    l.own = clock_ms(CLOCK_PROCESS_CPUTIME_ID);
    l.at = now_ms();
    return l;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * v.size()))];
}
static void line(const char* name, const std::vector<double>& v) {
    if (v.empty()) { printf("  %-22s none\n", name); return; }
    double s = 0, mx = 0; for (double x : v) { s += x; mx = std::max(mx, x); }
    printf("  %-22s mean %7.3f  p50 %7.3f  p95 %7.3f  p99 %7.3f  max %7.3f\n", name, s / v.size(),
           pct(v, .5), pct(v, .95), pct(v, .99), mx);
}

int main(int argc, char** argv) {
    Opts opt = parse(argc, argv);
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    pthread_setname_np(pthread_self(), "vrbench-main");

    // OpenXR instance
    uint32_t n = 0;
    xrEnumerateInstanceExtensionProperties(nullptr, 0, &n, nullptr);
    std::vector<XrExtensionProperties> exts(n, {XR_TYPE_EXTENSION_PROPERTIES});
    xrEnumerateInstanceExtensionProperties(nullptr, n, &n, exts.data());
    auto has = [&](const char* name) { for (auto& e : exts) if (!strcmp(e.extensionName, name)) return true; return false; };
    if (!has(XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME)) { fprintf(stderr, "runtime lacks XR_KHR_vulkan_enable2\n"); return 2; }
    bool have_time = has(XR_KHR_CONVERT_TIMESPEC_TIME_EXTENSION_NAME);
    std::vector<const char*> want = {XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME};
    if (have_time) want.push_back(XR_KHR_CONVERT_TIMESPEC_TIME_EXTENSION_NAME);

    XrInstanceCreateInfo ici{XR_TYPE_INSTANCE_CREATE_INFO};
    strcpy(ici.applicationInfo.applicationName, "vrbench");
    ici.applicationInfo.apiVersion = XR_CURRENT_API_VERSION;
    ici.enabledExtensionCount = want.size();
    ici.enabledExtensionNames = want.data();
    XrInstance inst;
    XR(xrCreateInstance(&ici, &inst));

    XrSystemGetInfo sgi{XR_TYPE_SYSTEM_GET_INFO};
    sgi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    XrSystemId sys;
    XR(xrGetSystem(inst, &sgi, &sys));

    PFN_xrGetVulkanGraphicsRequirements2KHR getReq;
    PFN_xrCreateVulkanInstanceKHR createVkInst;
    PFN_xrGetVulkanGraphicsDevice2KHR getVkDev;
    PFN_xrCreateVulkanDeviceKHR createVkDev;
    PFN_xrConvertTimeToTimespecTimeKHR toTimespec = nullptr;
    xrGetInstanceProcAddr(inst, "xrGetVulkanGraphicsRequirements2KHR", (PFN_xrVoidFunction*)&getReq);
    xrGetInstanceProcAddr(inst, "xrCreateVulkanInstanceKHR", (PFN_xrVoidFunction*)&createVkInst);
    xrGetInstanceProcAddr(inst, "xrGetVulkanGraphicsDevice2KHR", (PFN_xrVoidFunction*)&getVkDev);
    xrGetInstanceProcAddr(inst, "xrCreateVulkanDeviceKHR", (PFN_xrVoidFunction*)&createVkDev);
    if (have_time) xrGetInstanceProcAddr(inst, "xrConvertTimeToTimespecTimeKHR", (PFN_xrVoidFunction*)&toTimespec);

    XrGraphicsRequirementsVulkan2KHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
    XR(getReq(inst, sys, &req));

    // Vulkan, created through the runtime so it picks the right GPU
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "vrbench";
    ai.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
    VkInstanceCreateInfo vici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    vici.pApplicationInfo = &ai;
    XrVulkanInstanceCreateInfoKHR xvi{XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR};
    xvi.systemId = sys;
    xvi.pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    xvi.vulkanCreateInfo = &vici;
    VkInstance vki;
    VkResult vr;
    XR(createVkInst(inst, &xvi, &vki, &vr));
    VK(vr);

    XrVulkanGraphicsDeviceGetInfoKHR gdi{XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR};
    gdi.systemId = sys;
    gdi.vulkanInstance = vki;
    VkPhysicalDevice pd;
    XR(getVkDev(inst, &gdi, &pd));

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qfam = i; break; }
    VkPhysicalDeviceProperties pdp;
    vkGetPhysicalDeviceProperties(pd, &pdp);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqi.queueFamilyIndex = qfam;
    dqi.queueCount = 1;
    dqi.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqi;
    XrVulkanDeviceCreateInfoKHR xdi{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
    xdi.systemId = sys;
    xdi.pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    xdi.vulkanPhysicalDevice = pd;
    xdi.vulkanCreateInfo = &dci;
    VkDevice dev;
    XR(createVkDev(inst, &xdi, &dev, &vr));
    VK(vr);
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    // session
    XrGraphicsBindingVulkan2KHR gb{XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR};
    gb.instance = vki;
    gb.physicalDevice = pd;
    gb.device = dev;
    gb.queueFamilyIndex = qfam;
    gb.queueIndex = 0;
    XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
    sci.next = &gb;
    sci.systemId = sys;
    XrSession sess;
    XR(xrCreateSession(inst, &sci, &sess));

    XrReferenceSpaceCreateInfo rsi{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rsi.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    rsi.poseInReferenceSpace.orientation.w = 1;
    XrSpace space;
    XR(xrCreateReferenceSpace(sess, &rsi, &space));

    // swapchain: both eyes side by side
    uint32_t nv = 0;
    xrEnumerateViewConfigurationViews(inst, sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &nv, nullptr);
    std::vector<XrViewConfigurationView> vcv(nv, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
    XR(xrEnumerateViewConfigurationViews(inst, sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, nv, &nv, vcv.data()));
    XrSystemProperties sp{XR_TYPE_SYSTEM_PROPERTIES};
    xrGetSystemProperties(inst, sys, &sp);
    uint32_t ew = std::max(16u, (uint32_t)std::lround(vcv[0].recommendedImageRectWidth * opt.scale));
    uint32_t eh = std::max(16u, (uint32_t)std::lround(vcv[0].recommendedImageRectHeight * opt.scale));
    ew = std::min(ew, sp.graphicsProperties.maxSwapchainImageWidth / 2);
    eh = std::min(eh, sp.graphicsProperties.maxSwapchainImageHeight);

    uint32_t nf = 0;
    xrEnumerateSwapchainFormats(sess, 0, &nf, nullptr);
    std::vector<int64_t> fmts(nf);
    xrEnumerateSwapchainFormats(sess, nf, &nf, fmts.data());
    int64_t fmt = fmts[0];
    for (int64_t want_f : {(int64_t)VK_FORMAT_R8G8B8A8_SRGB, (int64_t)VK_FORMAT_B8G8R8A8_SRGB})
        if (std::find(fmts.begin(), fmts.end(), want_f) != fmts.end()) { fmt = want_f; break; }

    XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
    sc.format = fmt;
    sc.sampleCount = 1;
    sc.width = ew * 2;
    sc.height = eh;
    sc.faceCount = 1;
    sc.arraySize = 1;
    sc.mipCount = 1;
    XrSwapchain swap;
    XR(xrCreateSwapchain(sess, &sc, &swap));
    uint32_t nimg = 0;
    xrEnumerateSwapchainImages(swap, 0, &nimg, nullptr);
    std::vector<XrSwapchainImageVulkan2KHR> imgs(nimg, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR});
    XR(xrEnumerateSwapchainImages(swap, nimg, &nimg, (XrSwapchainImageBaseHeader*)imgs.data()));
    std::vector<VkImageView> views(nimg);
    for (uint32_t i = 0; i < nimg; i++) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = imgs[i].image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = (VkFormat)fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK(vkCreateImageView(dev, &vi, nullptr, &views[i]));
    }

    // pipeline
    auto mod = [&](const uint32_t* code, size_t bytes) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = code;
        VkShaderModule m;
        VK(vkCreateShaderModule(dev, &mi, nullptr, &m));
        return m;
    };
    VkShaderModule vs = mod(shader_vert, sizeof shader_vert), fs = mod(shader_frag, sizeof shader_frag);
    VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 48};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT; st[0].module = vs; st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; st[1].module = fs; st[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1; cb.pAttachments = &cba;
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2; ds.pDynamicStates = dyn;
    VkFormat cf = (VkFormat)fmt;
    VkPipelineRenderingCreateInfo pri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    pri.colorAttachmentCount = 1; pri.pColorAttachmentFormats = &cf;
    VkGraphicsPipelineCreateInfo gpi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpi.pNext = &pri;
    gpi.stageCount = 2; gpi.pStages = st;
    gpi.pVertexInputState = &vin; gpi.pInputAssemblyState = &ia; gpi.pViewportState = &vp;
    gpi.pRasterizationState = &rs; gpi.pMultisampleState = &ms; gpi.pColorBlendState = &cb;
    gpi.pDynamicState = &ds; gpi.layout = pl;
    VkPipeline pipe;
    VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpi, nullptr, &pipe));

    // frame ring: command buffer, fence and timestamp pair per slot
    constexpr int RING = 4;
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = qfam;
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    VkCommandBuffer cbs[RING];
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = RING;
    VK(vkAllocateCommandBuffers(dev, &cai, cbs));
    VkFence fences[RING];
    for (auto& f : fences) {
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(dev, &fi, nullptr, &f));
    }
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2 * RING;
    VkQueryPool qp;
    VK(vkCreateQueryPool(dev, &qpi, nullptr, &qp));
    vkResetQueryPool(dev, qp, 0, 2 * RING);
    long slot_rec[RING];
    bool slot_busy[RING] = {};

    std::vector<Rec> recs;
    recs.reserve((size_t)(opt.duration * 150) + 1000);
    double burn = 40;  // shader iterations, tuned toward --gpu-ms

    auto collect = [&](int s) {
        VK(vkWaitForFences(dev, 1, &fences[s], VK_TRUE, 2000000000ull));
        uint64_t ts[2];
        VK(vkGetQueryPoolResults(dev, qp, 2 * s, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT));
        double g = (ts[1] - ts[0]) * (double)pdp.limits.timestampPeriod * 1e-6;
        recs[slot_rec[s]].gpu = g;
        vkResetQueryPool(dev, qp, 2 * s, 2);
        vkResetFences(dev, 1, &fences[s]);
        slot_busy[s] = false;
        if (opt.gpu_ms > 0 && g > 0.01) {
            // steer the burn so total GPU time lands on the target
            // small, clamped steps: measurements are 3-4 frames old and the first ones
            // (clocks still low) would otherwise make the load overshoot by seconds
            double ratio = std::min(1.25, std::max(0.8, opt.gpu_ms / g));
            burn = std::max(1.0, burn * (1.0 + 0.2 * (ratio - 1.0)));
        }
    };

    // workers
    std::atomic<bool> wstop{false};
    std::vector<std::thread> workers;
    for (int i = 0; i < opt.workers; i++)
        workers.emplace_back([&, i] {
            char nm[16];
            snprintf(nm, sizeof nm, "vrbench-w%d", i);
            pthread_setname_np(pthread_self(), nm);
            volatile double x = 1;
            while (!wstop) {
                double t = now_ms();
                while (now_ms() - t < opt.worker_duty) x = x * 1.0000001 + 1e-9;
                if (opt.worker_duty < 1.0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(1.0 - opt.worker_duty));
            }
        });

    std::mt19937 rng(1);
    std::normal_distribution<double> nd(opt.cpu_ms, opt.cpu_sd);

    bool running = false, exiting = false, quit = false;
    double t_start = 0, prev_wake = NAN, req_exit_at = 0;
    long frame_no = 0;
    XrTime last_period = 0;
    Load load0, load1;  // at the ends of the measured window

    while (!quit) {
        XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
        while (xrPollEvent(inst, &ev) == XR_SUCCESS) {
            if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                auto* e = (XrEventDataSessionStateChanged*)&ev;
                if (e->state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    XR(xrBeginSession(sess, &bi));
                    running = true;
                    t_start = now_ms();
                } else if (e->state == XR_SESSION_STATE_STOPPING) {
                    xrEndSession(sess);
                    running = false;
                } else if (e->state == XR_SESSION_STATE_EXITING || e->state == XR_SESSION_STATE_LOSS_PENDING) {
                    quit = true;
                }
            } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
                quit = true;
            }
            ev = {XR_TYPE_EVENT_DATA_BUFFER};
        }
        if (quit) break;
        if (!running) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }

        double elapsed = (now_ms() - t_start) * 1e-3;
        if (!load0.at && elapsed >= opt.warmup) load0 = read_load();
        if (!exiting && (g_stop || elapsed >= opt.duration)) {
            load1 = read_load();
            xrRequestExitSession(sess);
            exiting = true;
            req_exit_at = now_ms();
        }
        if (exiting && now_ms() - req_exit_at > 5000) break;

        Rec r;
        double t0 = now_ms();
        XrFrameState fstate{XR_TYPE_FRAME_STATE};
        XR(xrWaitFrame(sess, nullptr, &fstate));
        double t1 = now_ms();
        XR(xrBeginFrame(sess, nullptr));
        r.t_wake = t1 - t_start;
        r.wait = t1 - t0;
        r.period = fstate.predictedDisplayPeriod * 1e-6;
        if (!std::isnan(prev_wake)) r.interval = t1 - prev_wake;
        prev_wake = t1;
        last_period = fstate.predictedDisplayPeriod;

        // the "game": simulation work on the main thread
        double target = std::max(0.1, nd(rng));
        // CPU time of this thread, so a preempted frame takes longer, as a game's would.
        // The inner loop keeps the clock syscall from being most of the work.
        clockid_t clk = opt.wall ? CLOCK_MONOTONIC : CLOCK_THREAD_CPUTIME_ID;
        double c0 = clock_ms(clk);
        volatile double x = 1;
        while (clock_ms(clk) - c0 < target)
            for (int i = 0; i < 1000; i++) x = x * 1.0000001 + 1e-9;
        double t2 = now_ms();
        r.cpu = t2 - t1;

        XrCompositionLayerProjectionView pv[2] = {{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
                                                  {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}};
        XrCompositionLayerProjection layer{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        const XrCompositionLayerBaseHeader* layers[1] = {(XrCompositionLayerBaseHeader*)&layer};
        uint32_t nlayers = 0;

        if (fstate.shouldRender) {
            XrView xv[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
            XrViewLocateInfo li{XR_TYPE_VIEW_LOCATE_INFO};
            li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
            li.displayTime = fstate.predictedDisplayTime;
            li.space = space;
            XrViewState vs_{XR_TYPE_VIEW_STATE};
            uint32_t nout;
            XR(xrLocateViews(sess, &li, &vs_, 2, &nout, xv));

            uint32_t ii;
            XR(xrAcquireSwapchainImage(swap, nullptr, &ii));
            XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
            wi.timeout = XR_INFINITE_DURATION;
            XR(xrWaitSwapchainImage(swap, &wi));

            int s = frame_no % RING;
            if (slot_busy[s]) collect(s);
            recs.push_back(r);
            slot_rec[s] = (long)recs.size() - 1;

            VkCommandBuffer cb_ = cbs[s];
            vkResetCommandBuffer(cb_, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cb_, &bi);
            vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 2 * s);
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = imgs[ii].image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b);
            VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            att.imageView = views[ii];
            att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo rinf{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rinf.renderArea = {{0, 0}, {ew * 2, eh}};
            rinf.layerCount = 1;
            rinf.colorAttachmentCount = 1;
            rinf.pColorAttachments = &att;
            vkCmdBeginRendering(cb_, &rinf);
            vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            for (int e = 0; e < 2; e++) {
                VkViewport v{(float)(e * ew), 0, (float)ew, (float)eh, 0, 1};
                VkRect2D sc2{{(int32_t)(e * ew), 0}, {ew, eh}};
                vkCmdSetViewport(cb_, 0, 1, &v);
                vkCmdSetScissor(cb_, 0, 1, &sc2);
                float pc[12] = {xv[e].pose.orientation.x, xv[e].pose.orientation.y, xv[e].pose.orientation.z,
                                xv[e].pose.orientation.w,
                                tanf(xv[e].fov.angleLeft), tanf(xv[e].fov.angleRight), tanf(xv[e].fov.angleUp),
                                tanf(xv[e].fov.angleDown),
                                (float)std::fmod(fstate.predictedDisplayTime * 1e-9, 3600.0),
                                opt.gpu_ms > 0 ? (float)burn : 0.f, 0, 0};
                vkCmdPushConstants(cb_, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, pc);
                vkCmdDraw(cb_, 3, 1, 0, 0);
            }
            vkCmdEndRendering(cb_);
            vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2 * s + 1);
            vkEndCommandBuffer(cb_);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb_;
            VK(vkQueueSubmit(queue, 1, &si, fences[s]));
            slot_busy[s] = true;
            XR(xrReleaseSwapchainImage(swap, nullptr));

            for (int e = 0; e < 2; e++) {
                pv[e].pose = xv[e].pose;
                pv[e].fov = xv[e].fov;
                pv[e].subImage.swapchain = swap;
                pv[e].subImage.imageRect = {{(int32_t)(e * ew), 0}, {(int32_t)ew, (int32_t)eh}};
            }
            layer.space = space;
            layer.viewCount = 2;
            layer.views = pv;
            nlayers = 1;
            frame_no++;
        } else {
            recs.push_back(r);
        }
        size_t ri = fstate.shouldRender ? (size_t)slot_rec[(frame_no - 1) % RING] : recs.size() - 1;
        double t3 = now_ms();
        recs[ri].draw = t3 - t2;

        if (toTimespec) {
            timespec ts;
            if (XR_SUCCEEDED(toTimespec(inst, fstate.predictedDisplayTime, &ts)))
                recs[ri].margin = ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6 - t3;
        }
        XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
        ei.displayTime = fstate.predictedDisplayTime;
        ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        ei.layerCount = nlayers;
        ei.layers = layers;
        XR(xrEndFrame(sess, &ei));
        recs[ri].end = now_ms() - t3;
    }

    // drain
    for (int s = 0; s < RING; s++) if (slot_busy[s]) collect(s);
    wstop = true;
    for (auto& t : workers) t.join();
    vkDeviceWaitIdle(dev);

    // report
    if (!opt.csv.empty()) {
        FILE* f = fopen(opt.csv.c_str(), "w");
        if (f) {
            fprintf(f, "t_ms,interval_ms,period_ms,wait_ms,cpu_ms,draw_ms,gpu_ms,end_ms,margin_ms\n");
            for (auto& r : recs)
                fprintf(f, "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", r.t_wake, r.interval, r.period, r.wait,
                        r.cpu, r.draw, r.gpu, r.end, r.margin);
            fclose(f);
        }
    }
    std::vector<double> iv, wt, cp, dr, gp, en, mg;
    long missed = 0, late = 0, frames = 0;
    double period = last_period * 1e-6;
    for (auto& r : recs) {
        if (r.t_wake < opt.warmup * 1e3 || r.t_wake > opt.duration * 1e3 || std::isnan(r.interval)) continue;  // skip start-up and shutdown
        frames++;
        iv.push_back(r.interval);
        wt.push_back(r.wait);
        cp.push_back(r.cpu);
        dr.push_back(r.draw);
        if (!std::isnan(r.gpu)) gp.push_back(r.gpu);
        en.push_back(r.end);
        if (!std::isnan(r.margin)) { mg.push_back(r.margin); if (r.margin < 0) late++; }
        if (r.interval > 1.5 * r.period) missed++;
    }
    double span = recs.empty() ? 0 : (std::min(recs.back().t_wake, opt.duration * 1e3) - std::max(recs.front().t_wake, opt.warmup * 1e3)) * 1e-3;
    printf("vrbench %s: %s  %ux%u per eye (scale %.2f)  cpu %.1f+-%.1f ms  gpu target %.1f ms  workers %d\n",
           opt.label.c_str(), pdp.deviceName, ew, eh, opt.scale, opt.cpu_ms, opt.cpu_sd, opt.gpu_ms, opt.workers);
    printf("  runtime period %.3f ms (%.2f Hz); frames %ld in %.1f s = %.2f fps\n", period, period > 0 ? 1e3 / period : 0, frames,
           span, span > 0 ? frames / span : 0);
    line("frame interval ms", iv);
    line("xrWaitFrame block ms", wt);
    line(opt.wall ? "cpu burn (wall) ms" : "cpu burn (elapsed) ms", cp);
    line("draw submit ms", dr);
    line("gpu ms", gp);
    line("xrEndFrame ms", en);
    line("display margin ms", mg);
    printf("  missed (interval > 1.5 periods): %ld of %ld = %.2f%%", missed, frames, frames ? 100.0 * missed / frames : 0);
    if (!mg.empty()) printf("   submitted after predicted display time: %ld", late);
    printf("\n");
    if (load0.at && load1.total > load0.total) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        double wall = load1.at - load0.at;
        printf("  load: all CPUs %.0f%% busy (vrbench itself %.0f%%), some task waiting for a CPU %.1f%% of the time, "
               "loadavg %.1f -> %.1f\n",
               100.0 * (load1.busy - load0.busy) / (load1.total - load0.total),
               100.0 * (load1.own - load0.own) / (wall * cpus), (load1.stall - load0.stall) / (wall * 10.0),
               load0.avg1, load1.avg1);
    } else {
        printf("  load: not measured (ended before the warmup was over)\n");
    }
    return 0;
}
