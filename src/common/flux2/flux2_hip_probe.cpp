/**
 * \file flux2_hip_probe.cpp
 * \brief Phase 7 implementation: sysfs iGPU load probe + backend selection.
 * See flux2_hip_probe.hpp for the policy.
 */
#include "flux2_hip_probe.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>

#ifdef FLM_FLUX2_HIP
#include <hip/hip_runtime_api.h>
#endif

namespace flm::flux2::hip {
namespace {

/// Read a one-line sysfs file into `out`; false on any failure.
bool read_sysfs(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::getline(f, out);
    return !out.empty();
}

/// Locate the AMD display card exposing gpu_busy_percent. Returns the full
/// path of the busy-percent file, or empty when absent. Matches card<digits>
/// only (never cardN-output connectors) and requires vendor 0x1002, which
/// excludes ASPEED/BMC controllers; a BMC display controller without
/// gpu_busy_percent is skipped by the file check itself.
std::string scan_amd_busy_file() {
    DIR* d = opendir("/sys/class/drm");
    if (!d) return {};
    std::string found;
    struct dirent* de;
    while ((de = readdir(d)) != nullptr) {
        const char* n = de->d_name;
        if (std::strncmp(n, "card", 4) != 0) continue;
        bool digits_only = true, any = false;
        for (const char* p = n + 4; *p; ++p) {
            if (*p < '0' || *p > '9') { digits_only = false; break; }
            any = true;
        }
        if (!digits_only || !any) continue;
        const std::string base = std::string("/sys/class/drm/") + n + "/device";
        std::string vendor;
        if (!read_sysfs(base + "/vendor", vendor)) continue;
        if (vendor != "0x1002") continue;  // AMD only (skips ASPEED 0x1a03 etc.)
        std::string busy;
        if (!read_sysfs(base + "/gpu_busy_percent", busy)) continue;
        found = base + "/gpu_busy_percent";
        break;
    }
    closedir(d);
    return found;
}

std::atomic<Backend> g_attn{Backend::Cpu};
std::atomic<Backend> g_vae{Backend::Cpu};
std::atomic<bool> g_seeded{false};
std::once_flag g_scan_once;
std::string g_busy_file;  // guarded by g_scan_once / g_rescan_mtx
std::mutex g_rescan_mtx;

Backend parse_backend(const char* v) {
    if (v && *v) {
        if (std::strcmp(v, "hip") == 0) return Backend::Hip;
        if (std::strcmp(v, "cpu") == 0) return Backend::Cpu;
    }
    return Backend::Auto;
}

}  // namespace

Backend attn_backend_env() {
    static const Backend b = parse_backend(std::getenv("FLM_FLUX2_ATTN_BACKEND"));
    return b;
}

Backend vae_backend_env() {
    static const Backend b = parse_backend(std::getenv("FLM_FLUX2_VAE_BACKEND"));
    return b;
}

int gpu_busy_percent() {
    std::call_once(g_scan_once, [] { g_busy_file = scan_amd_busy_file(); });
    if (g_busy_file.empty()) return -1;
    std::string v;
    if (read_sysfs(g_busy_file, v)) {
        const int pct = std::atoi(v.c_str());
        if (pct >= 0 && pct <= 100) return pct;
        return -1;
    }
    // Card vanished (driver reload): one rescan under a lock, cheap and rare.
    {
        std::lock_guard<std::mutex> lk(g_rescan_mtx);
        g_busy_file = scan_amd_busy_file();
    }
    return -1;
}

bool igpu_free(int threshold_pct) {
    const int busy = gpu_busy_percent();
    if (busy < 0) return false;  // unknown: treat as busy, stay on CPU
    return busy < threshold_pct;
}

bool hip_available() {
#ifdef FLM_FLUX2_HIP
    static const bool ok = [] {
        int n = 0;
        if (hipGetDeviceCount(&n) != hipSuccess || n < 1) {
            std::fprintf(stderr, "[flux2] HIP: no usable device, CPU paths only\n");
            return false;
        }
        return true;
    }();
    return ok;
#else
    return false;
#endif
}

void refresh_backends() {
    const bool hip_ok = hip_available();
    const auto resolve = [&](Backend env, const char* what) {
        if (env == Backend::Hip) {
            if (!hip_ok) {
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true))
                    std::fprintf(stderr,
                                 "[flux2] %s: FLM backend=hip requested but HIP unusable, "
                                 "falling back to CPU\n",
                                 what);
                return Backend::Cpu;
            }
            return Backend::Hip;
        }
        if (env == Backend::Cpu) return Backend::Cpu;
        // auto: HIP only when usable and the iGPU is idle (Crucible co-tenant).
        return (hip_ok && igpu_free()) ? Backend::Hip : Backend::Cpu;
    };
    g_attn.store(resolve(attn_backend_env(), "attention"));
    g_vae.store(resolve(vae_backend_env(), "vae"));
    g_seeded.store(true);
    std::fprintf(stderr, "[flux2] backends: attn=%s vae=%s\n",
                 g_attn.load() == Backend::Hip ? "hip" : "cpu",
                 g_vae.load() == Backend::Hip ? "hip" : "cpu");
}

// Hot-path readers: plain loads once generate() has refreshed; the seed branch
// only fires for callers that bypass generate() (unit harnesses).
Backend attn_now() {
    if (!g_seeded.exchange(true)) refresh_backends();
    return g_attn.load();
}

Backend vae_now() {
    if (!g_seeded.exchange(true)) refresh_backends();
    return g_vae.load();
}

void demote_attn_to_cpu() { g_attn.store(Backend::Cpu); }
void demote_vae_to_cpu() { g_vae.store(Backend::Cpu); }

}  // namespace flm::flux2::hip
