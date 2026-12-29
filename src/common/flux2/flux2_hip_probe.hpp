/**
 * \file flux2_hip_probe.hpp
 * \brief Phase 7: iGPU load probe and HIP/CPU backend selection for flux2.
 *
 * Pure sysfs + environment code: no HIP runtime dependency in this TU unless
 * the build enabled FLM_FLUX2_HIP (then hip_available() asks the runtime).
 *
 * Selection policy (resolved once per generate() call in refresh_backends(),
 * never in the hot loop):
 *   FLM_FLUX2_ATTN_BACKEND=auto|hip|cpu   (default auto)
 *   FLM_FLUX2_VAE_BACKEND=auto|hip|cpu    (default auto)
 * auto = HIP when the runtime is usable AND gpu_busy_percent() < threshold
 * (Crucible or any other iGPU tenant keeps the DiT attention on the CPU
 * AVX-512 path). Unknown busy state counts as busy: stay on CPU.
 */
#pragma once

namespace flm::flux2::hip {

enum class Backend { Auto, Hip, Cpu };

/// Parsed once from the environment (static).
Backend attn_backend_env();
Backend vae_backend_env();

/// AMD iGPU busy percent via /sys/class/drm/card*/device/gpu_busy_percent,
/// filtered on vendor 0x1002 (skips ASPEED/BMC controllers). Two small file
/// reads after the first scan: well under 100 us. -1 when unknown.
int gpu_busy_percent();

/// True when the iGPU is idle enough to offload to (busy < threshold_pct).
bool igpu_free(int threshold_pct = 20);

/// HIP runtime usable: compiled with FLM_FLUX2_HIP and >= 1 device answers.
/// Cached after the first call.
bool hip_available();

/// Re-evaluate the effective backends. Call at the start of generate() and
/// before the DiT loop, never per block.
void refresh_backends();

/// Effective backend for the current generate() call.
Backend attn_now();
Backend vae_now();

/// A HIP call failed (error or OOM): demote attention to CPU for the rest of
/// this generate() instead of retrying on every block.
void demote_attn_to_cpu();

/// Same for the VAE.
void demote_vae_to_cpu();

}  // namespace flm::flux2::hip
