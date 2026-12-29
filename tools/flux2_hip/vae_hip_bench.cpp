// Phase 7 bench: steady-state VAE decode time (first call includes HIP setup).
#include "flux2_vae.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s <vae weights dir> [latents.bin]\n", argv[0]); return 2; }
    const std::string wdir = argv[1];
    const std::string lat = argc > 2 ? argv[2] : "";
    flm::flux2::VaeDecoder vae;
    vae.load(wdir);
    std::vector<float> z(static_cast<size_t>(32) * 64 * 64, 0.01f);
    if (!lat.empty()) {
        std::ifstream f(lat, std::ios::binary);
        std::vector<char> raw(static_cast<size_t>(32) * 64 * 64 * 2);
        f.read(raw.data(), static_cast<std::streamsize>(raw.size()));
        for (size_t i = 0; i < z.size(); ++i) {  // bf16 -> f32
            const std::uint16_t u =
                static_cast<std::uint8_t>(raw[2 * i]) |
                (static_cast<std::uint8_t>(raw[2 * i + 1]) << 8);
            const std::uint32_t w32 = static_cast<std::uint32_t>(u) << 16;
            float v;
            std::memcpy(&v, &w32, 4);
            z[i] = v;
        }
    }
    std::vector<float> rgb;
    for (int r = 0; r < 4; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        vae.decode(z.data(), 64, 64, rgb);
        std::printf("decode %d: %.3f s\n", r,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return 0;
}
