// flux2_vae_decode: validates the C++ fp32 VAE decoder against the golden set.
//   cmake -S src/test/flux2_vae_decode -B build-vae -DCMAKE_BUILD_TYPE=Release
//   cmake --build build-vae && ./build-vae/test_flux2_vae_decode --weights <dir> --golden <dir>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "flux2_vae.hpp"
#include "png_encode.hpp"

namespace {

std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::printf("FATAL: cannot read %s\n", path.c_str()); std::exit(2); }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::vector<float> load_bf16_as_f32(const std::string& path, size_t n) {
    auto raw = read_file(path);
    if (raw.size() != n * 2) { std::printf("FATAL: %s size %zu != %zu\n", path.c_str(), raw.size(), n * 2); std::exit(2); }
    std::vector<float> out(n);
    const auto* bits = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = flm::flux2::bf16_bits_to_f32(bits[i]);
    return out;
}

std::vector<float> load_f32(const std::string& path, size_t n) {
    auto raw = read_file(path);
    if (raw.size() != n * 4) { std::printf("FATAL: %s size %zu != %zu\n", path.c_str(), raw.size(), n * 4); std::exit(2); }
    std::vector<float> out(n);
    std::memcpy(out.data(), raw.data(), n * 4);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string weights_dir, golden_dir, latents_path;
    double min_psnr = 50.0;  // standalone VAE criterion; pass --min-psnr 37 for DiT-chained runs
    int max_png_diff_allowed = 80;  // WP3.4 chained criterion: 85
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_dir = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--latents" && i + 1 < argc) latents_path = argv[++i];  // decode custom latents (WP3.4 chaining)
        else if (a == "--min-psnr" && i + 1 < argc) min_psnr = std::atof(argv[++i]);
        else if (a == "--max-png-diff" && i + 1 < argc) max_png_diff_allowed = std::atoi(argv[++i]);
    }
    if (weights_dir.empty() || golden_dir.empty()) {
        std::printf("usage: %s --weights <flux2_vae_f32 dir> --golden <flux2_golden dir>\n", argv[0]);
        return 2;
    }
    constexpr int CH = 32, LH = 64, LW = 64, H = 512, W = 512;

    std::printf("[flux2_vae_decode] weights=%s golden=%s\n", weights_dir.c_str(), golden_dir.c_str());
    flm::flux2::VaeDecoder vae;
    auto t_load0 = std::chrono::steady_clock::now();
    vae.load(weights_dir);
    double t_load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    auto z = load_bf16_as_f32(latents_path.empty() ? golden_dir + "/latents_post_bn.bin" : latents_path,
                              static_cast<size_t>(CH) * LH * LW);
    const auto ref = load_f32(golden_dir + "/image_pt.bin", static_cast<size_t>(3) * H * W);

    std::vector<float> rgb;
    auto t0 = std::chrono::steady_clock::now();
    vae.decode(z.data(), LH, LW, rgb);
    double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    flm::flux2::VaeDecoder::to_image_01(rgb);

    double max_abs = 0.0, sum_abs = 0.0, se = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(rgb[i] - ref[i]);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
        se += d * d;
    }
    const double rmse = std::sqrt(se / ref.size());
    const double psnr = rmse > 0 ? 20.0 * std::log10(1.0 / rmse) : 999.0;

    // PNG comparison against ref_512.png (8-bit RGB)
    std::vector<std::uint8_t> png_in(static_cast<size_t>(H) * W * 3);
    for (size_t i = 0; i < static_cast<size_t>(H) * W; ++i)
        for (int c = 0; c < 3; ++c)
            png_in[i * 3 + c] = static_cast<std::uint8_t>(std::lround(rgb[static_cast<size_t>(c) * H * W + i] * 255.f));
    const auto png = flm::png::encode_png_rgb(W, H, png_in);
    std::ofstream(golden_dir + "/decoded_cpp.png", std::ios::binary).write(
        reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    int png_max_diff = 0, png_diff_px = 0;
    try {
        std::size_t rw = 0, rh = 0;
        auto ref_png_raw = read_file(golden_dir + "/ref_512.png");
        const auto ref_rgb = flm::png::decode_png_rgb(
            std::vector<std::uint8_t>(ref_png_raw.begin(), ref_png_raw.end()), rw, rh);
        if (rw != static_cast<std::size_t>(W) || rh != static_cast<std::size_t>(H)) {
            std::printf("FATAL: ref png %zux%zu != %dx%d\n", rw, rh, W, H);
            return 2;
        }
        for (size_t i = 0; i < ref_rgb.size(); ++i) {
            const int d = std::abs(static_cast<int>(ref_rgb[i]) - static_cast<int>(png_in[i]));
            if (d > png_max_diff) png_max_diff = d;
            if (d > 0) ++png_diff_px;
        }
    } catch (const std::exception& e) {
        std::printf("note: ref_512.png not comparable (%s)\n", e.what());
    }

    std::printf("  load: %.2f s | decode 512x512: %.3f s\n", t_load, t_dec);
    std::printf("  vs image_pt.bin : max|d|=%.5f mean|d|=%.6f PSNR=%.1f dB\n", max_abs, sum_abs / ref.size(), psnr);
    std::printf("  vs ref_512.png  : max|d8b|=%d/255 pixels-differing=%d/%d\n",
                png_max_diff, png_diff_px, H * W);
    const bool ok = psnr >= min_psnr && (latents_path.empty() ? max_abs <= 0.02 : true) &&
                    png_max_diff <= max_png_diff_allowed;
    std::printf("[flux2_vae_decode] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
