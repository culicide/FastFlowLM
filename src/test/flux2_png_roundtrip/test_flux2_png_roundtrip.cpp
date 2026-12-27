// flux2_png_roundtrip: validates the PNG path used by /v1/images/generations.
// No NPU, no XRT, no Boost: builds and runs on macOS/Linux CI as well as Windows.
//   cmake -S src/test/flux2_png_roundtrip -B build-flux2-png && cmake --build build-flux2-png && ctest --test-dir build-flux2-png
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include "png_encode.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what);
        ++failures;
    }
}

/// Deterministic pseudo-random RGB frame (LCG, fixed seed): gradient + texture.
std::vector<std::uint8_t> make_frame(std::size_t w, std::size_t h) {
    std::vector<std::uint8_t> rgb(w * h * 3);
    std::uint32_t s = 0xC0FFEEu;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            s = s * 1664525u + 1013904223u;
            const std::size_t i = (y * w + x) * 3;
            rgb[i + 0] = static_cast<std::uint8_t>(x & 0xFF);
            rgb[i + 1] = static_cast<std::uint8_t>(y & 0xFF);
            rgb[i + 2] = static_cast<std::uint8_t>((s >> 24) & 0xFF);
        }
    }
    return rgb;
}

void roundtrip(std::size_t w, std::size_t h) {
    const auto rgb = make_frame(w, h);
    const auto png = flm::png::encode_png_rgb(w, h, rgb);
    check(!png.empty(), "encode produced bytes");
    check(png.size() < 8 && png[0] == 0x89 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G' ||
              (png.size() > 8 && png[0] == 0x89 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G'),
          "PNG magic header");
    std::size_t dw = 0, dh = 0;
    const auto back = flm::png::decode_png_rgb(png, dw, dh);
    check(dw == w && dh == h, "decoded dimensions match");
    check(back.size() == rgb.size(), "decoded size matches");
    check(back == rgb, "decoded pixels bit-identical to input");
    std::printf("  ok: %zux%zu -> %zu bytes PNG, bit-exact roundtrip\n", w, h, png.size());
}

void expect_throw(bool cond, const char* what) {
    check(cond, what);
}

}  // namespace

int main() {
    std::printf("[flux2_png_roundtrip]\n");
    roundtrip(16, 16);
    roundtrip(512, 512);
    roundtrip(1024, 768);

    try {
        flm::png::encode_png_rgb(0, 0, {});
        expect_throw(false, "empty image must throw");
    } catch (const std::invalid_argument&) {
        expect_throw(true, "empty image throws");
    }
    try {
        const std::vector<std::uint8_t> short_buf(3 * 16 * 16 - 1);
        flm::png::encode_png_rgb(16, 16, short_buf);
        expect_throw(false, "short buffer must throw");
    } catch (const std::invalid_argument&) {
        expect_throw(true, "short buffer throws");
    }
    try {
        const std::vector<std::uint8_t> junk{1, 2, 3, 4};
        std::size_t w = 0, h = 0;
        flm::png::decode_png_rgb(junk, w, h);
        expect_throw(false, "junk input must throw");
    } catch (const std::runtime_error&) {
        expect_throw(true, "junk decode throws");
    }

    if (failures) {
        std::printf("[flux2_png_roundtrip] FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("[flux2_png_roundtrip] PASS\n");
    return 0;
}
