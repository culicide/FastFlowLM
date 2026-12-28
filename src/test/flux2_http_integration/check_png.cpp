/*!
 * Copyright (c) 2026 Xcsi.
 * \file check_png.cpp
 * \brief Compare two PNGs (RGB) pixel-wise; exit 0 if within tolerance.
 * Usage: check_png a.png b.png [max_diff_255] [mean_diff_255]
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "png_encode.hpp"

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s a.png b.png [max_diff=80] [mean_diff=3.0]\n", argv[0]);
        return 2;
    }
    const int max_allowed = argc > 3 ? std::atoi(argv[3]) : 80;
    const double mean_allowed = argc > 4 ? std::atof(argv[4]) : 3.0;
    const auto load = [](const char* p) {
        std::ifstream in(p, std::ios::binary);
        if (!in) throw std::runtime_error(std::string("cannot open ") + p);
        return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in),
                                         std::istreambuf_iterator<char>());
    };
    const auto a = load(argv[1]);
    const auto b = load(argv[2]);
    std::size_t wa = 0, ha = 0, wb = 0, hb = 0;
    const auto pa = flm::png::decode_png_rgb(std::span<const std::uint8_t>(a), wa, ha);
    const auto pb = flm::png::decode_png_rgb(std::span<const std::uint8_t>(b), wb, hb);
    if (wa != wb || ha != hb) {
        std::fprintf(stderr, "size mismatch %zux%zu vs %zux%zu\n", wa, ha, wb, hb);
        return 1;
    }
    int max_d = 0;
    double sum = 0.0;
    for (std::size_t i = 0; i < pa.size(); ++i) {
        const int d = std::abs(static_cast<int>(pa[i]) - static_cast<int>(pb[i]));
        max_d = d > max_d ? d : max_d;
        sum += d;
    }
    const double mean = sum / static_cast<double>(pa.size());
    std::printf("check_png: %zux%zu max|d|=%d/255 mean|d|=%.3f/255 (limits %d / %.3f) -> %s\n",
                wa, ha, max_d, mean, max_allowed, mean_allowed,
                (max_d <= max_allowed && mean <= mean_allowed) ? "PASS" : "FAIL");
    return (max_d <= max_allowed && mean <= mean_allowed) ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "check_png: %s\n", e.what());
    return 1;
}
