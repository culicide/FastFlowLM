/*!
 * Copyright (c) 2026 Xcsi.
 * \file png_encode.hpp
 * \brief PNG encoding helpers for image generation responses (vendored lodepng).
 */
#ifndef FLM_SERVER_PNG_ENCODE_HPP
#define FLM_SERVER_PNG_ENCODE_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "lodepng/lodepng.h"

namespace flm::png {

/// Encode an 8-bit RGB (3 bytes per pixel, row-major) buffer as a PNG byte stream.
/// Throws std::runtime_error on encoder failure. Phase 1 of the flux2-klein roadmap
/// keeps the whole image in memory: 512x512 -> ~150 KB PNG, no streaming needed.
inline std::vector<std::uint8_t> encode_png_rgb(std::size_t width, std::size_t height,
                                                std::span<const std::uint8_t> rgb) {
    if (width == 0 || height == 0)
        throw std::invalid_argument("encode_png_rgb: empty image");
    if (rgb.size() != width * height * 3)
        throw std::invalid_argument("encode_png_rgb: rgb buffer must be width*height*3 bytes");
    std::vector<std::uint8_t> out;
    const unsigned err = lodepng::encode(out, rgb.data(),
                                         static_cast<unsigned>(width), static_cast<unsigned>(height),
                                         LCT_RGB);
    if (err)
        throw std::runtime_error(std::string("encode_png_rgb: lodepng failed: ") + lodepng_error_text(err));
    return out;
}

/// Decode a PNG byte stream to 8-bit RGB. Used by tests and (Phase 5) image editing input.
inline std::vector<std::uint8_t> decode_png_rgb(const std::span<const std::uint8_t> png_bytes,
                                                std::size_t& width, std::size_t& height) {
    unsigned w = 0, h = 0;
    std::vector<std::uint8_t> out;
    const unsigned err = lodepng::decode(out, w, h, png_bytes.data(), png_bytes.size(), LCT_RGB);
    if (err)
        throw std::runtime_error(std::string("decode_png_rgb: lodepng failed: ") + lodepng_error_text(err));
    width = w;
    height = h;
    return out;
}

}  // namespace flm::png

#endif  // FLM_SERVER_PNG_ENCODE_HPP
