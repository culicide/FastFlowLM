/*!
 * Copyright (c) 2026 Xcsi.
 * \file image_core.cpp
 * \brief flux2-klein images/generations core implementation (Phase 2).
 *
 * Contract (flux2-klein roadmap Phase 2):
 *  - "prompt" required (string) — the text encoder lands in Phase 4; the
 *    engine consumes the prompt embeddings file from FLM_FLUX2_ASSETS.
 *  - "steps": optional, must be 4 (distilled Klein) — anything else is 400.
 *  - "size": optional, must be "512x512" — anything else is 400.
 *  - "n": optional, must be 1 — anything else is 400.
 *  - "seed": optional non-negative integer (default 0) — drives the MT19937
 *    randn that seeds the latents (bit-exact with torch CPU randn).
 *  - "response_format": only "b64_json".
 * The engine is lazily loaded from $FLM_FLUX2_ASSETS on first request and
 * generation is serialized on the engine mutex.
 */
#include "image_core.hpp"

#include <chrono>
#include <cstdlib>
#include <string>

#include "base64.hpp"
#include "error_model.hpp"
#include "http_guard.hpp"
#include "png_encode.hpp"

#include "../common/flux2/flux2_engine.hpp"

namespace flm::images {

void handle_generations(const nlohmann::json& request,
                        const std::function<void(const nlohmann::json&)>& send_response,
                        const std::function<bool()>& cancelled) {
    using flm::http_guard::error_body;
    const auto bad = [&send_response](const std::string& msg, const char* param) {
        send_response(error_body(msg, 400, param));
    };

    if (auto e = flm::http_guard::validate_images_generations(request)) {
        send_response(*e);
        return;
    }

    // steps: distilled Klein runs exactly 4 Euler steps.
    if (const auto it = request.find("steps"); it != request.end() && !it->is_null()) {
        if (!it->is_number_integer() || it->get<int64_t>() != 4) {
            bad("Invalid 'steps': flux2-klein:4b is distilled for exactly 4 steps.", "steps");
            return;
        }
    }

    // size: Phase 2 supports the 512x512 golden geometry only.
    if (const auto it = request.find("size"); it != request.end() && it->is_string()) {
        const std::string size = it->get<std::string>();
        if (size != "512x512") {
            bad("Invalid 'size': flux2-klein:4b currently supports \"512x512\" only.", "size");
            return;
        }
    }

    // n: one image per request for now.
    if (const auto it = request.find("n"); it != request.end() && !it->is_null()) {
        if (!it->is_number_integer() || it->get<int64_t>() != 1) {
            bad("Invalid 'n': only n=1 is supported.", "n");
            return;
        }
    }

    // seed: non-negative integer, drives the Philox-free MT19937 randn.
    std::uint64_t seed = 0;
    if (const auto it = request.find("seed"); it != request.end() && !it->is_null()) {
        if (!it->is_number_integer() || it->get<int64_t>() < 0) {
            bad("Invalid 'seed': expected a non-negative integer.", "seed");
            return;
        }
        seed = it->get<std::uint64_t>();
    }

    // prompt: validated non-empty by http_guard; encoded live when the text
    // engine is loaded (Phase 4), ignored otherwise.
    const std::string prompt = request.value("prompt", std::string{});

    if (const auto it = request.find("response_format");
        it != request.end() && it->is_string() && it->get<std::string>() != "b64_json") {
        bad("Only \"response_format\": \"b64_json\" is supported.", "response_format");
        return;
    }

    auto& engine = flm::flux2::Flux2Engine::instance();
    if (!engine.loaded()) {
        const char* assets = std::getenv("FLM_FLUX2_ASSETS");
        if (assets == nullptr || *assets == '\0') {
            send_response(flm::error_model::make_error(
                503, "flux2-klein:4b is not configured: set FLM_FLUX2_ASSETS to the assets "
                     "directory (see tools/flux2_weights/README.md)."));
            return;
        }
        try {
            engine.load(assets);
        } catch (const std::exception& e) {
            send_response(flm::error_model::make_error(500,
                                                       std::string("flux2-klein load failed: ") + e.what()));
            return;
        }
    }

    if (cancelled && cancelled()) return;

    std::vector<std::uint8_t> rgb;
    try {
        rgb = engine.generate(seed, prompt);
    } catch (const std::exception& e) {
        send_response(flm::error_model::make_error(500,
                                                   std::string("flux2-klein generation failed: ") + e.what()));
        return;
    }
    if (cancelled && cancelled()) return;

    const auto png = flm::png::encode_png_rgb(512, 512, std::span<const std::uint8_t>(rgb));
    const std::string b64 = base64::to_base64(
        std::string_view(reinterpret_cast<const char*>(png.data()), png.size()));
    nlohmann::json resp;
    resp["created"] = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    resp["data"] = nlohmann::json::array({{{"b64_json", b64}}});
    send_response(resp);
}

}  // namespace flm::images
