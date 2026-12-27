/*!
 * Copyright (c) 2026 Xcsi.
 * \file image_handler.cpp
 * \brief Image generation request handling (flux2-klein roadmap, Phase 1 skeleton).
 *
 * Validates the OpenAI `POST /v1/images/generations` contract and answers 501
 * until the flux2-klein engine lands (Phase 2+). The PNG helper and the
 * validation are already final so Phase 2 only fills in the pipeline call.
 */
#include "rest_handler.hpp"
#include "http_guard.hpp"
#include "png_encode.hpp"
#include "base64.hpp"

///@brief Handle an OpenAI images/generations request.
///@param request the parsed JSON body
///@param send_response the response sink (OpenAI wire shape)
///@param cancelled optional cancellation probe
void RestHandler::handle_images_generations(const json& request,
                                            std::function<void(const json&)> send_response,
                                            std::function<bool()> cancelled) {
    using flm::http_guard::error_body;

    if (auto bad = flm::http_guard::validate_images_generations(request)) {
        send_response(*bad);
        return;
    }

    // Parse and normalize the parameters now so the contract is exercised by
    // tests before the engine exists.
    const std::string prompt = request.at("prompt").get<std::string>();
    std::string size = "512x512";
    if (const auto it = request.find("size"); it != request.end() && it->is_string())
        size = it->get<std::string>();
    int width = 0, height = 0;
    if (sscanf(size.c_str(), "%dx%d", &width, &height) != 2 || width <= 0 || height <= 0) {
        send_response(error_body("Invalid 'size': expected \"WxH\" with W,H > 0.", 400, "size"));
        return;
    }
    if ((width % 16) != 0 || (height % 16) != 0) {
        send_response(error_body("Invalid 'size': W and H must be multiples of 16 "
                                 "(VAE downsample x patch packing).",
                                 400, "size"));
        return;
    }
    int n = 1;
    if (const auto it = request.find("n"); it != request.end() && !it->is_null()) {
        if (!it->is_number_integer() || *it < 1 || *it > 4) {
            send_response(error_body("Invalid 'n': expected an integer in [1, 4].", 400, "n"));
            return;
        }
        n = it->get<int>();
    }
    if (const auto it = request.find("response_format");
        it != request.end() && it->is_string() && it->get<std::string>() != "b64_json") {
        send_response(error_body("Only \"response_format\": \"b64_json\" is supported.", 400,
                                 "response_format"));
        return;
    }
    if (cancelled && cancelled()) return;

    // Phase 2 replaces this block with: ensure_flux2_model_loaded(); pipeline
    // run (text encoder -> 4-step Euler DiT -> BN denorm -> VAE decode); then
    // per image: flm::png::encode_png_rgb + base64::to_base64 into the
    // {"created":...,"data":[{"b64_json":...}]} envelope.
    (void)prompt;
    (void)width;
    (void)height;
    (void)n;
    send_response(flm::error_model::make_error(
        501, "Image generation (flux2-klein:4b) is not implemented yet: "
             "Phase 1 of the flux2-klein roadmap ships validation only "
             "(see docs/flux2-klein-plan.md)."));
}
