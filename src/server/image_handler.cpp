/*!
 * Copyright (c) 2026 Xcsi.
 * \file image_handler.cpp
 * \brief Image generation request handling (flux2-klein roadmap, Phase 2).
 *
 * Thin RestHandler wrapper around flm::images::handle_generations (image_core),
 * which validates the OpenAI `POST /v1/images/generations` contract and runs
 * the flux2-klein engine.
 */
#include "rest_handler.hpp"
#include "image_core.hpp"

///@brief Handle an OpenAI images/generations request.
///@param request the parsed JSON body
///@param send_response the response sink (OpenAI wire shape)
///@param cancelled optional cancellation probe
void RestHandler::handle_images_generations(const json& request,
                                            std::function<void(const json&)> send_response,
                                            std::function<bool()> cancelled) {
    flm::images::handle_generations(request, send_response, cancelled);
}
