/*!
 * Copyright (c) 2026 Xcsi.
 * \file image_core.hpp
 * \brief flux2-klein images/generations core (free function, testable without
 * the full RestHandler). See image_core.cpp for the contract.
 */
#ifndef FLM_SERVER_IMAGE_CORE_HPP
#define FLM_SERVER_IMAGE_CORE_HPP

#include <functional>
#include <nlohmann/json.hpp>

namespace flm::images {

/// Handle POST /v1/images/generations for flux2-klein:4b (Phase 2).
/// Validates the OpenAI contract (prompt required; steps must be 4; size must
/// be 512x512; n must be 1; seed an optional non-negative integer), then runs
/// the Flux2Engine pipeline and answers {"created",...,"data":[{"b64_json"}]}.
/// Errors use the flm::error_model envelope with the HTTP status in code.
void handle_generations(const nlohmann::json& request,
                        const std::function<void(const nlohmann::json&)>& send_response,
                        const std::function<bool()>& cancelled = {});

}  // namespace flm::images

#endif  // FLM_SERVER_IMAGE_CORE_HPP
