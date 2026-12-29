/*!
 * Copyright (c) 2026 Xcsi.
 * \file test_flux2_http_server.cpp
 * \brief Minimal HTTP/1.1 harness exposing POST /v1/images/generations through
 * the production core (flm::images::handle_generations) + Flux2Engine.
 *
 * The full flm server needs boost + the RyzenAI SDK; this harness keeps the
 * wire contract identical (same validation, same engine, same JSON envelope)
 * with a raw POSIX socket loop so the integration test runs in a plain
 * container. One request at a time (generation is serialized anyway).
 */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <nlohmann/json.hpp>

#include "error_model.hpp"
#include "image_core.hpp"
#include "flux2_engine.hpp"

namespace {

bool read_all(int fd, std::string& buf, std::size_t need) {
    char tmp[65536];
    while (buf.size() < need) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<std::size_t>(n));
    }
    return true;
}

void send_json(int fd, int status, const std::string& body) {
    static const std::string reason_200 = "HTTP/1.1 200 OK\r\n";
    static const std::string reason_400 = "HTTP/1.1 400 Bad Request\r\n";
    static const std::string reason_404 = "HTTP/1.1 404 Not Found\r\n";
    static const std::string reason_500 = "HTTP/1.1 500 Internal Server Error\r\n";
    static const std::string reason_503 = "HTTP/1.1 503 Service Unavailable\r\n";
    std::string head;
    switch (status) {
        case 200: head = reason_200; break;
        case 400: head = reason_400; break;
        case 404: head = reason_404; break;
        case 503: head = reason_503; break;
        default: head = reason_500; break;
    }
    head += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\nConnection: close\r\n\r\n";
    ::send(fd, head.data(), head.size(), MSG_NOSIGNAL);
    ::send(fd, body.data(), body.size(), MSG_NOSIGNAL);
}

int http_status_of(const nlohmann::json& body) {
    if (auto ev = flm::error_model::extract_error(body)) return ev->status;
    return 200;
}

}  // namespace

int main(int argc, char** argv) try {
    std::string assets;
    int port = 8181;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--assets" && i + 1 < argc) assets = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --assets DIR [--port N]\n", argv[0]);
            return 2;
        }
    }
    if (assets.empty()) {
        std::fprintf(stderr, "missing --assets\n");
        return 2;
    }
    setenv("FLM_FLUX2_ASSETS", assets.c_str(), 1);
    flm::flux2::Flux2Engine::instance().load(assets);
    std::fprintf(stderr, "[http] engine loaded from %s\n", assets.c_str());

    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        return 1;
    }
    ::listen(srv, 8);
    std::fprintf(stderr, "[http] listening on 127.0.0.1:%d\n", port);

    for (;;) {
        const int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;
        std::string buf;
        std::string header;
        while (header.find("\r\n\r\n") == std::string::npos) {
            if (!read_all(fd, buf, header.empty() ? 1 : header.size() + 1)) break;
            header = buf;
        }
        if (header.find("\r\n\r\n") == std::string::npos) { ::close(fd); continue; }
        const std::size_t body_start = header.find("\r\n\r\n") + 4;
        std::size_t content_length = 0;
        if (auto cl = header.find("Content-Length:"); cl != std::string::npos)
            content_length = std::strtoul(header.c_str() + cl + 15, nullptr, 10);
        else if (auto cl = header.find("content-length:"); cl != std::string::npos)
            content_length = std::strtoul(header.c_str() + cl + 15, nullptr, 10);
        if (!read_all(fd, buf, body_start + content_length)) { ::close(fd); continue; }

        // Request line: METHOD /path HTTP/1.1
        const std::string line0 = buf.substr(0, buf.find("\r\n"));
        const std::size_t sp1 = line0.find(' ');
        const std::string method = line0.substr(0, sp1);
        const std::string path = line0.substr(sp1 + 1, line0.find(' ', sp1 + 1) - sp1 - 1);
        const std::string body = buf.substr(body_start, content_length);

        if (method == "GET" && path == "/health") {
            send_json(fd, 200, R"({"status":"ok"})");
        } else if (method == "POST" && path == "/v1/images/generations") {
            nlohmann::json request;
            try {
                request = nlohmann::json::parse(body);
            } catch (const nlohmann::json::parse_error&) {
                send_json(fd, 400, R"({"error":{"message":"Invalid JSON body.","type":"invalid_request_error"}})");
                ::close(fd);
                continue;
            }
            nlohmann::json response;
            flm::images::handle_generations(
                request, [&response](const nlohmann::json& j) { response = j; }, {});
            const int status = http_status_of(response);
            std::fprintf(stderr, "[http] images/generations -> %d\n", status);
            send_json(fd, status, response.dump());
        } else {
            send_json(fd, 404, R"({"error":{"message":"Not found.","type":"invalid_request_error"}})");
        }
        ::close(fd);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 1;
}
