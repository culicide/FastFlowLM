// flux2_npu_engine.cpp — see flux2_npu_engine.hpp.
// Proven patterns from tools/flux2_npu/block_npu.cpp / block2_npu.cpp (WP3.3).
// Compiled only when the NPU backend is enabled (see FLM_FLUX2_NPU in
// src/CMakeLists.txt); every caller is guarded by the same define.
#ifdef FLM_FLUX2_NPU
#include "flux2_npu_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "npu_utils/npu_utils.hpp"
#include "AttentionRumtimeSequence.hpp"
#include "pack_bfp16.hpp"
#include "seq_gen.hpp"

namespace flm::flux2 {
namespace {

using bf16 = std::uint16_t;
constexpr int kHeads = 24, kDH = 128;

inline bf16 f2bf(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    x += 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<bf16>(x >> 16);
}
inline float bf2f(bf16 u) {
    std::uint32_t x = static_cast<std::uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

/// pack_x straight from fp32 activations (WP5.3): bf16 conversion fused into
/// the block loop — no intermediate m_pad*K buffer (saves an alloc + two
/// memory passes per GEMM).
void pack_x_f32(uint8_t* dst, const float* x, int M, int m_pad, int K) {
    const int KC = K / 128;
#pragma omp parallel for
    for (int r = 0; r < m_pad; r++) {
        bf16 blk[8];
        for (int k8 = 0; k8 < K / 8; k8++) {
            const int kc = k8 / 16, kt = k8 % 16;
            uint8_t* o = dst + (((size_t)(r / 16) * KC + kc) * bfp16_gemm::X_BLOCK_WORDS * 4) +
                         kt * 144 + ((r % 16) / 8) * 72 + (r % 8) * 9;
            if (r < M) {
                const float* s = x + static_cast<size_t>(r) * K + 8 * k8;
                for (int j = 0; j < 8; ++j) blk[j] = f2bf(s[j]);
                pack_bfp16::encode_block(o, blk);
            } else std::memset(o, 0, 9);
        }
    }
}

/// bf16-bits -> fp32 row (WP5.3): the shift is one vpmovzxwd+vpslld per 16.
void bf2f_row(const bf16* src, float* dst, int n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        const __m512i v = _mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm512_storeu_ps(dst + i,
                         _mm512_castsi512_ps(_mm512_slli_epi32(v, 16)));
    }
#endif
    for (; i < n; ++i) dst[i] = bf2f(src[i]);
}

void pack_w(uint8_t* dst, const bf16* w, int N, int K) {
    const int KC = K / 128;
    const size_t half_bytes = bfp16_gemm::W_HALF_WORDS * 4;
#pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const int nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4,
                  j = (n / 8) % 2, c8 = n % 8;
        for (int kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * half_bytes;
            for (int kt = 0; kt < 16; kt++)
                pack_bfp16::encode_block(chunk + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9,
                                         &w[(size_t)n * K + kc * 128 + kt * 8]);
            std::memset(chunk + 9216 + 2 * (n % 64), 0, 2);  // Klein has no bias
        }
    }
}

struct GemmApp {
    npu_app app;
    bfp16_gemm::call_t call;
    // Persistent BOs: sizes are fully determined by the app key (R,K,N), so
    // create/destroy per call was pure XRT overhead (~30 ms/step measured).
    using BOU8 = decltype(std::declval<npu_app&>().create_bo_buffer<uint8_t>(0));
    using BOU16 = decltype(std::declval<npu_app&>().create_bo_buffer<bf16>(0));
    std::optional<BOU8> bx, bw;
    std::optional<BOU16> by;
    GemmApp(npu_app_manager* mgr, int R, int K, int N, bool stream)
        : app(mgr->create_app()), call{static_cast<uint32_t>(R), static_cast<uint32_t>(K / 128),
                                       static_cast<uint32_t>(N / 1024), static_cast<uint32_t>(N), 0} {
        call.stream = stream;
        bfp16_gemm::gen_gemm(app.seq(), call);
        bx.emplace(app.create_bo_buffer<uint8_t>(bfp16_gemm::x_bytes(R * 256, K)));
        bw.emplace(app.create_bo_buffer<uint8_t>(bfp16_gemm::w_bytes(N, K)));
        by.emplace(app.create_bo_buffer<bf16>(static_cast<size_t>(R) * 256 * N));
    }
};

struct WEnt {
    std::vector<uint8_t> packed;  // full [N,K] packed layout (owned)
    const uint8_t* ext = nullptr; // or: pointer into the mmap'd packv1.bin cache
    std::size_t bytes_ = 0;
    int N = 0, K = 0;
    const uint8_t* data() const { return ext ? ext : packed.data(); }
};

// --- sentinel pointers (WP5.2) ----------------------------------------------
// Registered weights are keyed by a never-dereferenceable pointer so the fp32
// source can be freed right after packing. A CPU fallback must never receive
// one; linear_f checks flux2_npu_is_sentinel() and throws instead.
constexpr std::uintptr_t kSentBase = 0xF10E00000000ull;
std::atomic<std::uintptr_t> g_sent_next{kSentBase};
const float* new_sentinel() {
    return reinterpret_cast<const float*>(g_sent_next.fetch_add(64));
}

// --- packed-weights disk cache (WP5.2) --------------------------------------
// <dir>/packv1.bin: FLP1 header + entries {name,N,K,bytes,data}; validated
// against weights.bin mtime+size. Hit = mmap, zero copy. Miss = fresh pack,
// cache_end() writes the file for the next start.
struct PackCache {
    struct Key {
        std::string name; int N, K;
        bool operator<(const Key& o) const {
            return std::tie(name, N, K) < std::tie(o.name, o.N, o.K);
        }
    };
    struct Entry { uint64_t off, bytes; };
    bool active = false, valid = false;
    std::string path, dir;
    const uint8_t* base = nullptr;
    uint64_t fsize = 0;
    std::map<Key, Entry> idx;
    struct Rec { std::string name; int N, K; const uint8_t* data; uint64_t bytes; };
    std::vector<Rec> recs;  // packed during this phase (miss path)
};
PackCache g_cache;

constexpr char kPackMagic[4] = {'F', 'L', 'P', '1'};

bool load_file_stat(const std::string& f, uint64_t& mtime_ns, uint64_t& size) {
    struct stat st;
    if (::stat(f.c_str(), &st) != 0) return false;
    mtime_ns = static_cast<uint64_t>(st.st_mtim.tv_sec) * 1000000000ull + st.st_mtim.tv_nsec;
    size = static_cast<uint64_t>(st.st_size);
    return true;
}

void cache_parse(PackCache& c) {
    // entry: u32 nlen | u32 N | u32 K | u32 pad | u64 bytes | name | data
    uint64_t pos = 32;  // after header (magic, mtime, size, count)
    while (pos + 24 <= c.fsize) {
        const uint8_t* p = c.base + pos;
        uint32_t nlen, N, K;
        uint64_t bytes;
        std::memcpy(&nlen, p, 4);
        std::memcpy(&N, p + 4, 4);
        std::memcpy(&K, p + 8, 4);
        std::memcpy(&bytes, p + 16, 8);
        if (nlen == 0 || nlen > 256 || pos + 24 + nlen + bytes > c.fsize) break;
        c.idx[PackCache::Key{std::string(reinterpret_cast<const char*>(p + 24), nlen),
                             static_cast<int>(N), static_cast<int>(K)}] =
            {pos + 24 + nlen, bytes};
        pos += 24 + nlen + bytes;
    }
}

struct Engine {
    xrt::device dev{0};
    npu_xclbin_manager mgr{npu_device::device_npu2, &dev, false};
    npu_app_manager* gm = nullptr;
    npu_app_manager* am = nullptr;
    std::unordered_map<const float*, WEnt> by_ptr;
    std::unordered_map<uint64_t, WEnt> by_id;
    uint64_t next_id = 1;
    std::map<std::tuple<const float*, const float*, const float*>, WEnt> fused3;
    std::mutex mu;
    std::map<std::tuple<int, int, int, bool>, std::unique_ptr<GemmApp>> apps;


    GemmApp* get_app(int R, int K, int N, bool stream) {
        std::lock_guard<std::mutex> lk(mu);
        auto key = std::make_tuple(R, K, N, stream);
        auto it = apps.find(key);
        if (it != apps.end()) return it->second.get();
        auto up = std::make_unique<GemmApp>(gm, R, K, N, stream);
        auto* raw = up.get();
        apps[key] = std::move(up);
        return raw;
    }
};

Engine* g_eng = nullptr;
std::once_flag g_once;
bool g_init_ok = false;

int env_int(const char* n, int d) {
    const char* e = std::getenv(n);
    return e && *e ? std::atoi(e) : d;
}

void lazy_init() {
    const char* gx = std::getenv("FLM_FLUX2_NPU_GEMM_XCLBIN");
    // Auto-detect when unset: NPU is on if accel0 exists and a gemm xclbin is given.
    int want = env_int("FLM_FLUX2_NPU", -1);
    if (want < 0) want = (gx && ::access("/dev/accel/accel0", F_OK) == 0) ? 1 : 0;
    if (want != 1) return;
    if (!gx) {
        std::fprintf(stderr, "flux2_npu: FLM_FLUX2_NPU_GEMM_XCLBIN required\n");
        return;
    }
    const char* ax = std::getenv("FLM_FLUX2_NPU_ATTN_XCLBIN");  // optional: attn kernel is opt-in
    try {
        g_eng = new Engine();
        g_eng->gm = g_eng->mgr.register_xclbin(gx);
        if (ax) g_eng->am = g_eng->mgr.register_xclbin(ax);
        g_init_ok = true;
        std::fprintf(stderr, "flux2_npu: engine active (gemm=%s attn=%s)\n", gx, ax ? ax : "cpu");
    } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "[WARN] flux2_npu: NPU unavailable, falling back to CPU (%s)\n", e.what());
        g_eng = nullptr;
    }
}

}  // namespace

bool flux2_npu_init(const std::string&, const std::string&) {
    std::call_once(g_once, lazy_init);
    return g_init_ok;
}

bool flux2_npu_active() {
    std::call_once(g_once, lazy_init);
    return g_init_ok;
}

bool gemm_core(const WEnt& ent, const float* A, int M, int N, int K, float* out);  // fwd

static bool pack_went(WEnt& ent, const float* w, int N, int K) {
    if (N % 1024 != 0 || K % 128 != 0) {
        std::fprintf(stderr, "flux2_npu: reject weight N=%d K=%d\n", N, K);
        return false;  // kernel constraints -> CPU fallback
    }
    const int kc = K / 128;
    if (kc > 24 && kc % 4 != 0) {
        std::fprintf(stderr, "flux2_npu: reject weight N=%d K=%d (kc=%d)\n", N, K, kc);
        return false;
    }
    std::vector<bf16> wb(static_cast<size_t>(N) * K);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = f2bf(w[i]);
    ent.N = N;
    ent.K = K;
    ent.packed.resize(bfp16_gemm::w_bytes(N, K));
    ent.bytes_ = ent.packed.size();
    pack_w(ent.packed.data(), wb.data(), N, K);
    return true;
}

const float* flux2_npu_register_weight(const std::string& name, const float* w, int N, int K) {
    if (!flux2_npu_active()) return nullptr;
    WEnt ent;
    if (!pack_went(ent, w, N, K)) return nullptr;
    const float* sent = new_sentinel();
    if (g_cache.active) g_cache.recs.push_back({name, N, K, nullptr, ent.bytes_});
    std::lock_guard<std::mutex> lk(g_eng->mu);
    auto it = g_eng->by_ptr.emplace(sent, std::move(ent)).first;
    if (g_cache.active) g_cache.recs.back().data = it->second.data();
    return sent;
}

std::uint64_t flux2_npu_register_weight_ex(const std::string& name, const float* w, int N, int K) {
    if (!flux2_npu_active()) return 0;
    WEnt ent;
    if (!pack_went(ent, w, N, K)) return 0;
    if (g_cache.active) g_cache.recs.push_back({name, N, K, nullptr, ent.bytes_});
    std::lock_guard<std::mutex> lk(g_eng->mu);
    const std::uint64_t id = g_eng->next_id++;
    auto it = g_eng->by_id.emplace(id, std::move(ent)).first;
    if (g_cache.active) g_cache.recs.back().data = it->second.data();
    return id;
}

// --- disk cache entry points -------------------------------------------------
void flux2_npu_cache_begin(const std::string& dir) {
    if (!flux2_npu_active()) return;
    g_cache = PackCache{};
    g_cache.active = true;
    g_cache.dir = dir;
    uint64_t mtime = 0, size = 0;
    if (!load_file_stat(dir + "/weights.bin", mtime, size)) return;
    g_cache.path = dir + "/packv1.bin";
    struct stat st;
    if (::stat(g_cache.path.c_str(), &st) != 0) return;
    const int fd = ::open(g_cache.path.c_str(), O_RDONLY);
    if (fd < 0) return;
    void* base = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) return;
    const uint8_t* p = static_cast<const uint8_t*>(base);
    uint64_t cm = 0, cs = 0;
    if (st.st_size < 32 || std::memcmp(p, kPackMagic, 4) != 0) {
        ::munmap(base, static_cast<size_t>(st.st_size));
        return;
    }
    std::memcpy(&cm, p + 4, 8);
    std::memcpy(&cs, p + 12, 8);
    if (cm != mtime || cs != size) {  // weights.bin changed: rebuild
        ::munmap(base, static_cast<size_t>(st.st_size));
        return;
    }
    g_cache.base = p;
    g_cache.fsize = static_cast<uint64_t>(st.st_size);
    g_cache.valid = true;
    cache_parse(g_cache);
    std::fprintf(stderr, "flux2_npu: pack cache hit %s (%zu entries)\n", g_cache.path.c_str(),
                 g_cache.idx.size());
}

bool flux2_npu_cache_lookup(const std::string& name, int N, int K) {
    return g_cache.valid && g_cache.idx.count(PackCache::Key{name, N, K}) > 0;
}

static WEnt cached_went(const std::string& name, int N, int K) {
    const auto it = g_cache.idx.find(PackCache::Key{name, N, K});
    WEnt ent;
    ent.ext = g_cache.base + it->second.off;
    ent.bytes_ = it->second.bytes;
    ent.N = N;
    ent.K = K;
    return ent;
}

const float* flux2_npu_register_cached(const std::string& name, int N, int K) {
    if (!g_cache.valid || !flux2_npu_cache_lookup(name, N, K)) return nullptr;
    const float* sent = new_sentinel();
    std::lock_guard<std::mutex> lk(g_eng->mu);
    g_eng->by_ptr.emplace(sent, cached_went(name, N, K));
    return sent;
}

std::uint64_t flux2_npu_register_cached_id(const std::string& name, int N, int K) {
    if (!g_cache.valid || !flux2_npu_cache_lookup(name, N, K)) return 0;
    std::lock_guard<std::mutex> lk(g_eng->mu);
    const std::uint64_t id = g_eng->next_id++;
    g_eng->by_id.emplace(id, cached_went(name, N, K));
    return id;
}

void flux2_npu_cache_end() {
    if (!g_cache.active) return;
    if (!g_cache.valid && !g_cache.recs.empty()) {
        uint64_t mtime = 0, size = 0;
        load_file_stat(g_cache.dir + "/weights.bin", mtime, size);
        std::ofstream out(g_cache.path, std::ios::binary | std::ios::trunc);
        if (out) {
            char hdr[32] = {0};
            std::memcpy(hdr, kPackMagic, 4);
            std::memcpy(hdr + 4, &mtime, 8);
            std::memcpy(hdr + 12, &size, 8);
            const uint64_t count = g_cache.recs.size();
            std::memcpy(hdr + 20, &count, 8);
            out.write(hdr, 32);
            for (const auto& r : g_cache.recs) {
                char ehdr[24] = {0};
                const uint32_t nlen = static_cast<uint32_t>(r.name.size());
                std::memcpy(ehdr, &nlen, 4);
                const int32_t N = r.N, K = r.K;
                std::memcpy(ehdr + 4, &N, 4);
                std::memcpy(ehdr + 8, &K, 4);
                std::memcpy(ehdr + 16, &r.bytes, 8);
                out.write(ehdr, 24);
                out.write(r.name.data(), nlen);
                out.write(reinterpret_cast<const char*>(r.data), static_cast<std::streamsize>(r.bytes));
            }
            out.close();
            std::fprintf(stderr, "flux2_npu: pack cache written %s (%zu entries)\n",
                         g_cache.path.c_str(), g_cache.recs.size());
        } else {
            std::fprintf(stderr, "flux2_npu: pack cache write FAILED %s\n", g_cache.path.c_str());
        }
    }
    // keep the mmap alive: registered entries still point into it
    g_cache.active = false;
    g_cache.recs.clear();
}

bool flux2_npu_is_sentinel(const float* p) {
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(p);
    return u >= kSentBase && u < g_sent_next.load();
}

bool flux2_npu_gemm_h(std::uint64_t handle, const float* A, int M, float* out) {
    if (!g_init_ok || !handle) return false;
    WEnt* ent = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_eng->mu);
        auto it = g_eng->by_id.find(handle);
        if (it == g_eng->by_id.end()) return false;
        ent = &it->second;
    }
    return gemm_core(*ent, A, M, ent->N, ent->K, out);
}

bool gemm_core(const WEnt& ent, const float* A, int M, int N, int K, float* out) {
    if (M < 256) return false;  // tiny GEMMs stay on CPU
    static const bool g_gemm_timing = std::getenv("FLM_NPU_GEMM_TIMING") != nullptr;
    static std::atomic<double> t_packA{0}, t_copyx{0}, t_copyw{0}, t_run{0}, t_out{0};
    static std::atomic<long> n_calls{0};
    const auto gt0 = std::chrono::steady_clock::now();
    const auto gms = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    };
    const int m_pad = (M + 255) / 256 * 256;
    const int kc = K / 128;
    const bool stream = kc > 24;
    // row chunking: stream mode needs kc*R <= 256
    int R_max = m_pad / 256;
    if (stream) R_max = std::min(R_max, 256 / kc);
    // N chunking: y-stride constraint N <= 8192 per call
    std::vector<std::pair<int, int>> nchunks;
    for (int n0 = 0; n0 < N;) {
        int n = std::min(8192, N - n0);
        if (N - n < 1024) n = N - n0;  // avoid sub-1024 tail
        nchunks.emplace_back(n0, n);
        n0 += n;
    }
    // Pack A once (bf16 grid); shared across n-chunks and reused by the next
    // call on the same activation (q/k/v, gate/up bursts) via a fingerprint.
    static const float* cA = nullptr;
    static int cM = 0, cK = 0;
    static uint64_t cfp = 0;
    static std::vector<uint8_t> cbuf;
    auto fingerprint = [](const float* p, size_t n) {
        uint64_t h = 1469598103934665603ull;
        const size_t st = std::max<size_t>(1, n / 64);
        for (size_t i = 0; i < n; i += st) {
            uint32_t u; std::memcpy(&u, &p[i], 4);
            h = (h ^ u) * 1099511628211ull;
        }
        return h;
    };
    const uint64_t fp = fingerprint(A, (size_t)M * K);
    if (cA != A || cM != m_pad || cK != K || cfp != fp) {
        cbuf.resize(bfp16_gemm::x_bytes(m_pad, K));
        pack_x_f32(cbuf.data(), A, M, m_pad, K);
        cA = A; cM = m_pad; cK = K; cfp = fp;
    }
    const double gt_pack = g_gemm_timing ? gms(gt0) : 0.0;

    const size_t w_nb_bytes = static_cast<size_t>(8) * kc * 2 * (bfp16_gemm::W_HALF_WORDS * 4);
    const size_t xfull = bfp16_gemm::x_bytes(m_pad, K);
    for (int r0 = 0; r0 < m_pad; r0 += R_max * 256) {
        const int rows = std::min(R_max * 256, m_pad - r0);
        const int R = rows / 256;
        // packed layout is contiguous per 16-row block: slice the cached buffer
        const uint8_t* xchunk = cbuf.data() +
                                (size_t)(r0 / 16) * kc * (bfp16_gemm::X_BLOCK_WORDS * 4);
        const size_t xbytes = std::min(xfull - (size_t)(r0 / 16) * kc * (bfp16_gemm::X_BLOCK_WORDS * 4),
                                       (size_t)rows * (kc * 128) * 9 / 8);
        for (auto [n0, n] : nchunks) {
            GemmApp* ga = g_eng->get_app(R, K, n, stream);
            auto* bx = &*ga->bx;
            auto* bw = &*ga->bw;
            auto* by = &*ga->by;
            const double tx0 = g_gemm_timing ? gms(gt0) : 0.0;
            std::memcpy(bx->data(), xchunk, xbytes);
            // packed layout is contiguous per nb block: slice [n0/1024, (n0+n)/1024)
            const double tx1 = g_gemm_timing ? gms(gt0) : 0.0;
            std::memcpy(bw->data(), ent.data() + w_nb_bytes * (n0 / 1024), bw->size());
            std::fill(by->data(), by->data() + static_cast<size_t>(rows) * n, bf16{0});
            bx->sync_to_device();
            bw->sync_to_device();
            by->sync_to_device();
            const double tr0 = g_gemm_timing ? gms(gt0) : 0.0;
            auto run = ga->app.create_run(*by, *bx, *bw);
            run.start();
            if (run.wait(std::chrono::milliseconds(30000)) != ERT_CMD_STATE_COMPLETED) {
                std::fprintf(stderr, "flux2_npu: gemm run failed (M=%d N=%d K=%d)\n", M, N, K);
                return false;
            }
            by->sync_from_device();
            const double tr1 = g_gemm_timing ? gms(gt0) : 0.0;
            const int rreal = std::min(rows, M - r0);
#pragma omp parallel for schedule(static)
            for (int r = 0; r < rreal; ++r)
                bf2f_row(by->data() + static_cast<size_t>(r) * n,
                         out + static_cast<size_t>(r0 + r) * N + n0, n);
            if (g_gemm_timing) {
                t_copyx += tx1 - tx0; t_copyw += tr0 - tx1; t_run += tr1 - tr0;
                t_out += gms(gt0) - tr1;
            }
        }
    }
    if (g_gemm_timing) {
        t_packA += gt_pack;
        if (++n_calls % 64 == 0)
            std::fprintf(stderr, "[gemmtiming] packA=%.2fs copyx=%.2fs copyw=%.2fs run=%.2fs out=%.2fs\n",
                         t_packA.load(), t_copyx.load(), t_copyw.load(), t_run.load(), t_out.load());
    }
    return true;
}



bool flux2_npu_gemm(const float* A, int M, const float* W, int N, int K, float* out) {
    if (!g_init_ok) return false;
    WEnt* ent = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_eng->mu);
        auto it = g_eng->by_ptr.find(W);
        if (it == g_eng->by_ptr.end()) return false;
        ent = &it->second;
    }
    return gemm_core(*ent, A, M, N, K, out);
}

bool flux2_npu_gemm_fused3(const float* A, int M, const float* W1, const float* W2, const float* W3,
                           int N, int K, float* o1, float* o2, float* o3) {
    if (!g_init_ok) return false;
    const WEnt* fe = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_eng->mu);
        auto i1 = g_eng->by_ptr.find(W1), i2 = g_eng->by_ptr.find(W2), i3 = g_eng->by_ptr.find(W3);
        if (i1 == g_eng->by_ptr.end() || i2 == g_eng->by_ptr.end() || i3 == g_eng->by_ptr.end())
            return false;
        if (i1->second.K != K || i2->second.K != K || i3->second.K != K) return false;
        if (i1->second.N != N || i2->second.N != N || i3->second.N != N) return false;
        auto key = std::make_tuple(W1, W2, W3);
        auto fit = g_eng->fused3.find(key);
        if (fit == g_eng->fused3.end()) {
            // packed layout is contiguous per 1024-row block: plain concatenation
            WEnt f;
            f.N = 3 * N;
            f.K = K;
            f.packed.reserve(i1->second.bytes_ + i2->second.bytes_ + i3->second.bytes_);
            for (const WEnt* e : {&i1->second, &i2->second, &i3->second})
                f.packed.insert(f.packed.end(), e->data(), e->data() + e->bytes_);
            f.bytes_ = f.packed.size();
            fit = g_eng->fused3.emplace(key, std::move(f)).first;
            std::fprintf(stderr, "flux2_npu: fused qkv N=%d K=%d (1 GEMM for 3 projections)\n", 3 * N, K);
        }
        fe = &fit->second;  // std::map: pointer-stable
    }
    static std::vector<float> tmp;
    tmp.resize(static_cast<size_t>(M) * 3 * N);
    if (!gemm_core(*fe, A, M, 3 * N, K, tmp.data())) return false;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const float* src = tmp.data() + static_cast<size_t>(r) * 3 * N;
        std::memcpy(o1 + static_cast<size_t>(r) * N, src, N * sizeof(float));
        std::memcpy(o2 + static_cast<size_t>(r) * N, src + N, N * sizeof(float));
        std::memcpy(o3 + static_cast<size_t>(r) * N, src + 2 * N, N * sizeof(float));
    }
    return true;
}

bool flux2_npu_attention(float* out, const float* q, const float* k, const float* v, int S) {
    if (!g_init_ok || !g_eng->am || S != 1536) return false;
    const int dim = kHeads * kDH;
    using APP = decltype(std::declval<npu_app_manager&>().create_app());
    using BOB = decltype(std::declval<APP&>().create_bo_buffer<bf16>(std::size_t{}));
    static std::optional<APP> app;
    static std::optional<BOB> qbuf, kbuf, vbuf, obuf;
    static std::once_flag once;
    std::call_once(once, [&] {
        app.emplace(g_eng->am->create_app());
        AttentionConfig config = {
            (uint32_t)kDH, (uint32_t)kHeads, 32, 256, 32, 16, 8, 4,
            2, 1, 0, 1, 2, 3,
            (uint32_t)dim, (uint32_t)dim, (uint32_t)dim, (uint32_t)dim,
            false, (uint32_t)S, (uint32_t)S, (uint32_t)S,
        };
        BatchMetadata batch = {{S}, {S}, {S}, {0}, {0}, {0}, {0}};
        setup_SHM_configuration<bf16, bf16>(*app->seq(), config, batch, 1.0f / std::sqrt((float)kDH));
        constexpr int kPadRows = 4096;
        qbuf.emplace(app->create_bo_buffer<bf16>((size_t)S * dim));
        kbuf.emplace(app->create_bo_buffer<bf16>((size_t)kPadRows * dim));
        vbuf.emplace(app->create_bo_buffer<bf16>((size_t)kPadRows * dim));
        obuf.emplace(app->create_bo_buffer<bf16>((size_t)S * dim));
    });
    const int pad_rows = 4096;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < (size_t)S * dim; ++i) {
        qbuf->data()[i] = f2bf(q[i]);
        kbuf->data()[i] = f2bf(k[i]);
        vbuf->data()[i] = f2bf(v[i]);
    }
    std::memset(kbuf->data() + (size_t)S * dim, 0, (size_t)(pad_rows - S) * dim * 2);
    std::memset(vbuf->data() + (size_t)S * dim, 0, (size_t)(pad_rows - S) * dim * 2);
    qbuf->sync_to_device();
    kbuf->sync_to_device();
    vbuf->sync_to_device();
    (*app)(*qbuf, *kbuf, *vbuf, *obuf);
    obuf->sync_from_device();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < (size_t)S * dim; ++i) out[i] = bf2f(obuf->data()[i]);
    return true;
}

}  // namespace flm::flux2
#endif  // FLM_FLUX2_NPU
