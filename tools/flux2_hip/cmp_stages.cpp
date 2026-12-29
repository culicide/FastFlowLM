// Phase 7 debug: compare two float32 stage dumps: n, max|d|, mean|d|, cos.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>

int main(int argc, char** argv) {
    if (argc != 3) { std::printf("usage: cmp_stages A B\n"); return 2; }
    auto load = [](const char* p, std::vector<float>& v) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        f.seekg(0, std::ios::end);
        v.resize(static_cast<size_t>(f.tellg()) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
        return true;
    };
    std::vector<float> a, b;
    if (!load(argv[1], a) || !load(argv[2], b) || a.size() != b.size()) {
        std::printf("load mismatch\n");
        return 2;
    }
    double maxd = 0.0, sumd = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > maxd) maxd = d;
        sumd += d;
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    std::printf("n=%zu max|d|=%.6g mean|d|=%.6g cos=%.8f\n", a.size(), maxd,
                sumd / a.size(), cos);
    return 0;
}
