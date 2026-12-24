/* gguf_src.h -- a minimal read-only GGUF reader for the importer.
 *
 * Radiance's own reader cannot be used: it names tensor type 42 `rad4_q8` (32 values, 34 bytes),
 * while llama.cpp's type 42 is Q2_0 (64 values, 18 bytes). Reads one file or a split set
 * (`...-00001-of-0000N.gguf`), maps it, and keeps only the metadata the importer needs. */
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ggufimp {

enum : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q5_0 = 6, T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23, T_BF16 = 30,
    T_IQ1_M = 29, T_Q2_0 = 42, T_Q2_K = 10, T_IQ1_S = 19, T_TQK6 = 145, T_TQK7 = 146,
};

struct TypeInfo { uint32_t id; int64_t block; int64_t bytes; const char* name; };

/* Only the types this importer accepts; any other is refused by number. */
inline const TypeInfo* type_info(uint32_t id) {
    static const TypeInfo k[] = {
        { T_F32, 1, 4, "f32" },          { T_F16, 1, 2, "f16" },         { T_BF16, 1, 2, "bf16" },
        { T_Q4_0, 32, 18, "q4_0" },      { T_Q8_0, 32, 34, "q8_0" },     { T_Q4_K, 256, 144, "q4_K" },
        { T_Q5_K, 256, 176, "q5_K" },    { T_Q6_K, 256, 210, "q6_K" },   { T_IQ3_XXS, 256, 98, "iq3_xxs" },
        { T_IQ4_NL, 32, 18, "iq4_nl" },  { T_IQ3_S, 256, 110, "iq3_s" }, { T_IQ2_S, 256, 82, "iq2_s" },
        { T_IQ4_XS, 256, 136, "iq4_xs" },{ T_Q2_0, 64, 18, "q2_0" },
        { T_Q5_0, 32, 22, "q5_0" },      { T_Q3_K, 256, 110, "q3_K" },   { T_IQ2_XXS, 256, 66, "iq2_xxs" },
        { T_IQ2_XS, 256, 74, "iq2_xs" }, { T_IQ1_M, 256, 56, "iq1_m" },
        { T_Q2_K, 256, 84, "q2_K" },    { T_IQ1_S, 256, 50, "iq1_s" },
        { T_TQK6, 128, 26, "tqk6" },    { T_TQK7, 128, 30, "tqk7" },
    };
    for (const TypeInfo& t : k)
        if (t.id == id) return &t;
    return nullptr;
}

struct Tensor {
    std::string    name;
    uint32_t       type = 0;
    uint32_t       n_dims = 0;
    int64_t        ne[4] = { 1, 1, 1, 1 };   /* GGUF order: ne[0] is the row length */
    const uint8_t* data = nullptr;
};

class Source {
public:
    /* Throws std::runtime_error with the reason. */
    explicit Source(const std::string& path) {
        std::vector<std::string> files{ path };
        const size_t at = path.rfind("-00001-of-");
        if (at != std::string::npos && path.size() == at + 10 + 5 + 5) {
            const int n = std::stoi(path.substr(at + 10, 5));
            files.clear();
            for (int i = 1; i <= n; ++i) {
                char shard[32];
                std::snprintf(shard, sizeof shard, "-%05d-of-%05d.gguf", i, n);
                files.push_back(path.substr(0, at) + shard);
            }
        }
        for (const std::string& f : files) load(f);
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;
    ~Source() {
        for (const auto& m : maps_) munmap(m.first, m.second);
    }

    const Tensor* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    /* The one tensor whose name ends with `suffix`, or nullptr if there is none or more than one.
     * A second GGUF (an MTP head) spells its weights after its own layer, which a rule cannot
     * know, so the head rules name the tail of the tensor instead of its prefix. */
    const Tensor* find_suffix(const std::string& suffix) const {
        const Tensor* hit = nullptr;
        for (const auto& [name, t] : tensors_)
            if (name.ends_with(suffix)) { if (hit) return nullptr; hit = &t; }
        return hit;
    }
    /* An integer metadata value, or `dflt`. */
    int64_t meta(const std::string& key, int64_t dflt) const {
        auto it = ints_.find(key);
        return it == ints_.end() ? dflt : it->second;
    }

private:
    struct Cursor {
        const uint8_t* p;
        const uint8_t* end;
        const uint8_t* take(size_t n) {
            if (n > (size_t)(end - p)) throw std::runtime_error("truncated GGUF header");
            const uint8_t* r = p;
            p += n;
            return r;
        }
        template <class T> T get() {
            T v;
            std::memcpy(&v, take(sizeof v), sizeof v);
            return v;
        }
        std::string str() {
            const uint64_t n = get<uint64_t>();
            return std::string((const char*)take(n), (size_t)n);
        }
    };

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: throw std::runtime_error("unknown GGUF metadata type");
        }
    }

    void load(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 24) {
            ::close(fd);
            throw std::runtime_error(path + " is not a GGUF file");
        }
        const size_t size = (size_t)st.st_size;
        void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        maps_.push_back({ map, size });

        const uint8_t* base = (const uint8_t*)map;
        Cursor c{ base, base + size };
        if (std::memcmp(c.take(4), "GGUF", 4) != 0) throw std::runtime_error(path + ": no GGUF magic");
        if (c.get<uint32_t>() < 2) throw std::runtime_error(path + ": GGUF version below 2");
        const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = c.str();
            const uint32_t t = c.get<uint32_t>();
            if (t == 8) {
                c.str();
            } else if (t == 9) {
                const uint32_t et = c.get<uint32_t>();
                const uint64_t n = c.get<uint64_t>();
                if (et == 8) for (uint64_t k = 0; k < n; ++k) c.str();
                else {
                    const size_t es = scalar_size(et);
                    if (n > size / es) throw std::runtime_error(path + ": bad array length");
                    c.take((size_t)n * es);
                }
            } else {
                const size_t es = scalar_size(t);
                const uint8_t* p = c.take(es);
                if (t != 6 && t != 12) {
                    uint64_t u = 0;
                    std::memcpy(&u, p, es);
                    ints_[key] = (int64_t)u;
                    if (key == "general.alignment" && u) align = u;
                }
            }
        }
        std::vector<std::pair<Tensor, uint64_t>> infos;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor t;
            t.name = c.str();
            t.n_dims = c.get<uint32_t>();
            if (t.n_dims < 1 || t.n_dims > 4) throw std::runtime_error(path + ": bad rank");
            for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t)c.get<uint64_t>();
            t.type = c.get<uint32_t>();
            infos.push_back({ t, c.get<uint64_t>() });
        }
        const uint64_t data = ((uint64_t)(c.p - base) + align - 1) / align * align;
        for (auto& it : infos) {
            Tensor& t = it.first;
            /* A type the importer does not read is listed without data, and refused on use. */
            if (const TypeInfo* ti = type_info(t.type)) {
                const uint64_t n = (uint64_t)(t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
                const uint64_t bytes = n / (uint64_t)ti->block * (uint64_t)ti->bytes;
                if (t.ne[0] % ti->block || data + it.second > size || bytes > size - data - it.second)
                    throw std::runtime_error(path + ": tensor " + t.name + " does not fit the file");
                t.data = base + data + it.second;
            }
            if (!tensors_.emplace(t.name, t).second)
                throw std::runtime_error(path + ": tensor " + t.name + " listed twice");
        }
    }

    std::map<std::string, Tensor>         tensors_;
    std::map<std::string, int64_t>        ints_;
    std::vector<std::pair<void*, size_t>> maps_;
};

}  // namespace ggufimp
