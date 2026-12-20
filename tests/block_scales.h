/* Random GGUF blocks for the card tests: each block's bytes are random, but its f16 scales must be small and finite. */
#pragma once
#include <cstdint>
#include <cstring>

struct BlockType { const char* name; int id, qk, bb; };       /* id: q4g_dev.h's enum; -1: not one of the plugin's */
inline const BlockType kBlockTypes[] = {
    { "q4_K", 0, 256, 144 }, { "iq4_xs", 1, 256, 136 }, { "iq2_s", 2, 256, 82 }, { "iq3_s", 3, 256, 110 }, { "q2_0", 4, 64, 18 },
    { "iq4_nl", 5, 32, 18 }, { "iq3_xxs", 6, 256, 98 }, { "q5_K", 8, 256, 176 }, { "q6_K", 9, 256, 210 }, { "iq2_xxs", 10, 256, 66 },
    { "iq2_xs", 11, 256, 74 }, { "iq1_m", 12, 256, 56 }, { "q3_K", 13, 256, 110 }, { "q4_0", 14, 32, 18 }, { "q5_0", 15, 32, 22 } };
inline const BlockType* block_type(const char* n) {
    for (const BlockType& t : kBlockTypes)
        if (!std::strcmp(t.name, n)) return &t;
    return nullptr;
}
/* Write d (an f16's bits) as the block's scale, and d2 as its second one if it has one. */
inline void set_scale(const BlockType& t, uint8_t* b, uint16_t d, uint16_t d2) {
    if (!std::strcmp(t.name, "iq1_m")) {                      /* the top nibbles of the four scale words */
        for (int k = 0; k < 4; ++k) b[49 + 2 * k] = (uint8_t)((b[49 + 2 * k] & 15) | (((d >> (4 * k)) & 15) << 4));
        return;
    }
    std::memcpy(b + (!std::strcmp(t.name, "q3_K") ? 108 : !std::strcmp(t.name, "q6_K") ? 208 : 0), &d, 2);
    if (!std::strcmp(t.name, "q4_K") || !std::strcmp(t.name, "q5_K")) std::memcpy(b + 2, &d2, 2);
}
