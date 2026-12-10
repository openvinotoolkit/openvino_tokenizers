// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "unicode_normalization.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

#include "unicode_normalization_data.hpp"

namespace {

constexpr uint32_t invalid_codepoint = 0xFFFFFFFF;

// Hangul syllable composition constants from the Unicode standard
constexpr uint32_t hangul_s_base = 0xAC00;
constexpr uint32_t hangul_l_base = 0x1100;
constexpr uint32_t hangul_v_base = 0x1161;
constexpr uint32_t hangul_t_base = 0x11A7;
constexpr uint32_t hangul_l_count = 19;
constexpr uint32_t hangul_v_count = 21;
constexpr uint32_t hangul_t_count = 28;
constexpr uint32_t hangul_n_count = hangul_v_count * hangul_t_count;
constexpr uint32_t hangul_s_count = hangul_l_count * hangul_n_count;

// Decodes one UTF-8 code point starting at pos and moves pos forward.
// Returns invalid_codepoint for a malformed sequence and skips one byte.
uint32_t decode_utf8(const std::string& str, size_t& pos) {
    const auto byte = static_cast<unsigned char>(str[pos]);
    size_t length = 0;
    uint32_t codepoint = 0;
    if (byte < 0x80) {
        ++pos;
        return byte;
    } else if ((byte & 0xE0) == 0xC0) {
        length = 2;
        codepoint = byte & 0x1F;
    } else if ((byte & 0xF0) == 0xE0) {
        length = 3;
        codepoint = byte & 0x0F;
    } else if ((byte & 0xF8) == 0xF0) {
        length = 4;
        codepoint = byte & 0x07;
    } else {
        ++pos;
        return invalid_codepoint;
    }

    if (pos + length > str.size()) {
        ++pos;
        return invalid_codepoint;
    }
    for (size_t i = 1; i < length; ++i) {
        const auto next = static_cast<unsigned char>(str[pos + i]);
        if ((next & 0xC0) != 0x80) {
            ++pos;
            return invalid_codepoint;
        }
        codepoint = (codepoint << 6) | (next & 0x3F);
    }
    pos += length;
    return codepoint;
}

void encode_utf8(uint32_t codepoint, std::string& out) {
    if (codepoint < 0x80) {
        out.push_back(static_cast<char>(codepoint));
    } else if (codepoint < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else if (codepoint < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
        out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
        out.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    }
}

template <typename Range>
const Range* find_range(const Range* begin, const Range* end, uint32_t codepoint) {
    const auto it = std::upper_bound(begin, end, codepoint, [](uint32_t value, const Range& range) {
        return value < range.first;
    });
    if (it == begin) {
        return nullptr;
    }
    const auto range = std::prev(it);
    return codepoint <= range->last ? range : nullptr;
}

uint8_t combining_class(uint32_t codepoint) {
    if (codepoint < 0x300) {
        return 0;
    }
    const auto range = find_range(std::begin(unicode_data::combining_class_ranges),
                                  std::end(unicode_data::combining_class_ranges),
                                  codepoint);
    return range ? range->ccc : 0;
}

uint32_t compose_pair(uint32_t first, uint32_t second) {
    // Hangul LV
    if (first >= hangul_l_base && first < hangul_l_base + hangul_l_count && second >= hangul_v_base &&
        second < hangul_v_base + hangul_v_count) {
        return hangul_s_base + ((first - hangul_l_base) * hangul_v_count + (second - hangul_v_base)) * hangul_t_count;
    }
    // Hangul LVT
    if (first >= hangul_s_base && first < hangul_s_base + hangul_s_count && (first - hangul_s_base) % hangul_t_count == 0 &&
        second > hangul_t_base && second < hangul_t_base + hangul_t_count) {
        return first + (second - hangul_t_base);
    }

    const auto begin = std::begin(unicode_data::composition_pairs);
    const auto end = std::end(unicode_data::composition_pairs);
    const auto it = std::lower_bound(begin, end, std::make_pair(first, second), [](const auto& pair, const auto& key) {
        return std::make_pair(pair.first, pair.second) < key;
    });
    if (it != end && it->first == first && it->second == second) {
        return it->composite;
    }
    return invalid_codepoint;
}

}  // namespace

bool needs_canonical_ordering(const std::string& str) {
    size_t pos = 0;
    while (pos < str.size()) {
        if (static_cast<unsigned char>(str[pos]) < 0x80) {
            ++pos;
            continue;
        }
        const auto codepoint = decode_utf8(str, pos);
        if (codepoint != invalid_codepoint && find_range(std::begin(unicode_data::canonical_check_ranges),
                                                         std::end(unicode_data::canonical_check_ranges),
                                                         codepoint)) {
            return true;
        }
    }
    return false;
}

std::string canonical_order_and_compose(const std::string& decomposed, bool compose) {
    std::vector<uint32_t> codepoints;
    codepoints.reserve(decomposed.size());
    size_t pos = 0;
    while (pos < decomposed.size()) {
        const auto codepoint = decode_utf8(decomposed, pos);
        if (codepoint == invalid_codepoint) {
            // keep the input as is if it is not valid UTF-8
            return decomposed;
        }
        codepoints.push_back(codepoint);
    }

    // canonical ordering: stable sort of every run of non-starters by combining class
    for (size_t start = 0; start < codepoints.size();) {
        if (combining_class(codepoints[start]) == 0) {
            ++start;
            continue;
        }
        size_t end = start + 1;
        while (end < codepoints.size() && combining_class(codepoints[end]) != 0) {
            ++end;
        }
        std::stable_sort(codepoints.begin() + start, codepoints.begin() + end, [](uint32_t lhs, uint32_t rhs) {
            return combining_class(lhs) < combining_class(rhs);
        });
        start = end;
    }

    // canonical composition
    if (compose && !codepoints.empty()) {
        std::vector<uint32_t> composed;
        composed.reserve(codepoints.size());
        composed.push_back(codepoints[0]);
        size_t starter_pos = 0;
        int last_class = combining_class(codepoints[0]) == 0 ? 0 : 256;
        for (size_t i = 1; i < codepoints.size(); ++i) {
            const auto codepoint = codepoints[i];
            const int current_class = combining_class(codepoint);
            if (last_class < current_class || last_class == 0) {
                const auto composite = compose_pair(composed[starter_pos], codepoint);
                if (composite != invalid_codepoint) {
                    composed[starter_pos] = composite;
                    continue;
                }
            }
            if (current_class == 0) {
                starter_pos = composed.size();
            }
            last_class = current_class;
            composed.push_back(codepoint);
        }
        codepoints = std::move(composed);
    }

    std::string result;
    result.reserve(decomposed.size());
    for (const auto codepoint : codepoints) {
        encode_utf8(codepoint, result);
    }
    return result;
}
