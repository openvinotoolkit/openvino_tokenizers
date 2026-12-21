#include "unigram_tokenizer.hpp"

#include "absl/strings/str_format.h"
#include "openvino/op/util/precision_sensitive_attribute.hpp"


using namespace ov;


void UnigramTokenizer::validate_and_infer_types() {
    auto input_size = get_input_size();

    // main string input
    check_ragged_string_input(this, 0);
    // vocab
    check_string_input(this, 5);
    ov::mark_as_precision_sensitive(input(8));
    set_ragged_output(this, 0, get_input_partial_shape(0), element::i32);
}

bool UnigramTokenizer::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    const auto input_size = get_input_size();


    if (m_tokenizer == nullptr) {
        std::call_once(m_init_flag, [&]() {
            auto vocab_begins = inputs[5].data<const int32_t>();
            auto vocab_ends   = inputs[6].data<const int32_t>();
            auto vocab_chars  = inputs[7].data<const uint8_t>();
            auto vocab_probs  = inputs[8].data<const float>();
            auto vocab_size   = inputs[6].get_size();

            unigram_impl::Vocab vocab(vocab_size);
            for(int32_t id = 0; id < vocab_size; ++id) {
                auto token = std::string(vocab_chars + vocab_begins[id], vocab_chars + vocab_ends[id]);
                vocab[id] = {token, vocab_probs[id]};
            }
            m_tokenizer = std::make_shared<UnigramTokenizerImpl>(vocab, m_unk_token_id, m_byte_fallback);
        });
    }

    auto ragged_begins = inputs[0].data<const int32_t>();
    auto ragged_ends   = inputs[1].data<const int32_t>();
    auto begins = inputs[2].data<const int32_t>();
    auto ends   = inputs[3].data<const int32_t>();
    auto chars  = inputs[4].data<const char>();  // use char for string_view

    // Set output shapes
    outputs[0].set_shape(inputs[0].get_shape());
    outputs[1].set_shape(inputs[1].get_shape());
    const size_t num_rows = inputs[0].get_size();

    // FIXME: Not accurate estimation as there is theoretical possibility for re-use the same symbol area
    // to represent different elements in ragged tensor
    outputs[2].set_shape({inputs[4].get_size()});

    // Get pointers in the output tensors
    auto new_begins = outputs[0].data<int32_t>();
    auto new_ends   = outputs[1].data<int32_t>();
    auto new_elems  = outputs[2].data<int32_t>();
    int32_t ragged_offset = 0;
    std::vector<int32_t> token_buffer;
    token_buffer.reserve(256);
    unigram_impl::UnigramTokenizerScratch unigram_scratch;

    for(size_t seq = 0; seq < num_rows; ++seq) {
        new_begins[seq] = ragged_offset;
        for(size_t ragged_col = ragged_begins[seq]; ragged_col < ragged_ends[seq]; ++ragged_col) {
            token_buffer.clear();
            auto str = absl::string_view(chars + begins[ragged_col], ends[ragged_col] - begins[ragged_col]);
            m_tokenizer->tokenize_into(str, token_buffer, unigram_scratch);
            for (const auto& token : token_buffer) {
                OPENVINO_ASSERT(ragged_offset < outputs[2].get_size());
                new_elems[ragged_offset++] = token;
            }
        }
        new_ends[seq] = ragged_offset;
    }
    outputs[2].set_shape({size_t(ragged_offset)});
    return true;
};


namespace unigram_impl {
    constexpr float UNK_PENALTY = 10.0;

    // from https://github.com/google/sentencepiece/blob/d8f741853847553169444afc12c00f4bbff3e9ce/src/util.h#L151
    // Return length of a single UTF-8 source character
    inline size_t get_next_char_length(const char *src) {
      return "\1\1\1\1\1\1\1\1\1\1\1\1\2\2\3\4"[(*src & 0xFF) >> 4];
    };

} // namespace unigram_impl


UnigramTokenizerImpl::UnigramTokenizerImpl(
    unigram_impl::Vocab& vocab,
    int32_t unk_token_id,
    bool byte_fallback
) : m_unk_token_id(unk_token_id), m_byte_fallback(byte_fallback) {

    struct VocabWithIdx {
        std::string token;
        float score;
        int idx;
    };

    m_scores.resize(vocab.size());
    std::vector<VocabWithIdx> vocab_with_idx(vocab.size());
    for (int idx = 0; idx < vocab.size(); ++idx) {
        vocab_with_idx[idx] = {vocab[idx].first, vocab[idx].second, idx};
        m_scores[idx] = vocab[idx].second;
    };
    // DoubleArray::build() requires sorted string input
    std::sort(vocab_with_idx.begin(), vocab_with_idx.end(), [](const VocabWithIdx& a, const VocabWithIdx& b) {
        return a.token < b.token;
    });

    int idx = 0;
    std::vector<const char *> keys(vocab.size());
    std::vector<int> values(vocab.size());
    m_min_score = std::numeric_limits<float>::max();

    int new_idx = 0;
    for (const auto& [token, score, old_idx] : vocab_with_idx) {
        m_min_score = std::min<float>(m_min_score, score);
        keys[new_idx] = token.c_str();
        values[new_idx++] = old_idx;
    };

    if (m_trie.build(keys.size(), const_cast<char**>(keys.data()), nullptr, values.data()) != 0) {
        OPENVINO_THROW("[ UNIGRAM ] Failed to build trie");
    };

    if (m_byte_fallback) {
        // same <0xNN> names that BPETokenizer looks up for its byte fallback
        for (int byte = 0; byte < 256; ++byte) {
            m_byte_ids[byte] = m_trie.exactMatchSearch<int>(absl::StrFormat("<0x%02X>", byte).c_str());
        }
    }
    return;
};

// HF tokenizers spells a piece that is not in the vocabulary as <0xNN> tokens, but only if every
// byte has one, otherwise the whole piece is one unk. The caller reverses `out`, so append last byte first.
void UnigramTokenizerImpl::append_unknown_piece(absl::string_view piece, std::vector<int32_t>& out) const {
    const auto byte_id = [this](char byte) {
        return m_byte_ids[static_cast<uint8_t>(byte)];
    };

    if (m_byte_fallback && m_trie.exactMatchSearch<int>(piece.data(), piece.size()) < 0 &&
        std::all_of(piece.begin(), piece.end(), [&](char byte) {
            return byte_id(byte) >= 0;
        })) {
        std::transform(piece.rbegin(), piece.rend(), std::back_inserter(out), byte_id);
    } else {
        out.push_back(m_unk_token_id);
    }
}

std::vector<int32_t> UnigramTokenizerImpl::tokenize(absl::string_view text) {
    std::vector<int32_t> result;
    tokenize_into(text, result);
    return result;
}


void UnigramTokenizerImpl::tokenize_into(absl::string_view text, std::vector<int32_t>& out) {
    unigram_impl::UnigramTokenizerScratch scratch;
    tokenize_into(text, out, scratch);
}


void UnigramTokenizerImpl::tokenize_into(
    absl::string_view text,
    std::vector<int32_t>& out,
    unigram_impl::UnigramTokenizerScratch& scratch
) {
    if (text.empty()) {
        return;
    }

    const int input_length = text.size();
    const float unk_score = m_min_score - unigram_impl::UNK_PENALTY;
    auto& best_path = scratch.best_path;
    best_path.assign(input_length + 1, unigram_impl::BestPathNode(m_unk_token_id));
    out.reserve(out.size() + static_cast<size_t>(input_length));
    int starts_at = 0;

    while (starts_at < input_length) {
        size_t node_pos = 0;
        size_t current_pos = starts_at;
        const auto best_score_so_far = best_path[starts_at].best_score;
        bool found_next_token = false;
        const int next_char_input_length = std::min<int>(
            unigram_impl::get_next_char_length(text.data() + starts_at),
            input_length - starts_at
        );

        while (current_pos < input_length) {
            const int token_id = m_trie.traverse(text.data(), node_pos, current_pos, current_pos + 1);
            if (token_id == -2) { break; };

            if (token_id >= 0) {
                auto &target_node = best_path[current_pos];
                const auto length = current_pos - starts_at;

                // scores for special tokens should be precomputed and stored in m_scores
                const auto score = m_scores[token_id];
                const auto candidate_best_score = score + best_score_so_far;

                if (target_node.starts_at == -1 || candidate_best_score > target_node.best_score) {
                    target_node.best_score = candidate_best_score;
                    target_node.starts_at = starts_at;
                    target_node.token_id = token_id;
                };

                if (!found_next_token && length == next_char_input_length) {
                    found_next_token = true;
                };
            }
        };

        if (!found_next_token) {
            auto &target_node = best_path[starts_at + next_char_input_length];
            const auto candidate_best_score = unk_score + best_score_so_far;
            if (target_node.starts_at == -1 || candidate_best_score > target_node.best_score) {
                target_node.best_score = candidate_best_score;
                target_node.starts_at = starts_at;
                target_node.token_id = m_unk_token_id;
            };
        };
        starts_at += next_char_input_length;
    };

    // backtrack to get the best path
    int ends_at = input_length;
    const auto out_start = out.size();
    while (ends_at > 0) {
        const auto &node = best_path[ends_at];
        if (node.token_id != m_unk_token_id) {
            out.push_back(node.token_id);
            ends_at = node.starts_at;
            continue;
        };
        // consecutive unk tokens form one unknown piece
        const int piece_end = ends_at;
        while (ends_at > 0 && best_path[ends_at].token_id == m_unk_token_id) {
            ends_at = best_path[ends_at].starts_at;
        };
        append_unknown_piece(text.substr(ends_at, piece_end - ends_at), out);
    };
    std::reverse(out.begin() + out_start, out.end());
}
