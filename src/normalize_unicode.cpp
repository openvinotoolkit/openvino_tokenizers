// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifdef _MSC_VER
#    pragma warning(disable : 4251)
#    pragma warning(disable : 4275)
#endif

#include <algorithm>
#include <cctype>

#include "normalize_unicode.hpp"
#include "utils.hpp"
#include "precompiled_charsmap.hpp"  // generated header with precompiled charsmaps
#include "unicode_normalization.hpp"

using namespace ov;

namespace {

struct Decomposer {
    explicit Decomposer(const std::string& normalization_form) {
        spec.set_add_dummy_prefix(false);
        spec.set_remove_extra_whitespaces(false);
        spec.set_escape_whitespaces(false);
        spec.set_precompiled_charsmap(get_precompiled_charsmap(normalization_form, false));
        normalizer = std::make_shared<sentencepiece::normalizer::Normalizer>(spec);
    }

    sentencepiece::NormalizerSpec spec;
    std::shared_ptr<sentencepiece::normalizer::Normalizer> normalizer;
};

}  // namespace

bool canonical_normalize(const std::string& str, const std::string& normalization_form, std::string& result) {
    std::string form = normalization_form;
    std::transform(form.begin(), form.end(), form.begin(), [](unsigned char c) { return std::tolower(c); });
    const bool compatibility = (form == "nfkc" || form == "nfkd");
    const bool compose = (form == "nfc" || form == "nfkc");
    if (!(compose || compatibility || form == "nfd") || !needs_canonical_ordering(str)) {
        return false;
    }

    sentencepiece::logging::SetMinLogLevel(1);
    static const Decomposer nfd_decomposer("nfd");
    static const Decomposer nfkd_decomposer("nfkd");
    const auto& decomposer = compatibility ? nfkd_decomposer : nfd_decomposer;
    result = canonical_order_and_compose(decomposer.normalizer->Normalize(str), compose);
    return true;
}


void NormalizeUnicode::validate_and_infer_types() {
    check_string_input(this, 0);
    OPENVINO_ASSERT(
        m_normalization_form == "NFC" || m_normalization_form == "NFD" || m_normalization_form == "NFKC" || m_normalization_form == "NFKD",
        "NormalizeUnicode doesn't know normalization form ", m_normalization_form);
    set_string_output(this, 0, get_input_partial_shape(0));

    auto input_size = get_input_size();
    OPENVINO_ASSERT(input_size == 3 || input_size == 4, "supported input sizes are 5 or 6");

    if (input_size == 4) {
        this->set_output_type(3, get_input_element_type(3),  get_input_partial_shape(3));
    };
}

bool NormalizeUnicode::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    const bool has_skips = (inputs.size() == 4);


    if (m_normalizer == nullptr) {
        std::call_once(m_init_flag, [&]() {
            sentencepiece::logging::SetMinLogLevel(1);

            m_spec = std::make_shared<sentencepiece::NormalizerSpec>();
            m_spec->set_add_dummy_prefix(false);
            m_spec->set_remove_extra_whitespaces(false);
            m_spec->set_escape_whitespaces(false);

            std::string precompiled_charsmap = get_precompiled_charsmap(m_normalization_form, false);
            OPENVINO_ASSERT(!precompiled_charsmap.empty(), 
                "Unsupported normalization form: `", m_normalization_form, "`");
            m_spec->set_precompiled_charsmap(std::move(precompiled_charsmap));

            m_normalizer = std::make_shared<sentencepiece::normalizer::Normalizer>(*m_spec);
        });
    }

    return evaluate_normalization_helper(
        outputs,
        inputs,
        [&](const std::string& str) {
            std::string normalized;
            if (canonical_normalize(str, m_normalization_form, normalized)) {
                return m_normalizer->Normalize(normalized);
            }
            return m_normalizer->Normalize(str);
        },
        has_skips
    );
}
