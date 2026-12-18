// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "normalizer.h"  // from sentencepiece
#include <openvino/op/op.hpp>

class NormalizeUnicode : public ov::op::Op {
public:
    OPENVINO_OP("NormalizeUnicode");

    NormalizeUnicode () = default;

    NormalizeUnicode(const ov::OutputVector& arguments, const std::string& normalization_form = "NFD") :
        ov::op::Op(arguments),
        m_normalization_form(normalization_form),
        m_init_flag()  {

        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override;

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<NormalizeUnicode>(inputs, m_normalization_form);
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("normalization_form", m_normalization_form);
        return true;
    }

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;

    bool has_evaluate() const override {
        return true;
    }

private:
    std::string m_normalization_form = "NFD";
    mutable std::shared_ptr<sentencepiece::normalizer::Normalizer> m_normalizer;
    // spec should be preserved for the lifetime of the normalizer
    mutable std::shared_ptr<sentencepiece::NormalizerSpec> m_spec;
    mutable std::once_flag m_init_flag;
};

// The precompiled NFC/NFD/NFKC/NFKD charsmaps do not apply canonical ordering of combining marks.
// If str needs it, writes str normalized with the given form to result and returns true.
bool canonical_normalize(const std::string& str, const std::string& normalization_form, std::string& result);
