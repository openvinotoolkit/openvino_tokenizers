// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Build-time tool to generate precompiled charsmaps
//
// This tool generates a header file containing precompiled Unicode normalization
// tables (charsmaps) for various normalization forms (NFC, NFD, NFKC, NFKD) with
// and without case folding. The generated header eliminates the need for ICU as
// a runtime dependency.
//
// USAGE:
// ------
// This tool is NOT built during normal builds. The precompiled_charsmap.hpp header
// is pre-generated and committed to the repository. This simplifies the build process
// by removing ICU as a build-time dependency for most users.
//
// To regenerate the charsmap header (e.g., when updating Unicode tables or SentencePiece):
//
//   1. Configure with regeneration enabled:
//      cmake -DREGENERATE_PRECOMPILED_CHARSMAP=ON ..
//
//   2. Build the generator and run it:
//      make generate_charsmap_header
//
//   3. Update the source file (optional, for committing):
//      make update_precompiled_charsmap
//
// Additional options when REGENERATE_PRECOMPILED_CHARSMAP=ON:
//   - ENABLE_SYSTEM_ICU=ON: Use system-installed ICU instead of building from source
//
// The regeneration process requires:
//   - ICU library (built from source by default, or system-installed)
//   - SentencePiece with NFKC compile support (automatically enabled)
//

#include <cstdlib>
#include <iostream>
#include <fstream>
#include <string>
#include <iomanip>
#include <unicode/ustring.h>
#include "builder.h"  // from sentencepiece

struct CharsmapConfig {
    std::string normalization_form;
    bool case_fold;
    std::string identifier;
};

// Per code point lowercase mapping, as done by the HF tokenizers Lowercase normalizer.
// Each code point is converted on its own, so context rules such as Greek final sigma do not apply.
// u_strToLower performs full case mapping: U+0130 becomes two code points.
void build_lowercase_map(sentencepiece::normalizer::Builder::CharsMap& chars_map) {
    for (UChar32 code_point = 0; code_point <= 0x10FFFF; ++code_point) {
        if (U_IS_SURROGATE(code_point)) {
            continue;
        }

        UChar source[U16_MAX_LENGTH];
        int32_t source_length = 0;
        U16_APPEND_UNSAFE(source, source_length, code_point);

        UChar lower[8];
        UErrorCode status = U_ZERO_ERROR;
        const int32_t lower_length = u_strToLower(lower, 8, source, source_length, "", &status);
        if (U_FAILURE(status)) {
            std::cerr << "Failed to lowercase code point " << code_point << ": " << u_errorName(status) << std::endl;
            std::exit(1);
        }

        sentencepiece::normalizer::Builder::Chars target;
        for (int32_t i = 0; i < lower_length;) {
            UChar32 lower_code_point = 0;
            U16_NEXT(lower, i, lower_length, lower_code_point);
            target.push_back(lower_code_point);
        }

        if (target.size() != 1 || target[0] != static_cast<char32_t>(code_point)) {
            chars_map[{static_cast<char32_t>(code_point)}] = target;
        }
    }
}

void init_sentencepiece_normalizer_chars_map(
    const std::string& normalization_form,
    const bool case_fold,
    sentencepiece::normalizer::Builder::CharsMap& chars_map
) {
    if (normalization_form == "identity") {
        // no need to modify chars_map
    } else if (normalization_form == "identity_lowercase") {
        build_lowercase_map(chars_map);
    } else if (normalization_form == "nfc") {
        sentencepiece::normalizer::Builder::BuildNFCMap(&chars_map);
    } else if (normalization_form == "nfd") {
        sentencepiece::normalizer::Builder::BuildNFDMap(&chars_map);
    } else if (normalization_form == "nfkc") {
        sentencepiece::normalizer::Builder::BuildNFKCMap(&chars_map);
    } else if (normalization_form == "nfkd") {
        sentencepiece::normalizer::Builder::BuildNFKDMap(&chars_map);
    } else {
        std::cerr << "Unsupported normalization form: " << normalization_form << std::endl;
        return;
    }
    
    if (case_fold) {
        sentencepiece::normalizer::Builder::MergeUnicodeCaseFoldMap(&chars_map);
    }
}

void write_string_literal(std::ofstream& out, const std::string& var_name, const std::string& data) {
    out << "const std::string " << var_name << " = std::string(\"";
    
    for (size_t i = 0; i < data.size(); ++i) {
        if (i % 16 == 0 && i > 0) {
            out << "\"\n    \"";
        }
        out << "\\x" << std::hex << std::setw(2) << std::setfill('0') 
            << (static_cast<unsigned int>(static_cast<unsigned char>(data[i])));
    }
    
    out << "\", " << std::dec << data.size() << ");\n\n";
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <output_header_file>" << std::endl;
        return 1;
    }

    std::ofstream header_file(argv[1]);
    if (!header_file.is_open()) {
        std::cerr << "Failed to open output file: " << argv[1] << std::endl;
        return 1;
    }

    // Define all normalization form and case_fold combinations we need to support
    // Note: We only generate lowercase forms; lookup functions handle case-insensitivity
    CharsmapConfig configs[] = {
        {"identity", true, "casefold"},
        {"identity_lowercase", false, "lowercase"},
        {"nfc", false, "nfc"},
        {"nfc", true, "nfc_casefold"},
        {"nfd", false, "nfd"},
        {"nfd", true, "nfd_casefold"},
        {"nfkc", false, "nfkc"},
        {"nfkc", true, "nfkc_casefold"},
        {"nfkd", false, "nfkd"},
        {"nfkd", true, "nfkd_casefold"},
    };

    // Write header guard and includes
    header_file << "// Copyright (C) 2018-2026 Intel Corporation\n";
    header_file << "// SPDX-License-Identifier: Apache-2.0\n";
    header_file << "//\n";
    header_file << "// Auto-generated file containing precompiled charsmaps\n";
    header_file << "// Generated by generate_precompiled_charsmap.cpp\n\n";
    header_file << "#pragma once\n\n";
    header_file << "#include <string>\n";
    header_file << "#include <map>\n";
    header_file << "#include <cstddef>\n\n";

    // Generate precompiled charsmap for each configuration
    for (const auto& config : configs) {
        std::cout << "Generating charsmap for: " << config.normalization_form 
                  << " (case_fold=" << (config.case_fold ? "true" : "false") << ")" << std::endl;

        sentencepiece::normalizer::Builder::CharsMap chars_map;
        
        // Handle both lowercase and uppercase normalization forms
        std::string norm_form_lower = config.normalization_form;
        for (auto& c : norm_form_lower) {
            c = std::tolower(c);
        }
        
        init_sentencepiece_normalizer_chars_map(norm_form_lower, config.case_fold, chars_map);
        
        std::string precompiled_charsmap;
        sentencepiece::normalizer::Builder::CompileCharsMap(chars_map, &precompiled_charsmap);
        
        write_string_literal(header_file, "precompiled_charsmap_" + config.identifier, precompiled_charsmap);
    }

    // lookup function for CharsMapNormalization
    header_file << "inline std::string get_precompiled_charsmap(const std::string& normalization_form, bool case_fold) {\n";
    header_file << "    // Convert to lowercase for case-insensitive lookup\n";
    header_file << "    std::string norm_lower = normalization_form;\n";
    header_file << "    for (auto& c : norm_lower) {\n";
    header_file << "        c = std::tolower(c);\n";
    header_file << "    }\n\n";
    header_file << "    struct CharsmapKey {\n";
    header_file << "        std::string normalization_form;\n";
    header_file << "        bool case_fold;\n";
    header_file << "        bool operator<(const CharsmapKey& other) const {\n";
    header_file << "            if (normalization_form != other.normalization_form) {\n";
    header_file << "                return normalization_form < other.normalization_form;\n";
    header_file << "            }\n";
    header_file << "            return case_fold < other.case_fold;\n";
    header_file << "        }\n";
    header_file << "    };\n\n";
    
    header_file << "    static const std::map<CharsmapKey, std::string> precompiled_maps = {\n";
    
    bool first = true;
    for (const auto& config : configs) {
        if (config.normalization_form[0] >= 'a' && config.normalization_form[0] <= 'z') {
            if (!first) header_file << ",\n";
            header_file << "        {{\"" << config.normalization_form << "\", " 
                        << (config.case_fold ? "true" : "false") << "}, "
                        << "precompiled_charsmap_" << config.identifier << "}";
            first = false;
        }
    }
    
    header_file << "\n    };\n\n";
    header_file << "    auto it = precompiled_maps.find({norm_lower, case_fold});\n";
    header_file << "    if (it != precompiled_maps.end()) {\n";
    header_file << "        return it->second;\n";
    header_file << "    }\n";
    header_file << "    return \"\";\n";
    header_file << "}\n";

    header_file.close();
    std::cout << "Successfully generated: " << argv[1] << std::endl;
    
    return 0;
}
