// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

// The precompiled charsmaps do longest-match substitutions only, so they cannot reorder
// combining marks or compose a starter with a mark that is not next to it.
// These helpers finish Unicode normalization of a string that is already decomposed with
// the NFD or NFKD charsmap.

// Returns true if the string has code points that may need canonical ordering or composition.
bool needs_canonical_ordering(const std::string& str);

// Applies canonical ordering to a decomposed UTF-8 string and, if compose is true,
// canonical composition.
std::string canonical_order_and_compose(const std::string& decomposed, bool compose);
