// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace comfy {
enum : int {
    kActNone,
    kActGeluTanh,
    kActSwiGLU,
    kActRmsNorm,
    kActSiTU,
};

constexpr int input_act_width(int act) {
    return 1 + (act == kActSwiGLU || act == kActSiTU);
}
}
