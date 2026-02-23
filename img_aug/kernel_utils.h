#pragma once
#include <torch/extension.h>

inline void check_input(const torch::Tensor& input){
    TORCH_CHECK(input.device().is_cpu(), "CPU only for now");
    TORCH_CHECK(input.dim() >= 2 && input.dim() <= 4,"Expected (H,W), (C,H,W), or (B,C,H,W)");
}