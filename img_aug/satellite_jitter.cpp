#include<torch/extension.h>
#include<ATen/Parallel.h>
#include<cmath>
#include "kernel_utils.h"


template <typename scalar_t>
void jitter_kernel(const torch::Tensor& input, torch::Tensor& output , float amplitude, float frequency){
    const int64_t ndim = input.dim();
    int64_t B = 1, C = 1, H , W ;

    if (ndim == 2){
        H = input.size(0);
        W = input.size(1);
    }

    else if (ndim == 3){
        C = input.size(0);
        H = input.size(1);
        W = input.size(2);
    }

    else {
        B = input.size(0);
        C = input.size(1);
        H = input.size(2);
        W = input.size(3);
    }

    const int64_t HW = H * W;
    const int64_t CHW = C * HW;

    scalar_t* input_ptr = input.data_ptr<scalar_t>();
    scalar_t* output_ptr = output.data_ptr<scalar_t>();

    float invH = 1.0f / H;
    const float PI = 3.1415926535f;

    at::parallel_for(0, B * C, 0, [&](int64_t start, int64_t end) {
        for (int64_t bc = start; bc < end; ++bc) {
            int64_t base = (bc / C) * CHW + (bc % C) * HW;

            for (int64_t i = 0; i < H; ++i) {

                float shift = amplitude * std::sin(2.0f * PI * frequency * i * invH);

                for (int64_t j = 0; j < W; ++j) {

                    float src_j = static_cast<float>(j) - shift;

                    int64_t j_nearest = static_cast<int64_t>(std::round(src_j));

                    int64_t out_idx = base + i * W + j;

                    if (j_nearest >= 0 && j_nearest < W) {
                        output_ptr[out_idx] = input_ptr[base + i * W + j_nearest];
                    } else {
                        output_ptr[out_idx] = 0;
                    }
                }
            }
        }
    });
}

torch::Tensor satellite_jitter(torch::Tensor input, float amplitude, float frequency) {
    check_input(input);
    auto x = input.contiguous();
    auto output = torch::zeros_like(x);

    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "jitter_kernel", ([&] {
        jitter_kernel<scalar_t>(x, output, amplitude, frequency);
    }));

    return output;
}