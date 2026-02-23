#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>
#include "kernel_utils.h"

constexpr float PI = 3.14159265358979323846f;

template <typename scalar_t>
void drift_sino_kernel(
    const torch::Tensor& input,
    torch::Tensor& output,
    float frequency,
    float amplitude
) {
    const int64_t ndim = input.dim();

    int64_t B = 1, C = 1, H, W;

    if (ndim == 2) {
        H = input.size(0);
        W = input.size(1);
    }
    else if (ndim == 3) {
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
    float omega = 2.0f * PI * frequency;

    at::parallel_for(0, B * C, 0, [&](int64_t start, int64_t end) {
        for (int64_t bc = start; bc < end; ++bc) {

            int64_t b = bc / C;
            int64_t c = bc % C;

            int64_t base = b * CHW + c * HW;

            for (int64_t i = 0; i < H; ++i) {

                float drift =
                    amplitude *
                    std::sin(omega * i * invH);

                for (int64_t j = 0; j < W; ++j) {

                    int64_t idx = base + i * W + j;

                    output_ptr[idx] =
                        input_ptr[idx] +
                        static_cast<scalar_t>(drift);
                }
            }
        }
    });
}


torch::Tensor drift_sino(
    torch::Tensor input,
    float frequency,
    float amplitude
) {
    check_input(input);

    auto x = input.contiguous();
    auto output = torch::empty_like(x);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        x.scalar_type(),
        "drift_sino",
        [&] {
            drift_sino_kernel<scalar_t>(
                x,
                output,
                frequency,
                amplitude
            );
        }
    );

    return output;
}