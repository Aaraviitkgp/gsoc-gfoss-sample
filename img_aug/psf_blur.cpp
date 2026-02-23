#include <torch/extension.h>
#include<ATen/Parallel.h>
#include <vector>
#include "kernel_utils.h"

template <typename scalar_t>

void psf_blur_kernel(const torch:: Tensor &input, torch:: Tensor &output, float sigma){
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

    scalar_t* input_ptr = input.data_ptr<scalar_t>();
    scalar_t* output_ptr = output.data_ptr<scalar_t>();


    const int k = 2; // radius 2 → 5x5
    scalar_t kernel[5][5]; // to keep it simple in end size woud be upto users discretion
    scalar_t sum = 0.0f;

    int64_t HW  = H * W;
    int64_t CHW = C * HW;
    int64_t valid_H = H - 2*k;
    int64_t valid_W = W - 2*k;
    int64_t plane_size = valid_H * valid_W;
    int64_t total = B * C * plane_size;

    for (int i = -k; i <= k; ++i) {
        for (int j = -k; j <= k; ++j) {
            scalar_t val = std::exp(-(static_cast<scalar_t>(i*i + j*j))/(2*sigma*sigma));
            kernel[i+k][j+k] = val;
            sum += val;
        }
    }

    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            kernel[i][j] /= sum;

    at::parallel_for(0, total,0, [&](int64_t start, int64_t end){
        for (int64_t idx = start; idx < end; ++idx) {

        int64_t bc = idx / plane_size;
        int64_t spatial = idx % plane_size;

        int64_t b = bc / C;
        int64_t c = bc % C;

        int64_t y = spatial / valid_W + k;
        int64_t x = spatial % valid_W + k;

        int64_t base = b * CHW + c * HW;

        scalar_t acc = 0;

        for (int ky = -k; ky <= k; ++ky)
            for (int kx = -k; kx <= k; ++kx)
                acc += kernel[ky+k][kx+k] *
                       input_ptr[base + (y+ky)*W + (x+kx)];

        output_ptr[base + y*W + x] = acc;
        }
    });

}

torch:: Tensor psf_blur(
    torch::Tensor input,
    float sigma
) {
    check_input(input);
    auto x = input.contiguous();
    auto output = torch::zeros_like(x);

    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "psf_blur_kernel", ([&] {
        psf_blur_kernel<scalar_t>(x, output, sigma);
    }));

    return output;
}
