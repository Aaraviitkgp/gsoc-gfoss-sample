#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <random>
#include "kernel_utils.h"

template <typename scalar_t>
void strip_noise_kernel(torch:: Tensor &input, torch:: Tensor &output, float gain_std, float offset_std){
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

    at::parallel_for(0, B * C, 0, [&](int64_t start, int64_t end){

        for (int64_t bc = start; bc < end; ++bc){

            std::mt19937 gen(bc + 1337);
            std::normal_distribution<float> gain_dist(1.0f, gain_std);
            std::normal_distribution<float> offset_dist(0.0f, offset_std);

            std::vector<float> gain(W);
            std::vector<float> offset(W);

            int64_t b = bc / C;
            int64_t c = bc % C;

            int64_t base  = b * CHW + c * HW;


            for (int i = 0; i< W; ++i){
                gain[i] = gain_dist(gen);
                offset[i] = offset_dist(gen);
            }
            // can be optimized by precomputing the gain and offset values for each column and storing them in temporary arrays, but for now just compute on the fly
            for (int64_t i = 0; i < H; ++i){
                for (int64_t j = 0; j < W; ++j){
                    int64_t idx = base + i * W + j;
                    output_ptr[idx] = input_ptr[idx] * gain[j] + offset[j];
                }
            }
        }
    });

}

torch:: Tensor stripe_noise(
    torch:: Tensor input,
    float gain_std,
    float offset_std
){
    check_input(input);
    auto output = torch::empty_like(input);
    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "stripe_noise_kernel", [&]{
        strip_noise_kernel<scalar_t>(input, output, gain_std, offset_std);
    });
    return output;
}
