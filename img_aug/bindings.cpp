#include <torch/extension.h>

torch::Tensor stripe_noise(torch::Tensor, float, float);
torch::Tensor drift_polynomial(torch::Tensor, float, float);
torch::Tensor drift_sino(torch::Tensor, float, float);
torch::Tensor psf_blur(torch::Tensor, float);
torch::Tensor satellite_jitter(torch::Tensor, float, float);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Image augmentation functions implemented in C++ for PyTorch";
    m.def("stripe_noise", &stripe_noise);
    m.def("drift_polynomial", &drift_polynomial);
    m.def("drift_sino", &drift_sino);
    m.def("psf_blur", &psf_blur);
    m.def("satellite_jitter", &satellite_jitter);
}