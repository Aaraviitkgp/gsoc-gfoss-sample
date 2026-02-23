from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension
import os

setup(
    name="thermal_aug_cpp",
    ext_modules=[
        CppExtension(
            name="thermal_aug_cpp",
            sources=[
                "bindings.cpp",
                "drift_polynomial.cpp",
                "drift_sino.cpp",
                "psf_blur.cpp",
                "satellite_jitter.cpp",
                "stripe_noise.cpp",
            ],
            include_dirs=[os.path.abspath(".")],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)