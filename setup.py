from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(name="cuda-softmax-optimization", version="0.1.0",
      packages=find_packages(), ext_modules=[CUDAExtension(
      "cuda_softmax._C", ["csrc/bindings.cpp", "csrc/softmax.cu"],
      extra_compile_args={"cxx":["-O3","-std=c++17"],"nvcc":["-O3","-std=c++17","-lineinfo"]})],
      cmdclass={"build_ext":BuildExtension}, python_requires=">=3.10")
