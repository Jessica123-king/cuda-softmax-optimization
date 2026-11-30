#include <torch/extension.h>
at::Tensor softmax_cuda(const at::Tensor& x);
TORCH_LIBRARY(cuda_softmax, m) { m.def("forward(Tensor x) -> Tensor"); }
TORCH_LIBRARY_IMPL(cuda_softmax, CUDA, m) { m.impl("forward", &softmax_cuda); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.doc() = "CUDA row-wise softmax"; }
