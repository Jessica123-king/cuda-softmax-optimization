# CUDA Softmax Benchmark & Operator Integration

**Original project period (résumé):** April–May 2026 · Personal project · NVIDIA A100 (Ampere).

A reproducible CUDA C++17 softmax implementation and benchmark suite targeting NVIDIA A100 (Ampere, SM80), with PyTorch operator integration, numerical validation, profiling recipes, and a coding-challenge grader.

**Status:** Newly implemented reconstruction based on a project description, not the original historical project source. GPU compilation, execution, profiling, and performance claims are pending validation on actual hardware. The résumé reports a reduction from 0.23 ms to 0.11 ms (approximately 52%, or 2.09×) on a 4,096 × 1,024 FP32 input. These historical figures have not been independently verified and are not results produced here. The present repository is a later reconstruction; its creation and commit dates are distinct from the original project period.

## Highlights

- Fused stable row-wise softmax, with one kernel launch for a nonempty input.
- Warp-per-row register-based path for widths up to 128; block-per-row path with warp shuffles and shared-memory partial reductions for wider rows.
- FP32 accumulation for FP32, FP16 and BF16 tensors; arbitrary column counts, empty tensors, and NaN/Inf edge cases.
- PyTorch dispatcher registration via `TORCH_LIBRARY` and CUDA dispatch; correct device and current-stream selection.
- CUDA-event benchmark versus an unfused PyTorch expression and native `torch.softmax`, with machine-readable samples and metadata.
- Nsight Systems and Nsight Compute recipes; automated coding-challenge correctness evaluation.

## Installation

Use Linux, Python 3.10+, a CUDA-enabled PyTorch installation (2.4+ recommended), a compatible CUDA toolkit with `nvcc`, a supported C++17 host compiler, and an NVIDIA GPU. Install the PyTorch build compatible with your local toolkit using the [official installation instructions](https://pytorch.org/get-started/locally/). Nsight tools are optional for installation and required for profiling.

```bash
python -m venv .venv
source .venv/bin/activate
# Install the matching CUDA-enabled PyTorch build into this environment first.
python -m pip install -r requirements-dev.txt
TORCH_CUDA_ARCH_LIST="8.0" python -m pip install --no-build-isolation -e .
```

Use the appropriate compute capability instead of `8.0` on a different GPU. The extension is forward-only and expects contiguous 2D CUDA tensors. No autograd, CPU native kernel, graph compiler integration, or attention operator is implemented.

```python
import torch
from cuda_softmax import softmax
x = torch.randn(1024, 512, device="cuda", dtype=torch.float16)
y = softmax(x)
torch.testing.assert_close(y, torch.softmax(x, dim=-1), rtol=2e-3, atol=2e-5)
```

## Correctness

```bash
python -m pytest -q
```

Tests cover both kernel paths, nonaligned widths, large row counts, empty tensors, mixed precision, extreme values, nondefault streams, and invalid inputs. GPU tests skip when CUDA is absent; CPU-only CI is a smoke check, not proof of CUDA correctness.

## Reproduce benchmarks

```bash
python -m benchmarks.run --dtype float32 --output results/a100-fp32.json
python -m benchmarks.run --dtype float16 --output results/a100-fp16.json
python -m benchmarks.run --dtype bfloat16 --output results/a100-bf16.json
nvidia-smi -q > results/gpu-environment.txt
nvcc --version >> results/gpu-environment.txt
```

The benchmark checks outputs against native PyTorch before timing; warms each method, rotates the method order across repeated batches, synchronizes the end CUDA event, and reports median microseconds per invocation. Measurements include GPU work and possible launch/queue gaps within the timed region, not isolated kernel duration or CPU end-to-end wall time. Results include raw per-batch samples. No CUDA Graph capture is used. Run with an otherwise idle GPU, repeat runs, and retain all shapes rather than cherry-picking.

Two explicitly distinct comparisons are reported: (1) fused versus the unfused sequence of max/subtract/exp/sum/divide, with FP32 arithmetic; (2) fused versus native PyTorch softmax. A gain against the unfused expression is not a claim of improvement over native PyTorch.

## Profile on GPU

```bash
nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
  --capture-range-end=stop -o results/fused-system \
  python -m benchmarks.profile --method fused --rows 4096 --cols 1024
ncu --profile-from-start off --set full -o results/fused-kernel \
  python -m benchmarks.profile --method fused --rows 4096 --cols 1024 --iterations 1
```

Repeat with `--method unfused` and `--method torch` and distinct output paths. For short rows use `--cols 128`. Profiler overhead changes timing; use the event benchmark for latency comparisons. Nsight Compute may require GPU performance-counter permissions. Report files are ignored by git by default; attach reviewed reports to a release or explicitly commit selected evidence.

## Coding challenge and automated grader

Read [the challenge](evaluation/challenge.md), then evaluate a trusted Python module exposing `softmax(x)`:

```bash
python -m evaluation.grade --module cuda_softmax
```

The grader scores the automated correctness and robustness portion of the rubric. A manual source and performance review is required for the remaining points. It does not call an LLM or run untrusted code safely.

## Layout

```text
csrc/                 CUDA C++ kernel and dispatcher binding
cuda_softmax/         Python interface and unfused reference
benchmarks/           Event benchmark and profiler entry point
tests/                Numerical and API correctness tests
evaluation/           Coding challenge and automated grader
docs/design.md        Architecture, trade-offs and limitations
results/              Evidence directory (initially unmeasured)
.github/workflows/    CPU-only smoke workflow
```

See [design notes](docs/design.md) for reduction and memory details, and [benchmark evidence](results/README.md) for the reporting protocol. Review, validate, and accurately attribute any assisted or reconstructed code before using it in an application.
