# Go-Torch — Deep Learning Framework in Go

A reverse-mode autograd engine and tensor library in pure Go. The default
native backend has no external dependencies; a real WebGPU backend swaps in
behind a build tag without changing any operation signature.

## Architecture

`Tensor` wraps a `TensorStorage` struct rather than raw slices. Host access
is explicit (`Data()`, `Grad()`, `SetGrad(...)`). All compute dispatches
through a backend interface:

- **`NativeBackend`** (default): block-tiled MatMul with partitioned
  goroutines for cache locality; pure standard library.
- **`WebGPUBackend`** (`-tags wgpu`, on [gogpu/wgpu](https://github.com/gogpu/wgpu)):
  GPU-resident storage with WGSL shaders for MatMul, Transpose, ReLU, Embed,
  in-place accumulation and Adam; other ops fall back to host.
  `NewWebGPUBackendAuto()` picks an adapter (`GOGPU_GRAPHICS_API` selects
  Vulkan/DX12/Metal/GL); `SetDefaultBackend(...)` switches the framework over.

**Ops:** MatMul (2D + broadcast batched), Transpose, Permute,
Reshape/Flatten/Squeeze/Unsqueeze/Expand, ReLU, Tanh, Sigmoid, GELU, SiLU,
LeakyReLU, Softmax, LogSoftmax, Add/Sub/Mul/Div with NumPy broadcasting,
Scale, Pow/Sqrt/Exp/Log, Embeddings, Hierarchical Softmax, Sum/Mean
reductions, CrossEntropy/MSE/BCEWithLogits losses, LayerNorm (trainable
affine), BatchNorm, GroupNorm, Dropout, `ClipGradNorm`, SGD (+momentum),
Adam, Step/Exponential/Cosine/LinearWarmup schedulers.

**Modules:** `Sequential`, `Linear`, `Embedding`, norms, `Dropout`,
multi-head attention, `TransformerBlock`, and crash-safe binary
save/load (`SaveModule`/`LoadModule`).

## Performance

Native backend, i7-1165G7 (`go test ./tests -run ^$ -bench BenchmarkMatMul -benchmem`):

| Operation | Size | ns/op | B/op | allocs/op |
|---|---|---:|---:|---:|
| MatMul Forward | 128×128×128 | 356,929 | 131,858 | 26 |
| MatMul Forward | 256×256×256 | 2,495,021 | 525,076 | 26 |
| MatMul Backward | 128×128×128 | 1,157,415 | 460,949 | 75 |
| MatMul Backward | 256×256×256 | 8,081,391 | 1,840,792 | 75 |

## Usage

```go
package main

import (
    "fmt"
    gt "github.com/CiaranMccarthy1/go-torch/src"
)

func main() {
    A := gt.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
    B := gt.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int{3, 2}, true)

    C := gt.MatMul(A, B)
    fmt.Println(C.Data()) // forward output

    C.SetGrad([]float32{1, 1, 1, 1})
    C.Backward()
    fmt.Println(A.Grad()) // verified against finite differences
}
```

More examples in `examples/`.

## Tests

Gradients are validated against finite differences, not just unit
assertions. Coverage: matmul/softmax/broadcast/loss gradient checks, op
suites (activations, reductions, norms, attention, `TransformerBlock`),
optimizer/scheduler convergence, an end-to-end classifier, checkpoint
atomicity, `ClipGradNorm`, and the WebGPU suite (CPU parity, shader ops).

```bash
go test ./...          # native
go test -tags wgpu ./tests   # WebGPU backend
go test -race ./tests
```

## Installation

```bash
go get github.com/CiaranMccarthy1/go-torch
```

Go 1.25+ · Native backend: pure standard library · WebGPU optional via `-tags wgpu`
