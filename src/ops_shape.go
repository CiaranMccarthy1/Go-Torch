package gotorch

import "fmt"

// viewOp builds an autograd node that shares storage with its input.
func viewOp(t *Tensor, shape []int, op Operation) *Tensor {
	if shapeSize(shape) != shapeSize(t.Shape) {
		panic(fmt.Sprintf("view size mismatch: shape %v (%d) vs input %v (%d)",
			shape, shapeSize(shape), t.Shape, shapeSize(t.Shape)))
	}
	res := &Tensor{
		storage: t.ensureStorage(),
		Shape:   append([]int(nil), shape...),
		ReqGrad: t.ReqGrad,
		Backend: resolveBackend(t),
		Op:      op,
		Parents: []*Tensor{t},
	}
	return res
}

// ReshapeOp is the autograd node for shape-only views.
type ReshapeOp struct {
	InShape []int
}

func (op ReshapeOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	// Both storages are flat with equal length, so accumulate directly.
	backend := resolveBackend(input, t)
	backend.AddInPlace(input.ensureGradStorage(shapeSize(input.Shape)), t.gradStorage)
}

// Reshape returns a view of t with a new shape (same element count).
// Use -1 once to infer a dimension, e.g. Reshape(t, []int{-1}).
func Reshape(t *Tensor, shape []int) *Tensor {
	resolved := resolveReshape(t.Shape, shape)
	return viewOp(t, resolved, ReshapeOp{InShape: append([]int(nil), t.Shape...)})
}

func resolveReshape(inShape, shape []int) []int {
	out := append([]int(nil), shape...)
	infer := -1
	known := 1
	for i, d := range out {
		if d == -1 {
			if infer != -1 {
				panic("Reshape: only one -1 dimension allowed")
			}
			infer = i
		} else if d <= 0 {
			panic(fmt.Sprintf("Reshape: invalid dimension %d", d))
		} else {
			known *= d
		}
	}
	total := shapeSize(inShape)
	if infer != -1 {
		if total%known != 0 {
			panic(fmt.Sprintf("Reshape: cannot infer -1 for shape %v with %d elements", shape, total))
		}
		out[infer] = total / known
	}
	if shapeSize(out) != total {
		panic(fmt.Sprintf("Reshape: shape %v (%d) mismatches input %v (%d)", shape, shapeSize(out), inShape, total))
	}
	return out
}

// Flatten collapses dims [startDim, endDim] (inclusive) into one.
// Flatten(t, 1) on [N, C, H, W] gives [N, C*H*W].
func Flatten(t *Tensor, startDim int, endDim ...int) *Tensor {
	rank := len(t.Shape)
	s := startDim
	if s < 0 {
		s += rank
	}
	e := rank - 1
	if len(endDim) > 0 {
		e = endDim[0]
		if e < 0 {
			e += rank
		}
	}
	if s < 0 || e >= rank || s > e {
		panic(fmt.Sprintf("Flatten: invalid dims %d..%d for shape %v", startDim, e, t.Shape))
	}
	flat := 1
	for i := s; i <= e; i++ {
		flat *= t.Shape[i]
	}
	out := append([]int(nil), t.Shape[:s]...)
	out = append(out, flat)
	out = append(out, t.Shape[e+1:]...)
	return viewOp(t, out, ReshapeOp{InShape: append([]int(nil), t.Shape...)})
}

// Squeeze removes all size-1 dims, or the given dim if specified.
func Squeeze(t *Tensor, dims ...int) *Tensor {
	if len(dims) == 0 {
		out := make([]int, 0, len(t.Shape))
		for _, d := range t.Shape {
			if d != 1 {
				out = append(out, d)
			}
		}
		if len(out) == 0 {
			out = []int{1}
		}
		return viewOp(t, out, ReshapeOp{InShape: append([]int(nil), t.Shape...)})
	}
	d := dims[0]
	if d < 0 {
		d += len(t.Shape)
	}
	if d < 0 || d >= len(t.Shape) {
		panic(fmt.Sprintf("Squeeze: dim %d out of range for shape %v", dims[0], t.Shape))
	}
	if t.Shape[d] != 1 {
		panic(fmt.Sprintf("Squeeze: dim %d has size %d, want 1 (shape %v)", dims[0], t.Shape[d], t.Shape))
	}
	out := append([]int(nil), t.Shape[:d]...)
	out = append(out, t.Shape[d+1:]...)
	if len(out) == 0 {
		out = []int{1}
	}
	return viewOp(t, out, ReshapeOp{InShape: append([]int(nil), t.Shape...)})
}

// Unsqueeze inserts a size-1 dim at position dim.
func Unsqueeze(t *Tensor, dim int) *Tensor {
	rank := len(t.Shape) + 1
	d := dim
	if d < 0 {
		d += rank
	}
	if d < 0 || d > len(t.Shape) {
		panic(fmt.Sprintf("Unsqueeze: dim %d out of range for shape %v", dim, t.Shape))
	}
	out := append([]int(nil), t.Shape[:d]...)
	out = append(out, 1)
	out = append(out, t.Shape[d:]...)
	return viewOp(t, out, ReshapeOp{InShape: append([]int(nil), t.Shape...)})
}

// Expand materializes t broadcasted to shape (which must be broadcast-compatible).
func Expand(t *Tensor, shape []int) *Tensor {
	want := broadcastShapes(t.Shape, shape)
	if len(want) != len(shape) {
		panic(fmt.Sprintf("Expand: shape %v not an expansion of %v", shape, t.Shape))
	}
	for i := range want {
		if want[i] != shape[i] {
			panic(fmt.Sprintf("Expand: shape %v not an expansion of %v", shape, t.Shape))
		}
	}
	backend := resolveBackend(t)
	data := backend.CopyToHost(t.ensureStorage())
	aStr := broadcastStrides(t.Shape, len(shape))
	oStr := outStrides(shape)
	n := shapeSize(shape)
	out := make([]float32, n)
	for flat := 0; flat < n; flat++ {
		rem := flat
		idx := 0
		for d := 0; d < len(shape); d++ {
			coord := rem / oStr[d]
			rem %= oStr[d]
			idx += coord * aStr[d]
		}
		out[flat] = data[idx]
	}
	res := newTensorFromStorage(backend.CopyToDevice(out), append([]int(nil), shape...), t.ReqGrad, backend)
	res.Op = ExpandOp{InShape: append([]int(nil), t.Shape...)}
	res.Parents = []*Tensor{t}
	return res
}

// ExpandOp accumulates by summing upstream grad back to the input shape.
type ExpandOp struct {
	InShape []int
}

func (op ExpandOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	reduced := reduceToShape(backend.CopyToHost(t.gradStorage), t.Shape, op.InShape)
	backend.AddInPlace(input.ensureGradStorage(shapeSize(input.Shape)), backend.CopyToDevice(reduced))
}

// PermuteOp reorders dimensions (data-moving, unlike Reshape).
type PermuteOp struct {
	Axes []int
}

func (op PermuteOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	g := backend.PermuteBackward(t.gradStorage, input.Shape, op.Axes)
	backend.AddInPlace(input.ensureGradStorage(shapeSize(input.Shape)), g)
}

// Permute reorders t's dimensions according to axes.
func Permute(t *Tensor, axes ...int) *Tensor {
	backend := resolveBackend(t)
	ax := validateAxes(axes, len(t.Shape))
	out := backend.PermuteForward(t.ensureStorage(), t.Shape, ax)
	res := newTensorFromStorage(out, permuteShape(t.Shape, ax), t.ReqGrad, backend)
	res.Op = PermuteOp{Axes: ax}
	res.Parents = []*Tensor{t}
	return res
}

// SwapDims exchanges two dimensions (supports negative indexing).
func SwapDims(t *Tensor, dimA, dimB int) *Tensor {
	rank := len(t.Shape)
	a, b := dimA, dimB
	if a < 0 {
		a += rank
	}
	if b < 0 {
		b += rank
	}
	if a < 0 || a >= rank || b < 0 || b >= rank {
		panic(fmt.Sprintf("SwapDims: dims %d, %d out of range for shape %v", dimA, dimB, t.Shape))
	}
	axes := make([]int, rank)
	for i := range axes {
		axes[i] = i
	}
	axes[a], axes[b] = axes[b], axes[a]
	return Permute(t, axes...)
}

// TransposeLastTwo swaps the last two dims (batch-safe matrix transpose).
func TransposeLastTwo(t *Tensor) *Tensor {
	if len(t.Shape) < 2 {
		panic(fmt.Sprintf("TransposeLastTwo needs rank >= 2, got shape %v", t.Shape))
	}
	return SwapDims(t, -1, -2)
}

// TransposeOp carries the gradient through the 2D Transpose.
type TransposeOp struct{}

func (op TransposeOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	rows, cols := input.Shape[0], input.Shape[1]
	g := backend.Transpose(t.gradStorage, cols, rows)
	backend.AddInPlace(input.ensureGradStorage(shapeSize(input.Shape)), g)
}
