package gotorch

import "fmt"

type SumOp struct {
	Dim     int
	KeepDim bool
	InShape []int
}

func (op SumOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	inputGrad := input.ensureGradStorage(shapeSize(input.Shape))
	grad := broadcastReduceGrad(backend, t.gradStorage, op.InShape, op.Dim, op.KeepDim, 1.0)
	backend.AddInPlace(inputGrad, grad)
}

// Sum reduces tensor t along dim by summation.
// If keepDim is true the reduced dimension is kept with size 1,
// otherwise it is removed (mirroring PyTorch).
func Sum(t *Tensor, dim int, keepDim ...bool) *Tensor {
	keep := false
	if len(keepDim) > 0 {
		keep = keepDim[0]
	}
	if len(t.Shape) == 0 {
		panic("cannot reduce scalar tensor along a dimension; use SumAll for scalars")
	}
	backend := resolveBackend(t)
	out := backend.SumReduce(t.ensureStorage(), t.Shape, dim, keep)
	outShape := reducedShape(t.Shape, dim, keep)
	res := newTensorFromStorage(out, outShape, t.ReqGrad, backend)
	res.Op = SumOp{Dim: dim, KeepDim: keep, InShape: append([]int(nil), t.Shape...)}
	res.Parents = []*Tensor{t}
	return res
}

type MeanOp struct {
	Dim     int
	KeepDim bool
	InShape []int
	Count   int
}

func (op MeanOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	inputGrad := input.ensureGradStorage(shapeSize(input.Shape))
	grad := broadcastReduceGrad(backend, t.gradStorage, op.InShape, op.Dim, op.KeepDim, 1.0/float32(op.Count))
	backend.AddInPlace(inputGrad, grad)
}

// Mean reduces tensor t along dim by averaging. See Sum for keepDim semantics.
func Mean(t *Tensor, dim int, keepDim ...bool) *Tensor {
	keep := false
	if len(keepDim) > 0 {
		keep = keepDim[0]
	}
	if len(t.Shape) == 0 {
		panic("cannot reduce scalar tensor along a dimension; use MeanAll for scalars")
	}
	backend := resolveBackend(t)
	out := backend.MeanReduce(t.ensureStorage(), t.Shape, dim, keep)
	outShape := reducedShape(t.Shape, dim, keep)
	d := dim
	if d < 0 {
		d += len(t.Shape)
	}
	if d < 0 || d >= len(t.Shape) {
		panic(fmt.Sprintf("dimension out of range: dim=%d for shape %v", dim, t.Shape))
	}
	res := newTensorFromStorage(out, outShape, t.ReqGrad, backend)
	res.Op = MeanOp{Dim: dim, KeepDim: keep, InShape: append([]int(nil), t.Shape...), Count: t.Shape[d]}
	res.Parents = []*Tensor{t}
	return res
}

// broadcastReduceGrad spreads a reduction's upstream gradient back to the
// input shape, scaling by `scale` (1 for sum, 1/n for mean).
func broadcastReduceGrad(backend Backend, gradOut TensorStorage, inShape []int, dim int, keepDim bool, scale float32) TensorStorage {
	d := dim
	if d < 0 {
		d += len(inShape)
	}
	gradData := backend.CopyToHost(gradOut)

	outer, n, inner := 1, inShape[d], 1
	for i := 0; i < d; i++ {
		outer *= inShape[i]
	}
	for i := d + 1; i < len(inShape); i++ {
		inner *= inShape[i]
	}

	out := make([]float32, shapeSize(inShape))
	for o := 0; o < outer; o++ {
		for i := 0; i < inner; i++ {
			g := gradData[o*inner+i] * scale
			for j := 0; j < n; j++ {
				out[(o*n+j)*inner+i] = g
			}
		}
	}
	return backend.CopyToDevice(out)
}

// SumAll reduces all elements of t to a scalar (shape [1]).
// If t is already scalar it is returned as-is.
func SumAll(t *Tensor) *Tensor {
	out := t
	for shapeSize(out.Shape) > 1 {
		out = Sum(out, 0)
	}
	return out
}

// MeanAll reduces all elements of t to their mean as a scalar (shape [1]).
// If t is already scalar it is returned as-is.
func MeanAll(t *Tensor) *Tensor {
	out := t
	for shapeSize(out.Shape) > 1 {
		out = Mean(out, 0)
	}
	return out
}
