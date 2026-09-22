package gotorch

import (
	"fmt"
)

type MatMulOp struct{}

func (op MatMulOp) Backward(t *Tensor) {
	a, b := t.Parents[0], t.Parents[1]
	M, K, N := a.Shape[0], a.Shape[1], b.Shape[1]
	backend := resolveBackend(t, a, b)
	if t.gradStorage == nil {
		return
	}

	gradA, gradB := backend.MatMulBackward(a.ensureStorage(), b.ensureStorage(), t.gradStorage, M, K, N, a.ReqGrad, b.ReqGrad)

	if a.ReqGrad {
		gradAStorage := a.ensureGradStorage(M * K)
		backend.AddInPlace(gradAStorage, gradA)
	}

	if b.ReqGrad {
		gradBStorage := b.ensureGradStorage(K * N)
		backend.AddInPlace(gradBStorage, gradB)
	}
}

func MatMul(a, b *Tensor) *Tensor {
	if len(a.Shape) < 2 || len(b.Shape) < 2 {
		panic(fmt.Sprintf("MatMul needs rank >= 2 tensors, got shapes %v and %v (unsqueeze vectors first)", a.Shape, b.Shape))
	}
	ar, br := len(a.Shape), len(b.Shape)
	if a.Shape[ar-1] != b.Shape[br-2] {
		panic(fmt.Sprintf(
			"MatMul shape mismatch: a %v (K=%d) requires b with K=%d at dim %d, got b %v",
			a.Shape, a.Shape[ar-1], a.Shape[ar-1], br-2, b.Shape,
		))
	}
	if ar == 2 && br == 2 {
		M, K, N := a.Shape[0], a.Shape[1], b.Shape[1]
		backend := resolveBackend(a, b)
		out := backend.MatMulForward(a.ensureStorage(), b.ensureStorage(), M, K, N)

		res := newTensorFromStorage(out, []int{M, N}, a.ReqGrad || b.ReqGrad, backend)
		res.Op = MatMulOp{}
		res.Parents = []*Tensor{a, b}
		return res
	}

	return BatchedMatMul(a, b)
}

// BatchedMatMulOp handles [..., M, K] x [..., K, N] with broadcast batches.
type BatchedMatMulOp struct {
	AShape []int
	BShape []int
}

func (op BatchedMatMulOp) Backward(t *Tensor) {
	a, b := t.Parents[0], t.Parents[1]
	if t.gradStorage == nil {
		return
	}
	backend := resolveBackend(t, a, b)
	gradA, gradB := backend.BatchedMatMulBackward(
		a.ensureStorage(), b.ensureStorage(), t.gradStorage,
		op.AShape, op.BShape, a.ReqGrad, b.ReqGrad)
	if a.ReqGrad && gradA != nil {
		backend.AddInPlace(a.ensureGradStorage(shapeSize(a.Shape)), gradA)
	}
	if b.ReqGrad && gradB != nil {
		backend.AddInPlace(b.ensureGradStorage(shapeSize(b.Shape)), gradB)
	}
}

// BatchedMatMul multiplies [..., M, K] by [..., K, N], broadcasting batch dims.
func BatchedMatMul(a, b *Tensor) *Tensor {
	ar, br := len(a.Shape), len(b.Shape)
	if ar < 2 || br < 2 {
		panic(fmt.Sprintf("BatchedMatMul needs rank >= 2, got %v and %v", a.Shape, b.Shape))
	}
	if a.Shape[ar-1] != b.Shape[br-2] {
		panic(fmt.Sprintf("BatchedMatMul inner mismatch: %v vs %v", a.Shape, b.Shape))
	}
	backend := resolveBackend(a, b)
	out := backend.BatchedMatMulForward(a.ensureStorage(), b.ensureStorage(), a.Shape, b.Shape)

	batchShape := broadcastShapes(a.Shape[:ar-2], b.Shape[:br-2])
	outShape := append(append([]int(nil), batchShape...), a.Shape[ar-2], b.Shape[br-1])

	res := newTensorFromStorage(out, outShape, a.ReqGrad || b.ReqGrad, backend)
	res.Op = BatchedMatMulOp{AShape: append([]int(nil), a.Shape...), BShape: append([]int(nil), b.Shape...)}
	res.Parents = []*Tensor{a, b}
	return res
}
