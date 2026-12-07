package gotorch

import "math"

func Transpose(t *Tensor) *Tensor {
	if len(t.Shape) != 2 {
		panic("Transpose expects a 2D tensor; use TransposeLastTwo/Permute for higher ranks")
	}
	rows, cols := t.Shape[0], t.Shape[1]
	backend := resolveBackend(t)
	out := backend.Transpose(t.ensureStorage(), rows, cols)
	res := newTensorFromStorage(out, []int{cols, rows}, t.ReqGrad, backend)
	res.Op = TransposeOp{}
	res.Parents = []*Tensor{t}
	return res
}

// ClipGradNorm returns the pre-clip norm, or +Inf if it exceeds float32 range.
func ClipGradNorm(tensors []*Tensor, maxNorm float32) float32 {
	if maxNorm <= 0 || math.IsNaN(float64(maxNorm)) {
		panic("maxNorm must be positive")
	}

	var sum float64
	for _, t := range tensors {
		if t == nil || t.gradStorage == nil {
			continue
		}
		gradData := t.gradStorage.Data()
		for _, g := range gradData {
			if !isFinite32(g) {
				panic("non-finite gradient in ClipGradNorm")
			}
			sum += float64(g) * float64(g)
		}
	}

	norm := math.Sqrt(sum)
	if norm <= float64(maxNorm) {
		return float32(norm)
	}
	scale := float64(maxNorm) / norm

	for _, t := range tensors {
		if t == nil || t.gradStorage == nil {
			continue
		}
		backend := resolveBackend(t)
		gradData := backend.CopyToHost(t.gradStorage)
		scaled := make([]float32, len(gradData))
		for i, g := range gradData {
			scaled[i] = float32(float64(g) * scale)
		}
		t.gradStorage = backend.CopyToDevice(scaled)
	}

	return float32(norm)
}

// ZeroGradAll clears gradients on every tensor in the list.
// Like PyTorch, gradients accumulate across Backward() calls, so call this
// (or the optimizer's ZeroGrad) at the start of each training iteration.
func ZeroGradAll(tensors []*Tensor) {
	for _, t := range tensors {
		if t != nil {
			t.ZeroGrad()
		}
	}
}
