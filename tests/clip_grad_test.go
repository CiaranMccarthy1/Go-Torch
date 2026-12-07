package gotorch_test

import (
	"math"
	"testing"

	gotorch "github.com/CiaranMccarthy1/go-torch/src"
)

func TestClipGradNormScales(t *testing.T) {
	param := gotorch.NewTensor(nil, []int{2, 2}, true)
	param.SetGrad([]float32{3, 4, 0, 0})

	norm := gotorch.ClipGradNorm([]*gotorch.Tensor{param}, 2)
	if math.Abs(float64(norm-5)) > 1e-6 {
		t.Fatalf("unexpected norm: got=%f want=5", norm)
	}

	requireCloseSlice(t, "clip grad", param.Grad(), []float32{1.2, 1.6, 0, 0}, 1e-6)
}

func TestClipGradNormLargeFiniteGradient(t *testing.T) {
	param := gotorch.NewTensor(nil, []int{1}, true)
	const g float32 = 1e20
	param.SetGrad([]float32{g})
	if norm := gotorch.ClipGradNorm([]*gotorch.Tensor{param}, 2); norm != g {
		t.Fatalf("unexpected norm: got %g, want %g", norm, g)
	}
	requireCloseSlice(t, "clipped large gradient", param.Grad(), []float32{2}, 1e-6)
}
