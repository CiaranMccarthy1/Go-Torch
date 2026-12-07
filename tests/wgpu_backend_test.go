//go:build wgpu

package gotorch_test

import (
	"math"
	"testing"

	gotorch "github.com/CiaranMccarthy1/go-torch/src"
)

func getGPUBackend(t *testing.T) gotorch.Backend {
	t.Helper()
	b, err := gotorch.NewWebGPUBackendAuto()
	if err != nil {
		t.Skipf("no wgpu device available: %v", err)
	}
	return b
}

func approxEqual(a, b []float32, tol float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if diff := a[i] - b[i]; diff > tol || diff < -tol {
			return false
		}
	}
	return true
}

func TestWGPU_NewStorageRoundtrip(t *testing.T) {
	gpu := getGPUBackend(t)
	data := []float32{1, 2, 3, 4, 5}
	s := gpu.NewStorage(data, 5)
	got := gpu.CopyToHost(s)
	if !approxEqual(got, data, 1e-6) {
		t.Fatalf("roundtrip failed: got %v, want %v", got, data)
	}
}

func TestWGPU_ZeroStorage(t *testing.T) {
	gpu := getGPUBackend(t)
	s := gpu.ZeroStorage(4)
	got := s.Data()
	want := []float32{0, 0, 0, 0}
	if !approxEqual(got, want, 1e-6) {
		t.Fatalf("zero storage: got %v, want %v", got, want)
	}
}

func TestWGPU_ReLUForward(t *testing.T) {
	gpu := getGPUBackend(t)
	data := []float32{-2, -1, 0, 1, 2}
	s := gpu.NewStorage(data, 5)
	out := gpu.ReLUForward(s)
	got := out.Data()
	want := []float32{0, 0, 0, 1, 2}
	if !approxEqual(got, want, 1e-6) {
		t.Fatalf("relu: got %v, want %v", got, want)
	}
}

func TestWGPU_ReLUBackward(t *testing.T) {
	gpu := getGPUBackend(t)
	input := gpu.NewStorage([]float32{-1, 0.5, 0, 2}, 4)
	gradOut := gpu.NewStorage([]float32{1, 1, 1, 1}, 4)
	out := gpu.ReLUBackward(input, gradOut)
	got := out.Data()
	want := []float32{0, 1, 0, 1}
	if !approxEqual(got, want, 1e-6) {
		t.Fatalf("relu backward: got %v, want %v", got, want)
	}
}

func TestWGPU_Transpose(t *testing.T) {
	gpu := getGPUBackend(t)
	// 2x3 matrix
	data := []float32{1, 2, 3, 4, 5, 6}
	s := gpu.NewStorage(data, 6)
	out := gpu.Transpose(s, 2, 3)
	got := out.Data()
	// Transposed to 3x2
	want := []float32{1, 4, 2, 5, 3, 6}
	if !approxEqual(got, want, 1e-6) {
		t.Fatalf("transpose: got %v, want %v", got, want)
	}
}

func TestWGPU_MatMulForward(t *testing.T) {
	gpu := getGPUBackend(t)
	// A: 2x3, B: 3x2
	a := gpu.NewStorage([]float32{1, 2, 3, 4, 5, 6}, 6)
	b := gpu.NewStorage([]float32{7, 8, 9, 10, 11, 12}, 6)
	out := gpu.MatMulForward(a, b, 2, 3, 2)
	got := out.Data()
	// [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
	// [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
	want := []float32{58, 64, 139, 154}
	if !approxEqual(got, want, 1e-3) {
		t.Fatalf("matmul: got %v, want %v", got, want)
	}
}

func TestWGPU_MatMulMatchesCPU(t *testing.T) {
	gpu := getGPUBackend(t)
	cpu := &gotorch.NativeBackend{}

	m, k, n := 32, 16, 24
	aData := make([]float32, m*k)
	bData := make([]float32, k*n)
	for i := range aData {
		aData[i] = float32(i%7) * 0.1
	}
	for i := range bData {
		bData[i] = float32(i%5) * 0.1
	}

	cpuOut := cpu.MatMulForward(cpu.NewStorage(aData, m*k), cpu.NewStorage(bData, k*n), m, k, n)
	gpuOut := gpu.MatMulForward(gpu.NewStorage(aData, m*k), gpu.NewStorage(bData, k*n), m, k, n)

	if !approxEqual(cpuOut.Data(), gpuOut.Data(), 1e-3) {
		t.Fatal("matmul GPU vs CPU mismatch")
	}
}

func TestWGPU_AddInPlace(t *testing.T) {
	gpu := getGPUBackend(t)
	dst := gpu.NewStorage([]float32{1, 2, 3}, 3)
	src := gpu.NewStorage([]float32{10, 20, 30}, 3)
	gpu.AddInPlace(dst, src)
	got := dst.Data()
	want := []float32{11, 22, 33}
	if !approxEqual(got, want, 1e-6) {
		t.Fatalf("add inplace: got %v, want %v", got, want)
	}
}

func TestWGPU_ZeroBuffer(t *testing.T) {
	gpu := getGPUBackend(t)
	s := gpu.NewStorage([]float32{1, 2, 3}, 3)
	gpu.ZeroBuffer(s)
	got := s.Data()
	want := []float32{0, 0, 0}
	if !approxEqual(got, want, 1e-6) {
		t.Fatalf("zero buffer: got %v, want %v", got, want)
	}
}

func TestWGPU_EmbedForward(t *testing.T) {
	gpu := getGPUBackend(t)
	// 3 words, dim 2
	weights := gpu.NewStorage([]float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 6)
	indices := gpu.NewStorage([]float32{2, 0}, 2)
	out := gpu.EmbedForward(weights, indices, 2, 2)
	got := out.Data()
	want := []float32{0.5, 0.6, 0.1, 0.2}
	if !approxEqual(got, want, 1e-5) {
		t.Fatalf("embed: got %v, want %v", got, want)
	}
}

func TestWGPU_AdamStep(t *testing.T) {
	gpu := getGPUBackend(t)
	cpu := &gotorch.NativeBackend{}

	data := []float32{1.0, 2.0, 3.0}
	grad := []float32{0.1, 0.2, 0.3}
	lr := float32(0.001)
	beta1 := float32(0.9)
	beta2 := float32(0.999)
	eps := float32(1e-8)

	gpuP := gpu.NewStorage(append([]float32{}, data...), 3)
	gpuG := gpu.NewStorage(append([]float32{}, grad...), 3)
	gpuM := gpu.ZeroStorage(3)
	gpuV := gpu.ZeroStorage(3)

	cpuP := cpu.NewStorage(append([]float32{}, data...), 3)
	cpuG := cpu.NewStorage(append([]float32{}, grad...), 3)
	cpuM := cpu.ZeroStorage(3)
	cpuV := cpu.ZeroStorage(3)

	for step := 1; step <= 3; step++ {
		gpu.AdamStep(gpuP, gpuG, gpuM, gpuV, lr, beta1, beta2, eps, step)
		cpu.AdamStep(cpuP, cpuG, cpuM, cpuV, lr, beta1, beta2, eps, step)
	}

	if !approxEqual(gpuP.Data(), cpuP.Data(), 1e-4) {
		t.Fatalf("adam params: GPU %v vs CPU %v", gpuP.Data(), cpuP.Data())
	}
}

func TestWGPU_IntegrationForwardBackward(t *testing.T) {
	gpu := getGPUBackend(t)
	gotorch.SetDefaultBackend(gpu)
	defer gotorch.SetDefaultBackend(&gotorch.NativeBackend{})

	a := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{2, 2}, true)
	b := gotorch.NewTensor([]float32{5, 6, 7, 8}, []int{2, 2}, true)

	c := gotorch.MatMul(a, b)
	d := gotorch.ReLU(c)

	// Set grad to all ones for 2x2
	d.SetGrad([]float32{1, 1, 1, 1})
	d.Backward()

	gradA := a.Grad()
	gradB := b.Grad()

	if gradA == nil || gradB == nil {
		t.Fatal("gradients should not be nil")
	}

	// Verify gradients are finite
	for i, g := range gradA {
		if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
			t.Fatalf("gradA[%d] is not finite: %f", i, g)
		}
	}
	for i, g := range gradB {
		if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
			t.Fatalf("gradB[%d] is not finite: %f", i, g)
		}
	}
}

func TestWGPU_ClippedAdamMatchesCPU(t *testing.T) {
	gpu := getGPUBackend(t)
	cpuParam := gotorch.NewTensorWithBackend(nil, []int{2}, true, &gotorch.NativeBackend{})
	gpuParam := gotorch.NewTensorWithBackend(nil, []int{2}, true, gpu)
	cpuParams, gpuParams := []*gotorch.Tensor{cpuParam}, []*gotorch.Tensor{gpuParam}
	cpuAdam := gotorch.NewAdam(cpuParams, 0.1, 0, 0, 0)
	gpuAdam := gotorch.NewAdam(gpuParams, 0.1, 0, 0, 0)
	for step, grad := range [][]float32{{3, 4}, {-80, 60}} {
		cpuParam.SetGrad(grad)
		gpuParam.SetGrad(grad)
		gotorch.ClipGradNorm(cpuParams, 2)
		gotorch.ClipGradNorm(gpuParams, 2)
		cpuAdam.Step()
		gpuAdam.Step()
		requireCloseSlice(t, "clipped Adam step", gpuParam.Data(), cpuParam.Data(), 1e-5)
		if math.IsNaN(float64(gpuParam.Data()[0])) || math.IsNaN(float64(gpuParam.Data()[1])) {
			t.Fatalf("step %d produced NaN", step+1)
		}
	}
}
