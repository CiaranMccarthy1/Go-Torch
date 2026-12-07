package gotorch_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	gotorch "github.com/CiaranMccarthy1/go-torch/src"
)

func TestBroadcastAddRowVector(t *testing.T) {
	a := gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	b := gotorch.NewTensor([]float32{10, 20, 30}, []int{3}, true)
	out := gotorch.Add(a, b)
	if len(out.Shape) != 2 || out.Shape[0] != 2 || out.Shape[1] != 3 {
		t.Fatalf("add shape: got %v want [2 3]", out.Shape)
	}
	requireCloseSlice(t, "add fwd", out.Data(), []float32{11, 22, 33, 14, 25, 36}, 1e-6)

	out.SetGrad([]float32{1, 1, 1, 1, 1, 1})
	out.Backward()
	requireCloseSlice(t, "add gradA", a.Grad(), []float32{1, 1, 1, 1, 1, 1}, 1e-6)
	// b broadcast over 2 rows: grad sums rows.
	requireCloseSlice(t, "add gradB", b.Grad(), []float32{2, 2, 2}, 1e-6)
}

func TestBroadcastScalarZeroD(t *testing.T) {
	a := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{2, 2}, true)
	s := gotorch.Scalar(10)
	out := gotorch.Add(a, s)
	requireCloseSlice(t, "scalar add", out.Data(), []float32{11, 12, 13, 14}, 1e-6)
	out.SetGrad([]float32{1, 1, 1, 1})
	out.Backward()
	requireCloseSlice(t, "scalar add gradA", a.Grad(), []float32{1, 1, 1, 1}, 1e-6)
}

func TestMulDivBroadcastFiniteDifference(t *testing.T) {
	const eps float32 = 1e-3
	aData := []float32{1, 2, 3, 4, 5, 6}
	bData := []float32{2, 0.5, -1}

	// Mul: [2,3] * [3].
	a := gotorch.NewTensor(append([]float32(nil), aData...), []int{2, 3}, true)
	b := gotorch.NewTensor(append([]float32(nil), bData...), []int{3}, true)
	out := gotorch.Mul(a, b)
	upstream := []float32{1, -1, 2, 0.5, -0.5, 1.5}
	out.SetGrad(append([]float32(nil), upstream...))
	out.Backward()

	numA := make([]float32, 6)
	probe := append([]float32(nil), aData...)
	for i := range probe {
		orig := probe[i]
		probe[i] = orig + eps
		plus := dotSlice(elemMulNaive(probe, bData, 2, 3), upstream)
		probe[i] = orig - eps
		minus := dotSlice(elemMulNaive(probe, bData, 2, 3), upstream)
		numA[i] = (plus - minus) / (2 * eps)
		probe[i] = orig
	}
	requireCloseSlice(t, "mul gradA", a.Grad(), numA, 2e-2)

	numB := make([]float32, 3)
	probeB := append([]float32(nil), bData...)
	for i := range probeB {
		orig := probeB[i]
		probeB[i] = orig + eps
		plus := dotSlice(elemMulNaive(aData, probeB, 2, 3), upstream)
		probeB[i] = orig - eps
		minus := dotSlice(elemMulNaive(aData, probeB, 2, 3), upstream)
		numB[i] = (plus - minus) / (2 * eps)
		probeB[i] = orig
	}
	requireCloseSlice(t, "mul gradB", b.Grad(), numB, 2e-2)

	// Div: [2,2] / [2] with nonzero divisor.
	cData := []float32{3, 5, 7, 9}
	dData := []float32{2, 4}
	c := gotorch.NewTensor(append([]float32(nil), cData...), []int{2, 2}, true)
	d := gotorch.NewTensor(append([]float32(nil), dData...), []int{2}, true)
	outD := gotorch.Div(c, d)
	upD := []float32{1, 2, 3, 4}
	outD.SetGrad(append([]float32(nil), upD...))
	outD.Backward()

	numC := make([]float32, 4)
	probeC := append([]float32(nil), cData...)
	for i := range probeC {
		orig := probeC[i]
		probeC[i] = orig + eps
		plus := dotSlice(elemDivNaive(probeC, dData, 2, 2), upD)
		probeC[i] = orig - eps
		minus := dotSlice(elemDivNaive(probeC, dData, 2, 2), upD)
		numC[i] = (plus - minus) / (2 * eps)
		probeC[i] = orig
	}
	requireCloseSlice(t, "div gradC", c.Grad(), numC, 2e-2)

	numD := make([]float32, 2)
	probeD := append([]float32(nil), dData...)
	for i := range probeD {
		orig := probeD[i]
		probeD[i] = orig + eps
		plus := dotSlice(elemDivNaive(cData, probeD, 2, 2), upD)
		probeD[i] = orig - eps
		minus := dotSlice(elemDivNaive(cData, probeD, 2, 2), upD)
		numD[i] = (plus - minus) / (2 * eps)
		probeD[i] = orig
	}
	requireCloseSlice(t, "div gradD", d.Grad(), numD, 2e-2)
}

func elemMulNaive(a, b []float32, rows, cols int) []float32 {
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			out[r*cols+c] = a[r*cols+c] * b[c]
		}
	}
	return out
}

func elemDivNaive(a, b []float32, rows, cols int) []float32 {
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			out[r*cols+c] = a[r*cols+c] / b[c]
		}
	}
	return out
}

func TestScalePowSqrtExpLog(t *testing.T) {
	x := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{4}, true)
	sc := gotorch.Scale(x, 2.5)
	requireCloseSlice(t, "scale", sc.Data(), []float32{2.5, 5, 7.5, 10}, 1e-6)
	sc.SetGrad([]float32{1, 1, 1, 1})
	sc.Backward()
	requireCloseSlice(t, "scale grad", x.Grad(), []float32{2.5, 2.5, 2.5, 2.5}, 1e-6)

	p := gotorch.Pow(gotorch.NewTensor([]float32{2, 3}, []int{2}, false), 2)
	requireCloseSlice(t, "pow", p.Data(), []float32{4, 9}, 1e-6)

	sq := gotorch.Sqrt(gotorch.NewTensor([]float32{4, 9}, []int{2}, false))
	requireCloseSlice(t, "sqrt", sq.Data(), []float32{2, 3}, 1e-5)

	e := gotorch.Exp(gotorch.NewTensor([]float32{0, 1}, []int{2}, false))
	requireCloseSlice(t, "exp", e.Data(), []float32{1, float32(math.E)}, 1e-5)

	l := gotorch.Log(gotorch.NewTensor([]float32{1, float32(math.E)}, []int{2}, false))
	requireCloseSlice(t, "log", l.Data(), []float32{0, 1}, 1e-5)

	// Finite-diff through a composed expression: log(exp(x^2)).
	data := []float32{0.5, -0.3, 1.2}
	in := gotorch.NewTensor(append([]float32(nil), data...), []int{3}, true)
	y := gotorch.Log(gotorch.Exp(gotorch.Pow(in, 2)))
	y.SetGrad([]float32{1, 1, 1})
	y.Backward()
	const eps float32 = 1e-3
	num := make([]float32, 3)
	probe := append([]float32(nil), data...)
	for i := range probe {
		orig := probe[i]
		probe[i] = orig + eps
		plus := probe[i] * probe[i]
		probe[i] = orig - eps
		minus := probe[i] * probe[i]
		num[i] = (plus - minus) / (2 * eps)
		probe[i] = orig
	}
	requireCloseSlice(t, "composed grad", in.Grad(), num, 2e-2)
}

func TestReshapeSqueezeUnsqueezeFlatten(t *testing.T) {
	x := gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	r := gotorch.Reshape(x, []int{3, 2})
	if r.Shape[0] != 3 || r.Shape[1] != 2 {
		t.Fatalf("reshape shape: %v", r.Shape)
	}
	requireCloseSlice(t, "reshape data", r.Data(), []float32{1, 2, 3, 4, 5, 6}, 1e-6)
	r.SetGrad([]float32{1, 2, 3, 4, 5, 6})
	r.Backward()
	// Flat accumulation: grad flows back with same flat values.
	requireCloseSlice(t, "reshape grad", x.Grad(), []float32{1, 2, 3, 4, 5, 6}, 1e-6)

	ri := gotorch.Reshape(gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{4}, false), []int{-1, 2})
	if ri.Shape[0] != 2 || ri.Shape[1] != 2 {
		t.Fatalf("reshape -1: %v", ri.Shape)
	}

	u := gotorch.Unsqueeze(gotorch.NewTensor([]float32{1, 2, 3}, []int{3}, false), 0)
	if len(u.Shape) != 2 || u.Shape[0] != 1 || u.Shape[1] != 3 {
		t.Fatalf("unsqueeze: %v", u.Shape)
	}
	s := gotorch.Squeeze(u)
	if len(s.Shape) != 1 || s.Shape[0] != 3 {
		t.Fatalf("squeeze: %v", s.Shape)
	}

	f := gotorch.Flatten(gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6, 7, 8}, []int{2, 2, 2}, false), 1)
	if len(f.Shape) != 2 || f.Shape[0] != 2 || f.Shape[1] != 4 {
		t.Fatalf("flatten: %v", f.Shape)
	}

	// Views share storage: mutating through one view is visible in the other.
	// (Reshape is a true view, like PyTorch.)
	x2 := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{2, 2}, false)
	v := gotorch.Reshape(x2, []int{4})
	if &v.Data()[0] != &x2.Data()[0] {
		t.Fatal("reshape should share storage (view semantics)")
	}
}

func TestExpand(t *testing.T) {
	x := gotorch.NewTensor([]float32{1, 2, 3}, []int{3}, true)
	e := gotorch.Expand(gotorch.Unsqueeze(x, 0), []int{2, 3})
	requireCloseSlice(t, "expand", e.Data(), []float32{1, 2, 3, 1, 2, 3}, 1e-6)
	e.SetGrad([]float32{1, 1, 1, 1, 1, 1})
	e.Backward()
	requireCloseSlice(t, "expand grad", x.Grad(), []float32{2, 2, 2}, 1e-6)
}

func TestPermuteSwapTranspose(t *testing.T) {
	data := make([]float32, 2*3*4)
	for i := range data {
		data[i] = float32(i)
	}
	x := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3, 4}, true)
	p := gotorch.Permute(x, 2, 0, 1)
	if len(p.Shape) != 3 || p.Shape[0] != 4 || p.Shape[1] != 2 || p.Shape[2] != 3 {
		t.Fatalf("permute shape: %v", p.Shape)
	}
	// p[f, i, j] should equal x[i, j, f].
	pd := p.Data()
	for f := 0; f < 4; f++ {
		for i := 0; i < 2; i++ {
			for j := 0; j < 3; j++ {
				if pd[(f*2+i)*3+j] != data[(i*3+j)*4+f] {
					t.Fatalf("permute value at [%d,%d,%d]", f, i, j)
				}
			}
		}
	}
	// Backward: grad must equal inverse-permuted upstream.
	up := make([]float32, 24)
	for i := range up {
		up[i] = float32(i)*0.5 + 1
	}
	p.SetGrad(append([]float32(nil), up...))
	p.Backward()
	// Inverse of [2,0,1] is [1,2,0]: expected[i,j,f] = up[f,i,j].
	g := x.Grad()
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			for f := 0; f < 4; f++ {
				if g[(i*3+j)*4+f] != up[(f*2+i)*3+j] {
					t.Fatalf("permute grad at [%d,%d,%d]", i, j, f)
				}
			}
		}
	}

	// 2D Transpose now carries gradients (regression: previously silent).
	m := gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	mt := gotorch.Transpose(m)
	mt.SetGrad([]float32{1, 2, 3, 4, 5, 6})
	mt.Backward()
	// grad(m) = transpose(grad(mt)): [[1,2],[3,4],[5,6]]^T = [[1,3,5],[2,4,6]].
	requireCloseSlice(t, "transpose grad", m.Grad(), []float32{1, 3, 5, 2, 4, 6}, 1e-6)

	// TransposeLastTwo on rank 3.
	t3 := gotorch.TransposeLastTwo(gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3, 4}, false))
	if t3.Shape[0] != 2 || t3.Shape[1] != 4 || t3.Shape[2] != 3 {
		t.Fatalf("transposeLastTwo shape: %v", t3.Shape)
	}
}

func naiveBatchMatMul(a, b []float32, batches, m, k, n int) []float32 {
	out := make([]float32, batches*m*n)
	for bi := 0; bi < batches; bi++ {
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var s float32
				for x := 0; x < k; x++ {
					s += a[(bi*m+i)*k+x] * b[(bi*k+x)*n+j]
				}
				out[(bi*m+i)*n+j] = s
			}
		}
	}
	return out
}

func TestBatchedMatMulForward(t *testing.T) {
	aData := randomData(2*2*3, 51)
	bData := randomData(2*3*4, 52)
	a := gotorch.NewTensor(append([]float32(nil), aData...), []int{2, 2, 3}, false)
	b := gotorch.NewTensor(append([]float32(nil), bData...), []int{2, 3, 4}, false)
	out := gotorch.MatMul(a, b)
	if len(out.Shape) != 3 || out.Shape[0] != 2 || out.Shape[1] != 2 || out.Shape[2] != 4 {
		t.Fatalf("batched shape: %v", out.Shape)
	}
	requireCloseSlice(t, "batched fwd", out.Data(), naiveBatchMatMul(aData, bData, 2, 2, 3, 4), 1e-4)

	// Broadcast batch: shared 2D b across batches.
	b2 := gotorch.NewTensor(append([]float32(nil), bData[:12]...), []int{3, 4}, false)
	out2 := gotorch.MatMul(a, b2)
	if len(out2.Shape) != 3 || out2.Shape[0] != 2 {
		t.Fatalf("broadcast batch shape: %v", out2.Shape)
	}
	want := append(
		naiveBatchMatMul(aData[:6], bData[:12], 1, 2, 3, 4),
		naiveBatchMatMul(aData[6:], bData[:12], 1, 2, 3, 4)...,
	)
	requireCloseSlice(t, "broadcast batch fwd", out2.Data(), want, 1e-4)
}

func TestBatchedMatMulBackward(t *testing.T) {
	const eps float32 = 1e-3
	aData := randomData(8, 61)
	bData := randomData(8, 62)
	upstream := randomData(8, 63)

	a := gotorch.NewTensor(append([]float32(nil), aData...), []int{2, 2, 2}, true)
	b := gotorch.NewTensor(append([]float32(nil), bData...), []int{2, 2, 2}, true)
	out := gotorch.MatMul(a, b)
	out.SetGrad(append([]float32(nil), upstream...))
	out.Backward()

	numA := make([]float32, 8)
	probe := append([]float32(nil), aData...)
	for i := range probe {
		orig := probe[i]
		probe[i] = orig + eps
		plus := dotSlice(naiveBatchMatMul(probe, bData, 2, 2, 2, 2), upstream)
		probe[i] = orig - eps
		minus := dotSlice(naiveBatchMatMul(probe, bData, 2, 2, 2, 2), upstream)
		numA[i] = (plus - minus) / (2 * eps)
		probe[i] = orig
	}
	requireCloseSlice(t, "batched gradA", a.Grad(), numA, 2e-2)

	numB := make([]float32, 8)
	probeB := append([]float32(nil), bData...)
	for i := range probeB {
		orig := probeB[i]
		probeB[i] = orig + eps
		plus := dotSlice(naiveBatchMatMul(aData, probeB, 2, 2, 2, 2), upstream)
		probeB[i] = orig - eps
		minus := dotSlice(naiveBatchMatMul(aData, probeB, 2, 2, 2, 2), upstream)
		numB[i] = (plus - minus) / (2 * eps)
		probeB[i] = orig
	}
	requireCloseSlice(t, "batched gradB", b.Grad(), numB, 2e-2)
}

func TestBatchedMatMulBroadcastGradAccumulates(t *testing.T) {
	// Shared b across 2 batches: gradB must sum both batches' contributions.
	a := gotorch.NewTensor([]float32{1, 0, 0, 1, 1, 1, 1, 1}, []int{2, 2, 2}, true)
	b := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{2, 2}, true)
	out := gotorch.MatMul(a, b)
	out.SetGrad([]float32{1, 1, 1, 1, 1, 1, 1, 1})
	out.Backward()
	// Batch 0 (identity): gradB = A0^T @ ones = ones rows summed -> [[1,1],[1,1]]... compute:
	// dL/db[x,j] = sum_rows a[row,x] * 1. Batch0 A=I: col sums [1,1] each -> [[1,1],[1,1]].
	// Batch1 A=ones: col sums [2,2] -> [[2,2],[2,2]]. Total [[3,3],[3,3]].
	requireCloseSlice(t, "broadcast gradB", b.Grad(), []float32{3, 3, 3, 3}, 1e-5)
}

func TestLayerNorm(t *testing.T) {
	x := gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	ln := gotorch.NewLayerNorm([]int{3})
	out := ln.Forward(x).Data()
	// Row 0: mean 2, var 2/3.
	mu := float32(2)
	vr := float32(2.0 / 3.0)
	den := float32(math.Sqrt(float64(vr + 1e-5)))
	requireCloseSlice(t, "layernorm row0", out[:3],
		[]float32{(1 - mu) / den, 0, (3 - mu) / den}, 1e-5)
	// Each row has ~zero mean, ~unit var.
	for r := 0; r < 2; r++ {
		var m, v float32
		for c := 0; c < 3; c++ {
			m += out[r*3+c]
		}
		m /= 3
		for c := 0; c < 3; c++ {
			d := out[r*3+c] - m
			v += d * d
		}
		v /= 3
		if math.Abs(float64(m)) > 1e-5 || math.Abs(float64(v-1)) > 1e-4 {
			t.Fatalf("row %d: mean=%f var=%f", r, m, v)
		}
	}

	// Finite-diff on the composed graph.
	x2 := gotorch.NewTensor([]float32{0.5, -1, 2, 0.3, 0.1, -0.5}, []int{2, 3}, true)
	ln2 := gotorch.NewLayerNorm([]int{3})
	// Fix affine to identity for a clean check.
	for i := range ln2.Weight.Data() {
		ln2.Weight.Data()[i] = 1
	}
	for i := range ln2.Bias.Data() {
		ln2.Bias.Data()[i] = 0
	}
	o2 := ln2.Forward(x2)
	up := []float32{1, -1, 0.5, 0.25, 2, -0.5}
	o2.SetGrad(append([]float32(nil), up...))
	o2.Backward()
	num := layernormNumericGrad(x2.Data(), up, 2, 3)
	requireCloseSlice(t, "layernorm grad", x2.Grad(), num, 2e-2)
}

func layernormNumericGrad(data, upstream []float32, rows, cols int) []float32 {
	const eps float32 = 1e-3
	probe := append([]float32(nil), data...)
	num := make([]float32, len(probe))
	val := func(d []float32) float32 {
		var total float32
		for r := 0; r < rows; r++ {
			row := d[r*cols : (r+1)*cols]
			var m float32
			for _, v := range row {
				m += v
			}
			m /= float32(cols)
			var v float32
			for _, x := range row {
				dd := x - m
				v += dd * dd
			}
			v /= float32(cols)
			den := float32(math.Sqrt(float64(v + 1e-5)))
			for c := range row {
				total += (row[c] - m) / den * upstream[r*cols+c]
			}
		}
		return total
	}
	for i := range probe {
		orig := probe[i]
		probe[i] = orig + eps
		plus := val(probe)
		probe[i] = orig - eps
		minus := val(probe)
		num[i] = (plus - minus) / (2 * eps)
		probe[i] = orig
	}
	return num
}

func TestBatchNorm(t *testing.T) {
	gotorch.SeedRNG(7)
	bn := gotorch.NewBatchNorm(2)
	x := gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6, 7, 8}, []int{4, 2}, true)
	out := bn.Forward(x).Data()
	// Per-channel zero mean / unit var in training mode.
	for c := 0; c < 2; c++ {
		var m, v float32
		for n := 0; n < 4; n++ {
			m += out[n*2+c]
		}
		m /= 4
		for n := 0; n < 4; n++ {
			d := out[n*2+c] - m
			v += d * d
		}
		v /= 4
		if math.Abs(float64(m)) > 1e-5 || math.Abs(float64(v-1)) > 1e-3 {
			t.Fatalf("channel %d: mean=%f var=%f", c, m, v)
		}
	}
	// Running stats moved off init.
	if bn.RunningMean[0] == 0 && bn.RunningVar[0] == 1 {
		t.Fatal("running stats did not update in training mode")
	}
	// Gradients flow.
	outT := bn.Forward(x)
	outT.SetGrad([]float32{1, 0, 1, 0, 1, 0, 1, 0})
	outT.Backward()
	if x.Grad() == nil {
		t.Fatal("batchnorm grad missing")
	}
	for _, g := range x.Grad() {
		if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
			t.Fatalf("non-finite batchnorm grad: %f", g)
		}
	}

	// Eval mode: deterministic, uses running stats.
	gotorch.Eval(bn)
	e1 := bn.Forward(x).Data()
	e2 := bn.Forward(x).Data()
	requireCloseSlice(t, "batchnorm eval determinism", e1, e2, 1e-7)

	// Eval finite-diff with frozen buffers.
	xe := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{2, 2}, true)
	oe := bn.Forward(xe)
	up := []float32{1, -1, 0.5, 2}
	oe.SetGrad(append([]float32(nil), up...))
	oe.Backward()
	mean := bn.RunningMean
	vari := bn.RunningVar
	num := make([]float32, 4)
	probe := []float32{1, 2, 3, 4}
	const eps float32 = 1e-3
	for i := range probe {
		orig := probe[i]
		probe[i] = orig + eps
		plus := batchnormEvalNaive(probe, up, mean, vari)
		probe[i] = orig - eps
		minus := batchnormEvalNaive(probe, up, mean, vari)
		num[i] = (plus - minus) / (2 * eps)
		probe[i] = orig
	}
	requireCloseSlice(t, "batchnorm eval grad", xe.Grad(), num, 2e-2)
}

func batchnormEvalNaive(data, upstream, mean, vari []float32) float32 {
	var total float32
	for n := 0; n < 2; n++ {
		for c := 0; c < 2; c++ {
			hat := (data[n*2+c] - mean[c]) / float32(math.Sqrt(float64(vari[c]+1e-5)))
			total += hat * upstream[n*2+c]
		}
	}
	return total
}

func TestGroupNorm(t *testing.T) {
	gn := gotorch.NewGroupNorm(2, 4)
	x := gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6, 7, 8}, []int{1, 4, 2}, true)
	out := gn.Forward(x).Data()
	// Group 0 = channels 0,1 (values 1..4): zero mean unit var; same for group 1.
	for g := 0; g < 2; g++ {
		var m, v float32
		vals := out[g*4 : g*4+4]
		for _, x := range vals {
			m += x
		}
		m /= 4
		for _, x := range vals {
			d := x - m
			v += d * d
		}
		v /= 4
		if math.Abs(float64(m)) > 1e-5 || math.Abs(float64(v-1)) > 1e-3 {
			t.Fatalf("group %d: mean=%f var=%f", g, m, v)
		}
	}
	outT := gn.Forward(x)
	outT.SetGrad([]float32{1, 1, 1, 1, 1, 1, 1, 1})
	outT.Backward()
	if x.Grad() == nil {
		t.Fatal("groupnorm grad missing")
	}
}

func TestDropout(t *testing.T) {
	x := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{4}, true)

	// Eval (and p=0) is identity.
	e := gotorch.Dropout(x, 0.5, false)
	requireCloseSlice(t, "dropout eval", e.Data(), []float32{1, 2, 3, 4}, 1e-7)

	// Seeded determinism.
	gotorch.SeedRNG(42)
	m1 := gotorch.Dropout(x, 0.5, true).Data()
	gotorch.SeedRNG(42)
	m2 := gotorch.Dropout(x, 0.5, true).Data()
	requireCloseSlice(t, "dropout determinism", m1, m2, 1e-7)

	// Mask values are 0 or 1/(1-p); survivors keep scaled values.
	gotorch.SeedRNG(1)
	big := make([]float32, 2000)
	for i := range big {
		big[i] = 1
	}
	xb := gotorch.NewTensor(big, []int{2000}, true)
	mb := gotorch.Dropout(xb, 0.5, true).Data()
	zeros := 0
	for _, v := range mb {
		if v == 0 {
			zeros++
		} else if math.Abs(float64(v-2)) > 1e-6 {
			t.Fatalf("dropout survivor not scaled: %f", v)
		}
	}
	frac := float64(zeros) / 2000
	if math.Abs(frac-0.5) > 0.05 {
		t.Fatalf("dropout zero fraction %f, want ~0.5", frac)
	}

	// Backward masks the gradient identically.
	gotorch.SeedRNG(9)
	xd := gotorch.NewTensor([]float32{1, 1, 1, 1}, []int{4}, true)
	od := gotorch.Dropout(xd, 0.5, true)
	od.SetGrad([]float32{1, 1, 1, 1})
	od.Backward()
	fwd := od.Data()
	grad := xd.Grad()
	for i := range fwd {
		if (fwd[i] == 0) != (grad[i] == 0) {
			t.Fatalf("dropout mask mismatch fwd/grad at %d", i)
		}
	}
}

func TestLinearSequential(t *testing.T) {
	gotorch.SeedRNG(3)
	model := gotorch.NewSequential(
		gotorch.NewLinear(3, 4, true),
		gotorch.NewFuncModule("relu", gotorch.ReLU),
		gotorch.NewLinear(4, 2, true),
	)
	if len(model.Parameters()) != 4 {
		t.Fatalf("param count: got %d want 4", len(model.Parameters()))
	}
	x := gotorch.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, false)
	out := model.Forward(x)
	if len(out.Shape) != 2 || out.Shape[0] != 2 || out.Shape[1] != 2 {
		t.Fatalf("sequential shape: %v", out.Shape)
	}
	// Batched linear [..., in].
	xb := gotorch.NewTensor(make([]float32, 2*5*3), []int{2, 5, 3}, false)
	ob := model.Forward(xb)
	if len(ob.Shape) != 3 || ob.Shape[2] != 2 {
		t.Fatalf("batched sequential shape: %v", ob.Shape)
	}
	// Gradients reach every parameter.
	out.SetGrad([]float32{1, 1, 1, 1})
	out.Backward()
	for i, p := range model.Parameters() {
		if p.Grad() == nil {
			t.Fatalf("param %d grad missing", i)
		}
	}
}

func TestEmbeddingModule(t *testing.T) {
	gotorch.SeedRNG(5)
	emb := gotorch.NewEmbedding(4, 3)
	out := emb.ForwardInt([]int{0, 3, 1})
	if len(out.Shape) != 2 || out.Shape[0] != 3 || out.Shape[1] != 3 {
		t.Fatalf("embed shape: %v", out.Shape)
	}
	if len(emb.Parameters()) != 1 {
		t.Fatalf("embed params: %d", len(emb.Parameters()))
	}
}

func TestSaveLoadRoundtrip(t *testing.T) {
	gotorch.SeedRNG(11)
	model := gotorch.NewSequential(
		gotorch.NewLinear(3, 4, true),
		gotorch.NewLinear(4, 2, false),
	)
	before := make([][]float32, len(model.Parameters()))
	for i, p := range model.Parameters() {
		before[i] = append([]float32(nil), p.Data()...)
	}
	path := filepath.Join(t.TempDir(), "model.gtr")
	if err := gotorch.SaveModule(path, model); err != nil {
		t.Fatalf("save: %v", err)
	}
	// Corrupt, then restore.
	for _, p := range model.Parameters() {
		for i := range p.Data() {
			p.Data()[i] = 0
		}
	}
	if err := gotorch.LoadModule(path, model); err != nil {
		t.Fatalf("load: %v", err)
	}
	for i, p := range model.Parameters() {
		requireCloseSlice(t, "param restore", p.Data(), before[i], 1e-7)
	}
	// Shape mismatch must error, not panic.
	other := gotorch.NewSequential(gotorch.NewLinear(3, 5, true))
	if err := gotorch.LoadModule(path, other); err == nil {
		t.Fatal("expected shape-mismatch error")
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("model file missing: %v", err)
	}
}

func TestSchedulers(t *testing.T) {
	mkOpt := func() *gotorch.SGD {
		p := gotorch.NewTensor([]float32{1}, []int{1}, false)
		return gotorch.NewSGD([]*gotorch.Tensor{p}, 0.1)
	}

	s := gotorch.NewStepLR(mkOpt(), 2, 0.5)
	s.Step() // epoch 1
	if s.GetLR() != 0.1 {
		t.Fatalf("steplr e1: %f", s.GetLR())
	}
	s.Step() // epoch 2 -> decay
	if math.Abs(float64(s.GetLR()-0.05)) > 1e-7 {
		t.Fatalf("steplr e2: %f", s.GetLR())
	}
	s.Step()
	s.Step() // epoch 4 -> decay
	if math.Abs(float64(s.GetLR()-0.025)) > 1e-7 {
		t.Fatalf("steplr e4: %f", s.GetLR())
	}

	e := gotorch.NewExponentialLR(mkOpt(), 0.9)
	e.Step()
	e.Step()
	e.Step()
	if math.Abs(float64(e.GetLR()-0.1*0.729)) > 1e-6 {
		t.Fatalf("explr: %f", e.GetLR())
	}

	c := gotorch.NewCosineAnnealingLR(mkOpt(), 4, 0)
	c.Step() // epoch 1: 0.1*(1+cos(pi/4))/2
	want1 := float32(0.1 * (1 + math.Cos(math.Pi/4)) / 2)
	if math.Abs(float64(c.GetLR()-want1)) > 1e-6 {
		t.Fatalf("cosine e1: got %f want %f", c.GetLR(), want1)
	}
	for i := 0; i < 3; i++ {
		c.Step()
	}
	if math.Abs(float64(c.GetLR())) > 1e-6 {
		t.Fatalf("cosine e4: got %f want 0", c.GetLR())
	}

	w := gotorch.NewLinearWarmup(mkOpt(), 4)
	w.Step()
	if math.Abs(float64(w.GetLR()-0.025)) > 1e-7 {
		t.Fatalf("warmup e1: %f", w.GetLR())
	}
	for i := 0; i < 3; i++ {
		w.Step()
	}
	if math.Abs(float64(w.GetLR()-0.1)) > 1e-7 {
		t.Fatalf("warmup e4: %f", w.GetLR())
	}
	w.Step()
	if math.Abs(float64(w.GetLR()-0.1)) > 1e-7 {
		t.Fatalf("warmup hold: %f", w.GetLR())
	}
}

func makeOnes(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = 1
	}
	return out
}

func sdpaNaive(q, k, v []float32, sq, sk, d, dv int) []float32 {
	out := make([]float32, sq*dv)
	for i := 0; i < sq; i++ {
		scores := make([]float32, sk)
		for j := 0; j < sk; j++ {
			var s float32
			for t := 0; t < d; t++ {
				s += q[i*d+t] * k[j*d+t]
			}
			scores[j] = s / float32(math.Sqrt(float64(d)))
		}
		probs := softmaxNaive(scores, 1, sk)
		for t := 0; t < dv; t++ {
			var s float32
			for j := 0; j < sk; j++ {
				s += probs[j] * v[j*dv+t]
			}
			out[i*dv+t] = s
		}
	}
	return out
}

func TestScaledDotProductAttention(t *testing.T) {
	qd := randomData(3*4, 71)
	kd := randomData(3*4, 72)
	vd := randomData(3*5, 73)
	q := gotorch.NewTensor(append([]float32(nil), qd[:8]...), []int{2, 4}, true)
	k := gotorch.NewTensor(append([]float32(nil), kd...), []int{3, 4}, false)
	v := gotorch.NewTensor(append([]float32(nil), vd...), []int{3, 5}, true)
	out := gotorch.ScaledDotProductAttention(q, k, v, nil)
	requireCloseSlice(t, "sdpa", out.Data(), sdpaNaive(qd, kd, vd, 2, 3, 4, 5), 1e-5)

	// Causal mask blocks the future: row 0 must equal value row 0.
	mask := gotorch.CausalMask(3)
	k3 := gotorch.NewTensor(append([]float32(nil), kd...), []int{3, 4}, false)
	v3 := gotorch.NewTensor(append([]float32(nil), vd...), []int{3, 5}, false)
	qm := gotorch.NewTensor(append([]float32(nil), qd[:12]...), []int{3, 4}, false)
	outM := gotorch.ScaledDotProductAttention(qm, k3, v3, mask)
	requireCloseSlice(t, "causal row0", outM.Data()[:5], vd[:5], 1e-4)
}

func TestMultiHeadAttention(t *testing.T) {
	gotorch.SeedRNG(13)
	mha := gotorch.NewMultiHeadAttention(8, 2, 0)
	x := gotorch.NewTensor(randomData(2*4*8, 74), []int{2, 4, 8}, false)
	out := mha.Forward(x)
	if len(out.Shape) != 3 || out.Shape[0] != 2 || out.Shape[1] != 4 || out.Shape[2] != 8 {
		t.Fatalf("mha shape: %v", out.Shape)
	}
	if len(mha.Parameters()) != 4 {
		t.Fatalf("mha params: %d", len(mha.Parameters()))
	}
	out.SetGrad(makeOnes(2 * 4 * 8))
	out.Backward()
	for i, p := range mha.Parameters() {
		if p.Grad() == nil {
			t.Fatalf("mha param %d grad missing", i)
		}
		for _, g := range p.Grad() {
			if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
				t.Fatalf("mha param %d non-finite grad", i)
			}
		}
	}
}

func TestTransformerBlock(t *testing.T) {
	gotorch.SeedRNG(17)
	blk := gotorch.NewTransformerBlock(8, 2, 0)
	x := gotorch.NewTensor(randomData(2*4*8, 75), []int{2, 4, 8}, true)
	out := blk.Forward(x)
	if len(out.Shape) != 3 || out.Shape[2] != 8 {
		t.Fatalf("block shape: %v", out.Shape)
	}
	// Residual: zero-initialized projections would give identity-ish; just
	// check grad flow through the whole block including norms.
	out.SetGrad(makeOnes(2 * 4 * 8))
	out.Backward()
	if x.Grad() == nil {
		t.Fatal("block input grad missing")
	}
	count := 0
	for _, p := range blk.Parameters() {
		if p.Grad() != nil {
			count++
		}
	}
	if count == 0 {
		t.Fatal("no block params received gradients")
	}

	// Eval mode disables dropout deterministically.
	gotorch.Eval(blk)
	a := blk.Forward(x).Data()
	b := blk.Forward(x).Data()
	requireCloseSlice(t, "block eval determinism", a, b, 1e-6)
}

func TestLayerNormAffineTraining(t *testing.T) {
	ln := gotorch.NewLayerNorm([]int{2})
	x := gotorch.NewTensor([]float32{1, 3}, []int{1, 2}, false)
	out := ln.Forward(x)
	out.SetGrad([]float32{2, 3})
	out.Backward()

	den := float32(math.Sqrt(1 + 1e-5))
	requireCloseSlice(t, "weight gradient", ln.Weight.Grad(), []float32{-2 / den, 3 / den}, 1e-6)
	requireCloseSlice(t, "bias gradient", ln.Bias.Grad(), []float32{2, 3}, 1e-6)
	gotorch.NewSGD(ln.Parameters(), 0.1).Step()
	requireCloseSlice(t, "trained weight", ln.Weight.Data(), []float32{1 + 0.2/den, 1 - 0.3/den}, 1e-6)
	requireCloseSlice(t, "trained bias", ln.Bias.Data(), []float32{-0.2, -0.3}, 1e-6)
}

func TestLayerNormRejectsWrongTrailingShape(t *testing.T) {
	ln := gotorch.NewLayerNorm([]int{3})
	x := gotorch.NewTensor(nil, []int{3, 1}, false)
	defer func() {
		if recover() == nil {
			t.Fatal("expected LayerNorm to reject trailing dimension 1")
		}
	}()
	ln.Forward(x)
}

func TestCheckpointFailedSavePreservesFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gtr")
	p := gotorch.NewTensor([]float32{7}, []int{1}, true)
	if err := gotorch.SaveParams(path, []*gotorch.Tensor{p}); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := gotorch.SaveParams(path, []*gotorch.Tensor{p, nil}); err == nil {
		t.Fatal("expected invalid parameter to fail saving")
	}
	after, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(before, after) {
		t.Fatal("failed save changed the existing checkpoint")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("failed save left temporary files: %v", entries)
	}
	dst := gotorch.NewTensor(nil, []int{1}, true)
	if err := gotorch.LoadParams(path, []*gotorch.Tensor{dst}); err != nil {
		t.Fatal(err)
	}
	requireCloseSlice(t, "preserved value", dst.Data(), []float32{7}, 0)
}

func TestCheckpointFailedLoadPreservesParameters(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gtr")
	saved := []*gotorch.Tensor{
		gotorch.NewTensor([]float32{10}, []int{1}, true),
		gotorch.NewTensor([]float32{20}, []int{1}, true),
	}
	if err := gotorch.SaveParams(path, saved); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	// Each rank-one, single-value record is 16 bytes.
	second := 8 + 16
	wrongRank := bytes.Clone(raw)
	binary.LittleEndian.PutUint32(wrongRank[second:], math.MaxUint32)
	wrongCount := bytes.Clone(raw[:len(raw)-4])
	binary.LittleEndian.PutUint32(wrongCount[second+8:], 0)
	for name, payload := range map[string][]byte{
		"truncated values":  raw[:len(raw)-1],
		"oversized rank":    wrongRank,
		"wrong value count": wrongCount,
		"trailing data":     append(bytes.Clone(raw), 0),
	} {
		t.Run(name, func(t *testing.T) {
			if err := os.WriteFile(path, payload, 0o600); err != nil {
				t.Fatal(err)
			}
			dst := []*gotorch.Tensor{
				gotorch.NewTensor([]float32{1}, []int{1}, true),
				gotorch.NewTensor([]float32{2}, []int{1}, true),
			}
			if err := gotorch.LoadParams(path, dst); err == nil {
				t.Fatal("expected malformed checkpoint to fail loading")
			}
			requireCloseSlice(t, "first parameter", dst[0].Data(), []float32{1}, 0)
			requireCloseSlice(t, "second parameter", dst[1].Data(), []float32{2}, 0)
		})
	}
}

func TestBatchNormModuleCheckpoint(t *testing.T) {
	bn := gotorch.NewBatchNorm(2)
	model := gotorch.NewSequential(gotorch.NewSequential(bn))
	x := gotorch.NewTensor([]float32{2, 4, 10, 16}, []int{2, 2}, false)
	model.Forward(x)
	gotorch.Eval(model)
	want := model.Forward(x).Data()

	freshBN := gotorch.NewBatchNorm(2)
	fresh := gotorch.NewSequential(gotorch.NewSequential(freshBN))
	gotorch.Eval(fresh)
	path := filepath.Join(t.TempDir(), "batchnorm.gtr")
	if err := gotorch.SaveModule(path, model); err != nil {
		t.Fatal(err)
	}
	if err := gotorch.LoadModule(path, fresh); err != nil {
		t.Fatal(err)
	}
	requireCloseSlice(t, "eval after reload", fresh.Forward(x).Data(), want, 1e-6)

	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	freshBN.Weight.Data()[0] = 7
	freshBN.RunningMean[0] = 11
	if err := os.WriteFile(path, raw[:len(raw)-1], 0o600); err != nil {
		t.Fatal(err)
	}
	if err := gotorch.LoadModule(path, fresh); err == nil {
		t.Fatal("expected truncated running variance to fail loading")
	}
	if freshBN.Weight.Data()[0] != 7 || freshBN.RunningMean[0] != 11 {
		t.Fatal("failed module load changed destination state")
	}

	if err := gotorch.SaveParams(path, model.Parameters()); err != nil {
		t.Fatal(err)
	}
	if err := gotorch.LoadModule(path, fresh); err != nil {
		t.Fatal(err)
	}
	if freshBN.Weight.Data()[0] != 1 || freshBN.RunningMean[0] != 11 {
		t.Fatal("legacy checkpoint should restore weights and preserve running statistics")
	}
}

func TestBackwardReusesGraphWithoutStaleGradients(t *testing.T) {
	x := gotorch.NewTensor([]float32{2}, []int{1}, true)
	shared := gotorch.Scale(x, 2)
	loss := gotorch.Add(shared, gotorch.Scale(shared, 2))
	loss.Backward()
	loss.Backward()
	requireCloseSlice(t, "two backward passes", x.Grad(), []float32{12}, 0)

	gotorch.Scale(shared, 4).Backward()
	requireCloseSlice(t, "different loss, shared intermediate", x.Grad(), []float32{20}, 0)

	shared.Backward()
	requireCloseSlice(t, "former intermediate used as scalar root", x.Grad(), []float32{22}, 0)

	shared.SetGrad([]float32{3})
	loss.Backward()
	shared.Backward()
	requireCloseSlice(t, "explicit root seed survives another traversal", x.Grad(), []float32{34}, 0)
}
