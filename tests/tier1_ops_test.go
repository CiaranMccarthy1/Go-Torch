package gotorch_test

import (
	"math"
	"testing"

	gotorch "github.com/CiaranMccarthy1/go-torch/src"
)

func TestSoftmaxForwardSumsToOne(t *testing.T) {
	logits := gotorch.NewTensor([]float32{1, 2, 3, 1, 0, -1}, []int{2, 3}, false)
	out := gotorch.Softmax(logits).Data()
	for r := 0; r < 2; r++ {
		var sum float32
		for c := 0; c < 3; c++ {
			v := out[r*3+c]
			if v < 0 || v > 1 {
				t.Fatalf("softmax output not a probability: %f", v)
			}
			sum += v
		}
		if math.Abs(float64(sum-1)) > 1e-6 {
			t.Fatalf("softmax row %d sums to %f, want 1", r, sum)
		}
	}
	// Row 0 of [1,2,3]: exp shifted by max 3
	e0 := float32(math.Exp(-2))
	e1 := float32(math.Exp(-1))
	want := []float32{e0 / (e0 + e1 + 1), e1 / (e0 + e1 + 1), 1 / (e0 + e1 + 1)}
	requireCloseSlice(t, "softmax values", out[:3], want, 1e-6)
}

func TestSoftmaxBackwardFiniteDifference(t *testing.T) {
	const eps float32 = 1e-3
	data := randomData(6, 7)
	upstream := randomData(6, 8)

	in := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3}, true)
	out := gotorch.Softmax(in)
	out.SetGrad(append([]float32(nil), upstream...))
	out.Backward()

	probe := append([]float32(nil), data...)
	numGrad := make([]float32, len(probe))
	for idx := range probe {
		orig := probe[idx]
		probe[idx] = orig + eps
		plus := dotSlice(softmaxNaive(probe, 2, 3), upstream)
		probe[idx] = orig - eps
		minus := dotSlice(softmaxNaive(probe, 2, 3), upstream)
		numGrad[idx] = (plus - minus) / (2 * eps)
		probe[idx] = orig
	}
	requireCloseSlice(t, "softmax grad", in.Grad(), numGrad, 2e-2)
}

func softmaxNaive(data []float32, rows, cols int) []float32 {
	out := make([]float32, len(data))
	for r := 0; r < rows; r++ {
		row := data[r*cols : (r+1)*cols]
		maxVal := row[0]
		for _, v := range row[1:] {
			if v > maxVal {
				maxVal = v
			}
		}
		var sum float64
		for c, v := range row {
			e := math.Exp(float64(v - maxVal))
			out[r*cols+c] = float32(e)
			sum += e
		}
		for c := range row {
			out[r*cols+c] /= float32(sum)
		}
	}
	return out
}

func dotSlice(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func TestLogSoftmaxConsistentWithSoftmax(t *testing.T) {
	data := randomData(12, 21)
	in := gotorch.NewTensor(append([]float32(nil), data...), []int{3, 4}, true)
	ls := gotorch.LogSoftmax(in).Data()
	sm := softmaxNaive(data, 3, 4)
	for i, v := range sm {
		want := float32(math.Log(float64(v)))
		if math.Abs(float64(ls[i]-want)) > 1e-5 {
			t.Fatalf("logsoftmax mismatch at %d: got=%f want=%f", i, ls[i], want)
		}
	}

	// Backward finite difference on dim 1.
	upstream := randomData(12, 22)
	in2 := gotorch.NewTensor(append([]float32(nil), data...), []int{3, 4}, true)
	out2 := gotorch.LogSoftmax(in2)
	out2.SetGrad(append([]float32(nil), upstream...))
	out2.Backward()

	const eps float32 = 1e-3
	probe := append([]float32(nil), data...)
	numGrad := make([]float32, len(probe))
	for idx := range probe {
		orig := probe[idx]
		probe[idx] = orig + eps
		plus := dotSlice(logSoftmaxNaive(probe, 3, 4), upstream)
		probe[idx] = orig - eps
		minus := dotSlice(logSoftmaxNaive(probe, 3, 4), upstream)
		numGrad[idx] = (plus - minus) / (2 * eps)
		probe[idx] = orig
	}
	requireCloseSlice(t, "logsoftmax grad", in2.Grad(), numGrad, 2e-2)
}

func logSoftmaxNaive(data []float32, rows, cols int) []float32 {
	sm := softmaxNaive(data, rows, cols)
	out := make([]float32, len(sm))
	for i, v := range sm {
		out[i] = float32(math.Log(float64(v)))
	}
	return out
}

func TestSoftmaxDim0(t *testing.T) {
	// Softmax over dim 0 of a 2x2: columns must sum to 1.
	in := gotorch.NewTensor([]float32{1, 2, 3, 4}, []int{2, 2}, false)
	out := gotorch.Softmax(in, 0).Data()
	for c := 0; c < 2; c++ {
		sum := out[c] + out[2+c]
		if math.Abs(float64(sum-1)) > 1e-6 {
			t.Fatalf("dim-0 softmax col %d sums to %f", c, sum)
		}
	}
}

func TestReductionsForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6}
	in := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3}, false)

	s := gotorch.Sum(in, 1)
	requireCloseSlice(t, "sum dim1", s.Data(), []float32{6, 15}, 1e-6)
	if len(s.Shape) != 1 || s.Shape[0] != 2 {
		t.Fatalf("sum shape: got %v want [2]", s.Shape)
	}

	m := gotorch.Mean(in, 1)
	requireCloseSlice(t, "mean dim1", m.Data(), []float32{2, 5}, 1e-6)

	sk := gotorch.Sum(in, 1, true)
	if len(sk.Shape) != 2 || sk.Shape[0] != 2 || sk.Shape[1] != 1 {
		t.Fatalf("sum keepdim shape: got %v want [2 1]", sk.Shape)
	}

	// Backward: d(sum)/dx = 1, d(mean)/dx = 1/3.
	a := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3}, true)
	sa := gotorch.Sum(a, 1)
	sa.SetGrad([]float32{1, 1})
	sa.Backward()
	requireCloseSlice(t, "sum backward", a.Grad(), []float32{1, 1, 1, 1, 1, 1}, 1e-6)

	b := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3}, true)
	mb := gotorch.Mean(b, 0)
	mb.SetGrad([]float32{1, 1, 1})
	mb.Backward()
	requireCloseSlice(t, "mean backward", b.Grad(), []float32{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, 1e-6)

	// Scalar reductions.
	c := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3}, true)
	sc := gotorch.SumAll(c)
	requireCloseSlice(t, "sumall", sc.Data(), []float32{21}, 1e-6)
	sc.Backward()
	requireCloseSlice(t, "sumall backward", c.Grad(), []float32{1, 1, 1, 1, 1, 1}, 1e-6)

	d := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3}, true)
	md := gotorch.MeanAll(d)
	requireCloseSlice(t, "meanall", md.Data(), []float32{3.5}, 1e-6)
	md.Backward()
	sixth := float32(1.0 / 6.0)
	requireCloseSlice(t, "meanall backward", d.Grad(), []float32{sixth, sixth, sixth, sixth, sixth, sixth}, 1e-6)
}

func TestCrossEntropyLoss(t *testing.T) {
	logits := gotorch.NewTensor([]float32{2, 1, 0, 0, 1, 2}, []int{2, 3}, true)
	loss := gotorch.CrossEntropyLoss(logits, []int{0, 2})
	// sf([2,1,0]) = [e^2,e,1]/Z; sf([0,1,2]) is the mirror image.
	row0 := softmaxNaive([]float32{2, 1, 0}, 1, 3)
	row1 := softmaxNaive([]float32{0, 1, 2}, 1, 3)
	want := -(float32(math.Log(float64(row0[0]))) + float32(math.Log(float64(row1[2])))) / 2
	requireCloseSlice(t, "ce forward", loss.Data(), []float32{want}, 1e-6)

	loss.Backward()
	// grad = (softmax - onehot)/2 per row
	g := logits.Grad()
	requireCloseSlice(t, "ce grad row0", g[:3],
		[]float32{(row0[0] - 1) / 2, row0[1] / 2, row0[2] / 2}, 1e-6)
	requireCloseSlice(t, "ce grad row1", g[3:],
		[]float32{row1[0] / 2, row1[1] / 2, (row1[2] - 1) / 2}, 1e-6)

	// sum and none reductions on the same inputs.
	logitsS := gotorch.NewTensor([]float32{2, 1, 0, 0, 1, 2}, []int{2, 3}, true)
	lossS := gotorch.CrossEntropyLoss(logitsS, []int{0, 2}, "sum")
	requireCloseSlice(t, "ce sum", lossS.Data(), []float32{want * 2}, 1e-5)
	lossS.Backward()
	requireCloseSlice(t, "ce sum grad row0", logitsS.Grad()[:3],
		[]float32{row0[0] - 1, row0[1], row0[2]}, 1e-6)

	logitsN := gotorch.NewTensor([]float32{2, 1, 0, 0, 1, 2}, []int{2, 3}, true)
	lossN := gotorch.CrossEntropyLoss(logitsN, []int{0, 2}, "none")
	if len(lossN.Shape) != 1 || lossN.Shape[0] != 2 {
		t.Fatalf("ce none shape: got %v want [2]", lossN.Shape)
	}
	l0 := -float32(math.Log(float64(row0[0])))
	l1 := -float32(math.Log(float64(row1[2])))
	requireCloseSlice(t, "ce none", lossN.Data(), []float32{l0, l1}, 1e-6)
	lossN.SetGrad([]float32{1, 1})
	lossN.Backward()
	requireCloseSlice(t, "ce none grad row1", logitsN.Grad()[3:],
		[]float32{row1[0], row1[1], row1[2] - 1}, 1e-6)
}

func TestCrossEntropyLossFiniteDifference(t *testing.T) {
	const eps float32 = 1e-3
	data := randomData(6, 31)
	targets := []int{2, 0}

	in := gotorch.NewTensor(append([]float32(nil), data...), []int{2, 3}, true)
	loss := gotorch.CrossEntropyLoss(in, targets)
	loss.Backward()

	probe := append([]float32(nil), data...)
	numGrad := make([]float32, len(probe))
	for idx := range probe {
		orig := probe[idx]
		probe[idx] = orig + eps
		plus := ceNaive(probe, targets, 2, 3)
		probe[idx] = orig - eps
		minus := ceNaive(probe, targets, 2, 3)
		numGrad[idx] = (plus - minus) / (2 * eps)
		probe[idx] = orig
	}
	requireCloseSlice(t, "ce grad", in.Grad(), numGrad, 2e-2)
}

func ceNaive(data []float32, targets []int, rows, cols int) float32 {
	sm := softmaxNaive(data, rows, cols)
	var total float32
	for r := 0; r < rows; r++ {
		total += -float32(math.Log(float64(sm[r*cols+targets[r]]) + 1e-12))
	}
	return total / float32(rows)
}

func TestMSELoss(t *testing.T) {
	x := gotorch.NewTensor([]float32{1, 2, 3}, []int{3}, true)
	y := gotorch.NewTensor([]float32{1, 0, 3}, []int{3}, false)
	loss := gotorch.MSELoss(x, y)
	requireCloseSlice(t, "mse forward", loss.Data(), []float32{(0 + 4 + 0) / 3.0}, 1e-6)
	loss.Backward()
	requireCloseSlice(t, "mse grad", x.Grad(), []float32{0, 4.0 / 3.0, 0}, 1e-6)
}

func TestBCEWithLogitsLoss(t *testing.T) {
	x := gotorch.NewTensor([]float32{0, 0}, []int{2}, true)
	z := gotorch.NewTensor([]float32{1, 0}, []int{2}, false)
	loss := gotorch.BCEWithLogitsLoss(x, z)
	requireCloseSlice(t, "bce forward", loss.Data(), []float32{float32(math.Log(2))}, 1e-6)
	loss.Backward()
	requireCloseSlice(t, "bce grad", x.Grad(), []float32{-0.25, 0.25}, 1e-6)
}

func TestActivationsForwardBackward(t *testing.T) {
	data := []float32{-2, -0.5, 0, 0.5, 2}

	th := gotorch.Tanh(gotorch.NewTensor(append([]float32(nil), data...), []int{5}, false)).Data()
	for i, v := range data {
		want := float32(math.Tanh(float64(v)))
		if math.Abs(float64(th[i]-want)) > 1e-6 {
			t.Fatalf("tanh mismatch at %d", i)
		}
	}

	sg := gotorch.Sigmoid(gotorch.NewTensor(append([]float32(nil), data...), []int{5}, false)).Data()
	for i, v := range data {
		want := float32(1 / (1 + math.Exp(float64(-v))))
		if math.Abs(float64(sg[i]-want)) > 1e-6 {
			t.Fatalf("sigmoid mismatch at %d", i)
		}
	}

	lr := gotorch.LeakyReLU(gotorch.NewTensor(append([]float32(nil), data...), []int{5}, false), 0.1).Data()
	requireCloseSlice(t, "leakyrelu", lr, []float32{-0.2, -0.05, 0, 0.5, 2}, 1e-6)

	// Backward finite difference for each activation.
	for name, fn := range map[string]func(*gotorch.Tensor) *gotorch.Tensor{
		"tanh":    gotorch.Tanh,
		"sigmoid": gotorch.Sigmoid,
		"gelu":    gotorch.GELU,
		"silu":    gotorch.SiLU,
	} {
		in := gotorch.NewTensor(append([]float32(nil), data...), []int{5}, true)
		out := fn(in)
		upstream := []float32{1, -1, 2, -2, 0.5}
		out.SetGrad(upstream)
		out.Backward()

		const eps float32 = 1e-3
		probe := append([]float32(nil), data...)
		numGrad := make([]float32, len(probe))
		for idx := range probe {
			orig := probe[idx]
			probe[idx] = orig + eps
			plus := dotSlice(activationNaive(name, probe), upstream)
			probe[idx] = orig - eps
			minus := dotSlice(activationNaive(name, probe), upstream)
			numGrad[idx] = (plus - minus) / (2 * eps)
			probe[idx] = orig
		}
		requireCloseSlice(t, name+" grad", in.Grad(), numGrad, 2e-2)
	}
}

func activationNaive(name string, data []float32) []float32 {
	out := make([]float32, len(data))
	for i, v := range data {
		switch name {
		case "tanh":
			out[i] = float32(math.Tanh(float64(v)))
		case "sigmoid":
			out[i] = float32(1 / (1 + math.Exp(float64(-v))))
		case "gelu":
			const c = 0.7978845608028654
			out[i] = 0.5 * v * (1 + float32(math.Tanh(c*(float64(v)+0.044715*float64(v*v*v)))))
		case "silu":
			s := float32(1 / (1 + math.Exp(float64(-v))))
			out[i] = v * s
		}
	}
	return out
}

func TestSGDOptimizer(t *testing.T) {
	p := gotorch.NewTensor([]float32{1, 2}, []int{2}, true)
	p.SetGrad([]float32{0.5, -0.5})
	opt := gotorch.NewSGD([]*gotorch.Tensor{p}, 0.1)
	opt.Step()
	requireCloseSlice(t, "sgd step", p.Data(), []float32{0.95, 2.05}, 1e-6)

	// Momentum: v = g first step; second step accumulates.
	q := gotorch.NewTensor([]float32{1}, []int{1}, true)
	q.SetGrad([]float32{1})
	optM := gotorch.NewSGDMomentum([]*gotorch.Tensor{q}, 0.1, 0.9)
	optM.Step()
	requireCloseSlice(t, "sgd momentum step1", q.Data(), []float32{0.9}, 1e-6)
	q.SetGrad([]float32{1})
	optM.Step()
	requireCloseSlice(t, "sgd momentum step2", q.Data(), []float32{0.71}, 1e-6)

	optM.ZeroGrad()
	if q.Grad() != nil {
		for _, g := range q.Grad() {
			if g != 0 {
				t.Fatal("ZeroGrad should clear gradients")
			}
		}
	}
}

func TestAdamOptimizerConverges(t *testing.T) {
	// Minimize (w - 3)^2 via MSELoss; Adam should move w toward 3.
	w := gotorch.NewTensor([]float32{0}, []int{1}, true)
	target := gotorch.NewTensor([]float32{3}, []int{1}, false)
	opt := gotorch.NewAdam([]*gotorch.Tensor{w}, 0.1, 0, 0, 0)
	for i := 0; i < 200; i++ {
		opt.ZeroGrad()
		loss := gotorch.MSELoss(w, target)
		loss.Backward()
		opt.Step()
	}
	if math.Abs(float64(w.Data()[0]-3)) > 0.05 {
		t.Fatalf("adam did not converge: w=%f", w.Data()[0])
	}
}

func TestClassifierEndToEnd(t *testing.T) {
	// Tiny 2-class problem: model = MatMul + CrossEntropyLoss + SGD.
	// Loss must decrease over training. (Bias is folded in via a ones
	// column in X and an extra row in W, avoiding broadcast Add.)
	W := gotorch.NewTensor([]float32{0.5, -0.5, -0.5, 0.5, 0, 0}, []int{3, 2}, true)
	X := gotorch.NewTensor([]float32{
		1, 0, 1,
		0, 1, 1,
		-1, 0, 1,
		0, -1, 1,
	}, []int{4, 3}, false)
	targets := []int{0, 0, 1, 1}

	opt := gotorch.NewSGD([]*gotorch.Tensor{W}, 0.5)
	var first, last float32
	for iter := 0; iter < 100; iter++ {
		opt.ZeroGrad()
		logits := gotorch.MatMul(X, W)
		loss := gotorch.CrossEntropyLoss(logits, targets)
		if iter == 0 {
			first = loss.Data()[0]
		}
		last = loss.Data()[0]
		loss.Backward()
		opt.Step()
	}
	if !(last < first) {
		t.Fatalf("classifier loss did not decrease: first=%f last=%f", first, last)
	}
	if last > 0.1 {
		t.Fatalf("classifier loss too high: %f", last)
	}
}

func TestClassificationWithLargeCommonLogit(t *testing.T) {
	logTwo := float32(math.Log(2))
	for _, offset := range []float32{0, 1e8} {
		logits := gotorch.NewTensor([]float32{offset, offset}, []int{2}, true)
		loss := gotorch.CrossEntropyLoss(logits, []int{0})
		requireCloseSlice(t, "cross entropy", loss.Data(), []float32{logTwo}, 1e-6)
		loss.Backward()
		requireCloseSlice(t, "cross entropy gradient", logits.Grad(), []float32{-0.5, 0.5}, 1e-6)

		logits.ZeroGrad()
		logProbs := gotorch.LogSoftmax(logits)
		requireCloseSlice(t, "log probabilities", logProbs.Data(), []float32{-logTwo, -logTwo}, 1e-6)
		logProbs.SetGrad([]float32{1, 0})
		logProbs.Backward()
		requireCloseSlice(t, "log softmax gradient", logits.Grad(), []float32{0.5, -0.5}, 1e-6)
	}
}

func TestHierarchicalSoftmaxConfidentWrongBranch(t *testing.T) {
	hs := gotorch.NewHierarchicalSoftmax(2, 1)
	hs.Nodes[0].Weight.Data()[0] = 100
	hidden := gotorch.NewTensor([]float32{1}, []int{1}, true)
	loss := gotorch.HSLoss(hs, hidden, 1)
	requireCloseSlice(t, "wrong branch loss", loss.Data(), []float32{100}, 1e-6)
	loss.Backward()
	requireCloseSlice(t, "hidden gradient", hidden.Grad(), []float32{100}, 1e-6)
	requireCloseSlice(t, "weight gradient", hs.Nodes[0].Weight.Grad(), []float32{1}, 1e-6)
}

func TestHierarchicalSoftmaxRejectsInvalidInput(t *testing.T) {
	hs := gotorch.NewHierarchicalSoftmax(2, 2)
	for _, tc := range []struct {
		name          string
		width, target int
	}{
		{"unknown target", 2, 2},
		{"wrong hidden width", 1, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("expected invalid HSLoss input to panic")
				}
			}()
			gotorch.HSLoss(hs, gotorch.NewTensor(nil, []int{tc.width}, false), tc.target)
		})
	}
}
