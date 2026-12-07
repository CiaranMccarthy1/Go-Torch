package gotorch

import (
	"fmt"
	"math"
)

// Reduction modes shared by all loss functions.
const (
	ReductionMean = "mean"
	ReductionSum  = "sum"
	ReductionNone = "none"
)

func normalizeReduction(r string) string {
	switch r {
	case "", ReductionMean:
		return ReductionMean
	case ReductionSum:
		return ReductionSum
	case ReductionNone:
		return ReductionNone
	default:
		panic(fmt.Sprintf("unknown reduction %q: want %q, %q or %q", r, ReductionMean, ReductionSum, ReductionNone))
	}
}

// CrossEntropyLossOp fuses log-softmax + negative log-likelihood for
// numerical stability (no explicit softmax + log round-trip).
type CrossEntropyLossOp struct {
	Targets   []int
	Reduction string
	InShape   []int
}

// CrossEntropyLoss computes the softmax cross-entropy between logits and
// integer class targets.
//
//	logits: shape [C] (single sample) or [N, C] (batch)
//	targets: one class index per sample
//	reduction: "mean" (default), "sum" or "none" ("none" returns shape [N])
func CrossEntropyLoss(logits *Tensor, targets []int, reduction ...string) *Tensor {
	reduce := ReductionMean
	if len(reduction) > 0 {
		reduce = normalizeReduction(reduction[0])
	}

	var batch, classes int
	switch len(logits.Shape) {
	case 1:
		batch, classes = 1, logits.Shape[0]
	case 2:
		batch, classes = logits.Shape[0], logits.Shape[1]
	default:
		panic(fmt.Sprintf("CrossEntropyLoss expects 1D or 2D logits, got shape %v", logits.Shape))
	}
	if len(targets) != batch {
		panic(fmt.Sprintf("CrossEntropyLoss target count mismatch: got %d targets for batch %d", len(targets), batch))
	}
	for i, c := range targets {
		if c < 0 || c >= classes {
			panic(fmt.Sprintf("CrossEntropyLoss target %d at index %d out of range [0, %d)", c, i, classes))
		}
	}

	backend := resolveBackend(logits)
	data := backend.CopyToHost(logits.ensureStorage())
	losses := make([]float32, batch)
	for n := 0; n < batch; n++ {
		row := data[n*classes : (n+1)*classes]
		maxVal := row[0]
		for _, v := range row[1:] {
			if v > maxVal {
				maxVal = v
			}
		}
		var sum float32
		for _, v := range row {
			sum += float32(math.Exp(float64(v - maxVal)))
		}
		losses[n] = (maxVal - row[targets[n]]) + float32(math.Log(float64(sum)))
	}

	var outData []float32
	var outShape []int
	switch reduce {
	case ReductionNone:
		outData = losses
		outShape = []int{batch}
	case ReductionSum:
		var total float32
		for _, v := range losses {
			total += v
		}
		outData = []float32{total}
		outShape = []int{1}
	default:
		var total float32
		for _, v := range losses {
			total += v
		}
		outData = []float32{total / float32(batch)}
		outShape = []int{1}
	}

	res := newTensorFromStorage(backend.CopyToDevice(outData), outShape, logits.ReqGrad, backend)
	res.Op = CrossEntropyLossOp{Targets: append([]int(nil), targets...), Reduction: reduce, InShape: append([]int(nil), logits.Shape...)}
	res.Parents = []*Tensor{logits}
	return res
}

func (op CrossEntropyLossOp) Backward(t *Tensor) {
	logits := t.Parents[0]
	if !logits.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(logits, t)

	var batch, classes int
	switch len(op.InShape) {
	case 1:
		batch, classes = 1, op.InShape[0]
	default:
		batch, classes = op.InShape[0], op.InShape[1]
	}

	// dL/dlogits = softmax(logits) - onehot(target), scaled by reduction.
	probs := backend.SoftmaxForward(logits.ensureStorage(), op.InShape, -1)
	probData := backend.CopyToHost(probs)
	grad := make([]float32, batch*classes)
	for n := 0; n < batch; n++ {
		for c := 0; c < classes; c++ {
			g := probData[n*classes+c]
			if c == op.Targets[n] {
				g -= 1
			}
			grad[n*classes+c] = g
		}
	}

	scale := float32(1)
	switch op.Reduction {
	case ReductionMean:
		scale = 1 / float32(batch)
	case ReductionNone:
		upstream := backend.CopyToHost(t.gradStorage)
		if len(upstream) != batch {
			panic(fmt.Sprintf("CrossEntropyLoss(none) upstream grad size %d != batch %d", len(upstream), batch))
		}
		for n := 0; n < batch; n++ {
			for c := 0; c < classes; c++ {
				grad[n*classes+c] *= upstream[n]
			}
		}
	}
	if op.Reduction != ReductionNone {
		upstream := backend.CopyToHost(t.gradStorage)
		if len(upstream) == 1 {
			scale *= upstream[0]
		}
		for i := range grad {
			grad[i] *= scale
		}
	}

	logitsGrad := logits.ensureGradStorage(shapeSize(logits.Shape))
	backend.AddInPlace(logitsGrad, backend.CopyToDevice(grad))
}

// MSELossOp is the fused mean/sum squared-error loss.
type MSELossOp struct {
	Reduction string
}

// MSELoss computes (input - target)^2 reduced by reduction ("mean" default).
func MSELoss(input, target *Tensor, reduction ...string) *Tensor {
	reduce := ReductionMean
	if len(reduction) > 0 {
		reduce = normalizeReduction(reduction[0])
	}
	if len(input.Shape) != len(target.Shape) {
		panic(fmt.Sprintf("MSELoss rank mismatch: %v vs %v", input.Shape, target.Shape))
	}
	for i := range input.Shape {
		if input.Shape[i] != target.Shape[i] {
			panic(fmt.Sprintf("MSELoss shape mismatch: %v vs %v", input.Shape, target.Shape))
		}
	}

	backend := resolveBackend(input, target)
	x := backend.CopyToHost(input.ensureStorage())
	y := backend.CopyToHost(target.ensureStorage())
	diffs := make([]float32, len(x))
	var total float32
	for i := range x {
		d := x[i] - y[i]
		diffs[i] = d
		total += d * d
	}

	var outData []float32
	var outShape []int
	switch reduce {
	case ReductionNone:
		outData = make([]float32, len(x))
		for i, d := range diffs {
			outData[i] = d * d
		}
		outShape = append([]int(nil), input.Shape...)
	case ReductionSum:
		outData = []float32{total}
		outShape = []int{1}
	default:
		outData = []float32{total / float32(len(x))}
		outShape = []int{1}
	}

	res := newTensorFromStorage(backend.CopyToDevice(outData), outShape, input.ReqGrad || target.ReqGrad, backend)
	res.Op = MSELossOp{Reduction: reduce}
	res.Parents = []*Tensor{input, target}
	return res
}

func (op MSELossOp) Backward(t *Tensor) {
	input, target := t.Parents[0], t.Parents[1]
	if t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, target, t)
	x := backend.CopyToHost(input.ensureStorage())
	y := backend.CopyToHost(target.ensureStorage())
	upstream := backend.CopyToHost(t.gradStorage)

	n := float32(len(x))
	grad := make([]float32, len(x))
	switch op.Reduction {
	case ReductionNone:
		if len(upstream) != len(x) {
			panic("MSELoss(none) upstream grad size mismatch")
		}
		for i := range x {
			grad[i] = 2 * (x[i] - y[i]) * upstream[i]
		}
	case ReductionSum:
		scale := float32(1)
		if len(upstream) == 1 {
			scale = upstream[0]
		}
		for i := range x {
			grad[i] = 2 * (x[i] - y[i]) * scale
		}
	default:
		scale := float32(1)
		if len(upstream) == 1 {
			scale = upstream[0]
		}
		for i := range x {
			grad[i] = 2 * (x[i] - y[i]) * scale / n
		}
	}

	if input.ReqGrad {
		g := input.ensureGradStorage(shapeSize(input.Shape))
		backend.AddInPlace(g, backend.CopyToDevice(grad))
	}
	if target.ReqGrad {
		neg := make([]float32, len(grad))
		for i, v := range grad {
			neg[i] = -v
		}
		g := target.ensureGradStorage(shapeSize(target.Shape))
		backend.AddInPlace(g, backend.CopyToDevice(neg))
	}
}

func binaryLogitLoss(score, target float64) float64 {
	if score >= 0 {
		return score*(1-target) + math.Log1p(math.Exp(-score))
	}
	return -score*target + math.Log1p(math.Exp(score))
}

// BCEWithLogitsLossOp is the numerically stable sigmoid + binary cross-entropy.
type BCEWithLogitsLossOp struct {
	Reduction string
}

// BCEWithLogitsLoss computes binary cross-entropy directly from logits:
// max(x,0) - x*z + log(1 + exp(-|x|)), avoiding an explicit sigmoid.
func BCEWithLogitsLoss(logits, targets *Tensor, reduction ...string) *Tensor {
	reduce := ReductionMean
	if len(reduction) > 0 {
		reduce = normalizeReduction(reduction[0])
	}
	if shapeSize(logits.Shape) != shapeSize(targets.Shape) {
		panic(fmt.Sprintf("BCEWithLogitsLoss size mismatch: %v vs %v", logits.Shape, targets.Shape))
	}

	backend := resolveBackend(logits, targets)
	x := backend.CopyToHost(logits.ensureStorage())
	z := backend.CopyToHost(targets.ensureStorage())
	perElem := make([]float32, len(x))
	var total float32
	for i := range x {
		perElem[i] = float32(binaryLogitLoss(float64(x[i]), float64(z[i])))
		total += perElem[i]
	}

	var outData []float32
	var outShape []int
	switch reduce {
	case ReductionNone:
		outData = perElem
		outShape = append([]int(nil), logits.Shape...)
	case ReductionSum:
		outData = []float32{total}
		outShape = []int{1}
	default:
		outData = []float32{total / float32(len(x))}
		outShape = []int{1}
	}

	res := newTensorFromStorage(backend.CopyToDevice(outData), outShape, logits.ReqGrad, backend)
	res.Op = BCEWithLogitsLossOp{Reduction: reduce}
	res.Parents = []*Tensor{logits, targets}
	return res
}

func (op BCEWithLogitsLossOp) Backward(t *Tensor) {
	logits := t.Parents[0]
	if !logits.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(logits, t)
	x := backend.CopyToHost(logits.ensureStorage())
	z := backend.CopyToHost(t.Parents[1].ensureStorage())
	upstream := backend.CopyToHost(t.gradStorage)

	grad := make([]float32, len(x))
	switch op.Reduction {
	case ReductionNone:
		if len(upstream) != len(x) {
			panic("BCEWithLogitsLoss(none) upstream grad size mismatch")
		}
		for i := range x {
			s := float32(1 / (1 + math.Exp(float64(-x[i]))))
			grad[i] = (s - z[i]) * upstream[i]
		}
	case ReductionSum:
		scale := float32(1)
		if len(upstream) == 1 {
			scale = upstream[0]
		}
		for i := range x {
			s := float32(1 / (1 + math.Exp(float64(-x[i]))))
			grad[i] = (s - z[i]) * scale
		}
	default:
		scale := float32(1)
		if len(upstream) == 1 {
			scale = upstream[0]
		}
		n := float32(len(x))
		for i := range x {
			s := float32(1 / (1 + math.Exp(float64(-x[i]))))
			grad[i] = (s - z[i]) * scale / n
		}
	}

	g := logits.ensureGradStorage(shapeSize(logits.Shape))
	backend.AddInPlace(g, backend.CopyToDevice(grad))
}
