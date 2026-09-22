package gotorch

type ReLUOp struct{}

func (op ReLUOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}

	backend := resolveBackend(input, t)
	inputGrad := input.ensureGradStorage(shapeSize(input.Shape))
	grad := backend.ReLUBackward(input.ensureStorage(), t.gradStorage)
	backend.AddInPlace(inputGrad, grad)
}

func ReLU(t *Tensor) *Tensor {
	backend := resolveBackend(t)
	out := backend.ReLUForward(t.ensureStorage())
	res := newTensorFromStorage(out, t.Shape, t.ReqGrad, backend)
	res.Op = ReLUOp{}
	res.Parents = []*Tensor{t}
	return res
}

// unaryOp wires an elementwise backend forward into an autograd node.
func unaryOp(t *Tensor, fwd func(Backend, TensorStorage) TensorStorage, op Operation) *Tensor {
	backend := resolveBackend(t)
	out := fwd(backend, t.ensureStorage())
	res := newTensorFromStorage(out, append([]int(nil), t.Shape...), t.ReqGrad, backend)
	res.Op = op
	res.Parents = []*Tensor{t}
	return res
}

func unaryBackward(t *Tensor, bwd func(Backend, TensorStorage, TensorStorage) TensorStorage) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	inputGrad := input.ensureGradStorage(shapeSize(input.Shape))
	grad := bwd(backend, input.ensureStorage(), t.gradStorage)
	backend.AddInPlace(inputGrad, grad)
}

type TanhOp struct{}

func (op TanhOp) Backward(t *Tensor) {
	unaryBackward(t, func(b Backend, in, g TensorStorage) TensorStorage {
		return b.TanhBackward(in, g)
	})
}

// Tanh applies the hyperbolic tangent elementwise.
func Tanh(t *Tensor) *Tensor {
	return unaryOp(t, func(b Backend, s TensorStorage) TensorStorage {
		return b.TanhForward(s)
	}, TanhOp{})
}

type SigmoidOp struct{}

func (op SigmoidOp) Backward(t *Tensor) {
	unaryBackward(t, func(b Backend, in, g TensorStorage) TensorStorage {
		return b.SigmoidBackward(in, g)
	})
}

// Sigmoid applies the logistic sigmoid elementwise.
func Sigmoid(t *Tensor) *Tensor {
	return unaryOp(t, func(b Backend, s TensorStorage) TensorStorage {
		return b.SigmoidForward(s)
	}, SigmoidOp{})
}

type GeluOp struct{}

func (op GeluOp) Backward(t *Tensor) {
	unaryBackward(t, func(b Backend, in, g TensorStorage) TensorStorage {
		return b.GeluBackward(in, g)
	})
}

// GELU applies the Gaussian Error Linear Unit (tanh approximation) elementwise.
func GELU(t *Tensor) *Tensor {
	return unaryOp(t, func(b Backend, s TensorStorage) TensorStorage {
		return b.GeluForward(s)
	}, GeluOp{})
}

type SiluOp struct{}

func (op SiluOp) Backward(t *Tensor) {
	unaryBackward(t, func(b Backend, in, g TensorStorage) TensorStorage {
		return b.SiluBackward(in, g)
	})
}

// SiLU applies the Sigmoid Linear Unit (x * sigmoid(x), aka Swish) elementwise.
func SiLU(t *Tensor) *Tensor {
	return unaryOp(t, func(b Backend, s TensorStorage) TensorStorage {
		return b.SiluForward(s)
	}, SiluOp{})
}

type LeakyReLUOp struct {
	NegativeSlope float32
}

func (op LeakyReLUOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	inputGrad := input.ensureGradStorage(shapeSize(input.Shape))
	grad := backend.LeakyReLUBackward(input.ensureStorage(), t.gradStorage, op.NegativeSlope)
	backend.AddInPlace(inputGrad, grad)
}

// LeakyReLU applies x if x > 0 else negativeSlope*x. Default slope is 0.01.
func LeakyReLU(t *Tensor, negativeSlope ...float32) *Tensor {
	slope := float32(0.01)
	if len(negativeSlope) > 0 {
		slope = negativeSlope[0]
	}
	backend := resolveBackend(t)
	out := backend.LeakyReLUForward(t.ensureStorage(), slope)
	res := newTensorFromStorage(out, append([]int(nil), t.Shape...), t.ReqGrad, backend)
	res.Op = LeakyReLUOp{NegativeSlope: slope}
	res.Parents = []*Tensor{t}
	return res
}
