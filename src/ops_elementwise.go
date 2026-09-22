package gotorch

// BroadcastShape returns the NumPy-style broadcast of two shapes.
func BroadcastShape(a, b []int) []int {
	return broadcastShapes(a, b)
}

// Scalar creates a 0-d constant (shape []) that broadcasts against anything.
func Scalar(v float32) *Tensor {
	return NewTensor([]float32{v}, []int{}, false)
}

// Full creates a constant tensor filled with v.
func Full(shape []int, v float32) *Tensor {
	data := make([]float32, shapeSize(shape))
	for i := range data {
		data[i] = v
	}
	return NewTensor(data, shape, false)
}

// Zeros creates a zero-filled tensor.
func Zeros(shape []int) *Tensor {
	return NewTensor(nil, shape, false)
}

// Ones creates a one-filled tensor.
func Ones(shape []int) *Tensor {
	return Full(shape, 1)
}

type binaryOpKind int

const (
	binAdd binaryOpKind = iota
	binSub
	binMul
	binDiv
)

// BinaryOp is the shared autograd node for broadcast Add/Sub/Mul/Div.
type BinaryOp struct {
	Kind   binaryOpKind
	AShape []int
	BShape []int
}

func (op BinaryOp) Backward(t *Tensor) {
	a, b := t.Parents[0], t.Parents[1]
	if t.gradStorage == nil {
		return
	}
	backend := resolveBackend(a, b, t)
	upstream := t.gradStorage

	if a.ReqGrad {
		var gA TensorStorage
		switch op.Kind {
		case binAdd:
			gA = backend.CopyToDevice(reduceToShape(backend.CopyToHost(upstream), t.Shape, op.AShape))
		case binSub:
			gA = backend.CopyToDevice(reduceToShape(backend.CopyToHost(upstream), t.Shape, op.AShape))
		case binMul:
			local := backend.MulForward(upstream, b.ensureStorage(), t.Shape, op.BShape)
			gA = backend.CopyToDevice(reduceToShape(backend.CopyToHost(local), t.Shape, op.AShape))
		case binDiv:
			local := backend.DivForward(upstream, b.ensureStorage(), t.Shape, op.BShape)
			gA = backend.CopyToDevice(reduceToShape(backend.CopyToHost(local), t.Shape, op.AShape))
		}
		backend.AddInPlace(a.ensureGradStorage(shapeSize(a.Shape)), gA)
	}

	if b.ReqGrad {
		var gB TensorStorage
		switch op.Kind {
		case binAdd:
			gB = backend.CopyToDevice(reduceToShape(backend.CopyToHost(upstream), t.Shape, op.BShape))
		case binSub:
			neg := backend.ScaleForward(upstream, -1)
			gB = backend.CopyToDevice(reduceToShape(backend.CopyToHost(neg), t.Shape, op.BShape))
		case binMul:
			local := backend.MulForward(upstream, a.ensureStorage(), t.Shape, op.AShape)
			gB = backend.CopyToDevice(reduceToShape(backend.CopyToHost(local), t.Shape, op.BShape))
		case binDiv:
			// d(a/b)/db = -a/b^2 * upstream
			bSq := backend.MulForward(b.ensureStorage(), b.ensureStorage(), op.BShape, op.BShape)
			num := backend.MulForward(upstream, a.ensureStorage(), t.Shape, op.AShape)
			local := backend.DivForward(num, bSq, t.Shape, op.BShape)
			neg := backend.ScaleForward(local, -1)
			gB = backend.CopyToDevice(reduceToShape(backend.CopyToHost(neg), t.Shape, op.BShape))
		}
		backend.AddInPlace(b.ensureGradStorage(shapeSize(b.Shape)), gB)
	}
}

func binaryOp(a, b *Tensor, kind binaryOpKind, fwd func(Backend, TensorStorage, TensorStorage, []int, []int) TensorStorage) *Tensor {
	backend := resolveBackend(a, b)
	outShape := broadcastShapes(a.Shape, b.Shape)
	out := fwd(backend, a.ensureStorage(), b.ensureStorage(), a.Shape, b.Shape)
	res := newTensorFromStorage(out, outShape, a.ReqGrad || b.ReqGrad, backend)
	res.Op = BinaryOp{Kind: kind, AShape: append([]int(nil), a.Shape...), BShape: append([]int(nil), b.Shape...)}
	res.Parents = []*Tensor{a, b}
	return res
}

// Add performs elementwise addition with NumPy broadcasting.
func Add(a, b *Tensor) *Tensor {
	return binaryOp(a, b, binAdd, func(be Backend, x, y TensorStorage, xs, ys []int) TensorStorage {
		return be.AddForward(x, y, xs, ys)
	})
}

// Sub performs elementwise subtraction with NumPy broadcasting.
func Sub(a, b *Tensor) *Tensor {
	return binaryOp(a, b, binSub, func(be Backend, x, y TensorStorage, xs, ys []int) TensorStorage {
		return be.SubForward(x, y, xs, ys)
	})
}

// Mul performs elementwise multiplication with NumPy broadcasting.
func Mul(a, b *Tensor) *Tensor {
	return binaryOp(a, b, binMul, func(be Backend, x, y TensorStorage, xs, ys []int) TensorStorage {
		return be.MulForward(x, y, xs, ys)
	})
}

// Div performs elementwise division with NumPy broadcasting.
func Div(a, b *Tensor) *Tensor {
	return binaryOp(a, b, binDiv, func(be Backend, x, y TensorStorage, xs, ys []int) TensorStorage {
		return be.DivForward(x, y, xs, ys)
	})
}

func Neg(t *Tensor) *Tensor {
	return Scale(t, -1)
}

type ScaleOp struct {
	Scalar float32
}

func (op ScaleOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	g := backend.ScaleBackward(t.gradStorage, op.Scalar)
	backend.AddInPlace(input.ensureGradStorage(shapeSize(input.Shape)), g)
}

// Scale multiplies every element of t by s.
func Scale(t *Tensor, s float32) *Tensor {
	backend := resolveBackend(t)
	out := backend.ScaleForward(t.ensureStorage(), s)
	res := newTensorFromStorage(out, append([]int(nil), t.Shape...), t.ReqGrad, backend)
	res.Op = ScaleOp{Scalar: s}
	res.Parents = []*Tensor{t}
	return res
}

type PowOp struct {
	Exponent float32
}

func (op PowOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	g := backend.PowBackward(input.ensureStorage(), t.gradStorage, op.Exponent)
	backend.AddInPlace(input.ensureGradStorage(shapeSize(input.Shape)), g)
}

// Pow raises every element of t to exponent.
func Pow(t *Tensor, exponent float32) *Tensor {
	backend := resolveBackend(t)
	out := backend.PowForward(t.ensureStorage(), exponent)
	res := newTensorFromStorage(out, append([]int(nil), t.Shape...), t.ReqGrad, backend)
	res.Op = PowOp{Exponent: exponent}
	res.Parents = []*Tensor{t}
	return res
}

// Sqrt takes the elementwise square root.
func Sqrt(t *Tensor) *Tensor {
	return unaryOp(t, func(b Backend, s TensorStorage) TensorStorage {
		return b.SqrtForward(s)
	}, SqrtOp{})
}

type SqrtOp struct{}

func (op SqrtOp) Backward(t *Tensor) {
	unaryBackward(t, func(b Backend, in, g TensorStorage) TensorStorage {
		return b.SqrtBackward(in, g)
	})
}

// Exp takes the elementwise exponential.
func Exp(t *Tensor) *Tensor {
	return unaryOp(t, func(b Backend, s TensorStorage) TensorStorage {
		return b.ExpForward(s)
	}, ExpOp{})
}

type ExpOp struct{}

func (op ExpOp) Backward(t *Tensor) {
	unaryBackward(t, func(b Backend, in, g TensorStorage) TensorStorage {
		return b.ExpBackward(in, g)
	})
}

// Log takes the elementwise natural logarithm.
func Log(t *Tensor) *Tensor {
	return unaryOp(t, func(b Backend, s TensorStorage) TensorStorage {
		return b.LogForward(s)
	}, LogOp{})
}

type LogOp struct{}

func (op LogOp) Backward(t *Tensor) {
	unaryBackward(t, func(b Backend, in, g TensorStorage) TensorStorage {
		return b.LogBackward(in, g)
	})
}
