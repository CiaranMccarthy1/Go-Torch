package gotorch

import "fmt"

// Dropout applies inverted dropout: each element is zeroed with probability p
// and survivors are scaled by 1/(1-p), so no scaling is needed at eval time.
// In eval mode (training=false) the input passes through unchanged.
// The mask flows through Mul, so gradients are masked identically.
func Dropout(x *Tensor, p float32, training bool) *Tensor {
	if !training || p <= 0 {
		return x
	}
	if p >= 1 {
		panic(fmt.Sprintf("Dropout: p must be in [0, 1), got %f", p))
	}
	scale := 1 / (1 - p)
	n := shapeSize(x.Shape)
	mask := make([]float32, n)
	for i := range mask {
		if randFloat64() >= float64(p) {
			mask[i] = scale
		}
	}
	backend := resolveBackend(x)
	maskT := newTensorFromStorage(backend.CopyToDevice(mask), append([]int(nil), x.Shape...), false, backend)
	return Mul(x, maskT)
}

// DropoutModule is the Module form of Dropout, honoring Train/Eval mode.
type DropoutModule struct {
	BaseModule
	P float32
}

func NewDropout(p float32) *DropoutModule {
	return &DropoutModule{BaseModule: NewBaseModule(), P: p}
}

func (d *DropoutModule) Forward(x *Tensor) *Tensor {
	return Dropout(x, d.P, d.IsTraining())
}

func (d *DropoutModule) Parameters() []*Tensor {
	return nil
}
