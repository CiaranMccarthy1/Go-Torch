package gotorch

// SGD is stochastic gradient descent with optional momentum.
//
//	opt := NewSGD(params, 0.01)
//	opt := NewSGDMomentum(params, 0.01, 0.9)
//	loss.Backward()
//	opt.Step()
//	opt.ZeroGrad()
type SGD struct {
	Params   []*Tensor
	LR       float32
	Momentum float32
	velocity map[*Tensor]TensorStorage
}

func NewSGD(params []*Tensor, lr float32) *SGD {
	return &SGD{Params: params, LR: lr}
}

// NewSGDMomentum creates SGD with a momentum buffer per parameter.
func NewSGDMomentum(params []*Tensor, lr, momentum float32) *SGD {
	return &SGD{Params: params, LR: lr, Momentum: momentum, velocity: make(map[*Tensor]TensorStorage)}
}

func (o *SGD) Step() {
	for _, p := range o.Params {
		if p == nil || p.gradStorage == nil {
			continue
		}
		backend := resolveBackend(p)
		if o.Momentum == 0 {
			backend.SGDStep(p.ensureStorage(), p.gradStorage, o.LR)
			continue
		}
		if o.velocity == nil {
			o.velocity = make(map[*Tensor]TensorStorage)
		}
		v, ok := o.velocity[p]
		if !ok {
			v = backend.ZeroStorage(shapeSize(p.Shape))
			o.velocity[p] = v
		}
		backend.SGDMomentumStep(p.ensureStorage(), p.gradStorage, v, o.LR, o.Momentum)
	}
}

func (o *SGD) ZeroGrad() {
	ZeroGradAll(o.Params)
}

func (o *SGD) GetLR() float32 {
	return o.LR
}

func (o *SGD) SetLR(lr float32) {
	o.LR = lr
}

// Adam is the Adam optimizer with per-parameter first/second moment state.
type Adam struct {
	Params []*Tensor
	LR     float32
	Beta1  float32
	Beta2  float32
	Eps    float32
	step   int
	m      map[*Tensor]TensorStorage
	v      map[*Tensor]TensorStorage
}

// NewAdam creates an Adam optimizer with standard defaults for any
// zero-valued hyperparameter (lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8).
func NewAdam(params []*Tensor, lr, beta1, beta2, eps float32) *Adam {
	if lr == 0 {
		lr = 1e-3
	}
	if beta1 == 0 {
		beta1 = 0.9
	}
	if beta2 == 0 {
		beta2 = 0.999
	}
	if eps == 0 {
		eps = 1e-8
	}
	return &Adam{
		Params: params, LR: lr, Beta1: beta1, Beta2: beta2, Eps: eps,
		m: make(map[*Tensor]TensorStorage), v: make(map[*Tensor]TensorStorage),
	}
}

func (o *Adam) Step() {
	o.step++
	for _, p := range o.Params {
		if p == nil || p.gradStorage == nil {
			continue
		}
		backend := resolveBackend(p)
		m, ok := o.m[p]
		if !ok {
			m = backend.ZeroStorage(shapeSize(p.Shape))
			o.m[p] = m
		}
		v, ok := o.v[p]
		if !ok {
			v = backend.ZeroStorage(shapeSize(p.Shape))
			o.v[p] = v
		}
		backend.AdamStep(p.ensureStorage(), p.gradStorage, m, v, o.LR, o.Beta1, o.Beta2, o.Eps, o.step)
	}
}

func (o *Adam) ZeroGrad() {
	ZeroGradAll(o.Params)
}

func (o *Adam) GetLR() float32 {
	return o.LR
}

func (o *Adam) SetLR(lr float32) {
	o.LR = lr
}
