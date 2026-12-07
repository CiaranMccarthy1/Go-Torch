package gotorch

import (
	"fmt"
	"slices"
)

// meanKeep reduces a single dim with keepDim=true so results stay broadcastable.
func meanKeep(t *Tensor, dim int) *Tensor {
	return Mean(t, dim, true)
}

// LayerNorm normalizes over the last len(NormalizedShape) dims, then applies
// per-element affine weights. Fully composed from differentiable primitives,
// so gradients flow through mean and variance.
type LayerNorm struct {
	BaseModule
	Weight          *Tensor
	Bias            *Tensor
	NormalizedShape []int
	Eps             float32
}

// NewLayerNorm creates a LayerNorm with weight=1, bias=0.
func NewLayerNorm(normalizedShape []int) *LayerNorm {
	weight := Ones(normalizedShape)
	weight.ReqGrad = true
	return &LayerNorm{
		BaseModule:      NewBaseModule(),
		Weight:          weight,
		Bias:            NewTensor(nil, normalizedShape, true),
		NormalizedShape: append([]int(nil), normalizedShape...),
		Eps:             1e-5,
	}
}

func (ln *LayerNorm) Forward(x *Tensor) *Tensor {
	inner := shapeSize(ln.NormalizedShape)
	offset := len(x.Shape) - len(ln.NormalizedShape)
	if offset < 0 || !slices.Equal(x.Shape[offset:], ln.NormalizedShape) || inner <= 0 {
		panic(fmt.Sprintf("LayerNorm: expected trailing shape %v, got %v", ln.NormalizedShape, x.Shape))
	}
	outer := shapeSize(x.Shape) / inner
	eps := ln.Eps
	if eps == 0 {
		eps = 1e-5
	}

	r := Reshape(x, []int{outer, inner})
	mu := meanKeep(r, 1)
	diff := Sub(r, mu)
	vr := meanKeep(Mul(diff, diff), 1)
	hat := Div(diff, Sqrt(Add(vr, Scalar(eps))))
	hat = Reshape(hat, x.Shape)
	return Add(Mul(hat, ln.Weight), ln.Bias)
}

func (ln *LayerNorm) Parameters() []*Tensor {
	return []*Tensor{ln.Weight, ln.Bias}
}

// channelExpand broadcasts a [C] vector to [1, C, 1, ...] of the given rank.
func channelExpand(t *Tensor, rank int) *Tensor {
	if len(t.Shape) != 1 {
		panic(fmt.Sprintf("channelExpand expects 1D tensor, got %v", t.Shape))
	}
	out := Unsqueeze(t, 0)
	for i := 0; i < rank-2; i++ {
		out = Unsqueeze(out, -1)
	}
	return out
}

// BatchNorm normalizes per-channel over batch (and spatial) dims.
// In training mode batch stats carry gradients and running stats update;
// in eval mode stored running stats are used as constants.
type BatchNorm struct {
	BaseModule
	Weight      *Tensor // [C]
	Bias        *Tensor // [C]
	RunningMean []float32
	RunningVar  []float32
	Momentum    float32
	Eps         float32
	NumFeatures int
}

// NewBatchNorm creates a BatchNorm for C channels.
func NewBatchNorm(numFeatures int) *BatchNorm {
	ones := make([]float32, numFeatures)
	for i := range ones {
		ones[i] = 1
	}
	return &BatchNorm{
		BaseModule:  NewBaseModule(),
		Weight:      NewTensor(ones, []int{numFeatures}, true),
		Bias:        NewTensor(nil, []int{numFeatures}, true),
		RunningMean: make([]float32, numFeatures),
		RunningVar: func() []float32 {
			v := make([]float32, numFeatures)
			for i := range v {
				v[i] = 1
			}
			return v
		}(),
		Momentum:    0.1,
		Eps:         1e-5,
		NumFeatures: numFeatures,
	}
}

func (bn *BatchNorm) Forward(x *Tensor) *Tensor {
	if len(x.Shape) < 2 || x.Shape[1] != bn.NumFeatures {
		panic(fmt.Sprintf("BatchNorm: expected shape [N, %d, ...], got %v", bn.NumFeatures, x.Shape))
	}
	eps := bn.Eps
	if eps == 0 {
		eps = 1e-5
	}
	backend := resolveBackend(x)

	var mu, vr *Tensor
	if bn.IsTraining() {
		// Per-channel stats: move channels front, flatten rest.
		axes := append([]int{1, 0}, rangeFrom(2, len(x.Shape))...)
		p := Permute(x, axes...)
		m := shapeSize(x.Shape) / bn.NumFeatures
		flat := Reshape(p, []int{bn.NumFeatures, m})
		mu = Mean(flat, 1)
		diff := Sub(flat, Unsqueeze(mu, 1))
		vr = Mean(Mul(diff, diff), 1)

		// Update running buffers (no grad).
		muData := mu.Data()
		vrData := vr.Data()
		mom := bn.Momentum
		if mom == 0 {
			mom = 0.1
		}
		for c := 0; c < bn.NumFeatures; c++ {
			bn.RunningMean[c] = (1-mom)*bn.RunningMean[c] + mom*muData[c]
			bn.RunningVar[c] = (1-mom)*bn.RunningVar[c] + mom*vrData[c]
		}
	} else {
		mu = newTensorFromStorage(backend.CopyToDevice(append([]float32(nil), bn.RunningMean...)), []int{bn.NumFeatures}, false, backend)
		vr = newTensorFromStorage(backend.CopyToDevice(append([]float32(nil), bn.RunningVar...)), []int{bn.NumFeatures}, false, backend)
	}

	muB := Expand(channelExpand(mu, len(x.Shape)), x.Shape)
	vrB := Expand(channelExpand(vr, len(x.Shape)), x.Shape)
	wB := Expand(channelExpand(bn.Weight, len(x.Shape)), x.Shape)
	bB := Expand(channelExpand(bn.Bias, len(x.Shape)), x.Shape)

	hat := Div(Sub(x, muB), Sqrt(Add(vrB, Scalar(eps))))
	return Add(Mul(hat, wB), bB)
}

// CheckpointBuffers returns the running statistics used for evaluation.
func (bn *BatchNorm) CheckpointBuffers() [][]float32 {
	return [][]float32{bn.RunningMean, bn.RunningVar}
}

// Parameters returns weight and bias. Running stats are buffers, not params.
func (bn *BatchNorm) Parameters() []*Tensor {
	return []*Tensor{bn.Weight, bn.Bias}
}

func rangeFrom(start, end int) []int {
	out := make([]int, 0, end-start)
	for i := start; i < end; i++ {
		out = append(out, i)
	}
	return out
}

// GroupNorm normalizes over groups of channels. Channels are split into
// NumGroups contiguous groups; stats are per (N, group).
type GroupNorm struct {
	BaseModule
	Weight      *Tensor // [C]
	Bias        *Tensor // [C]
	NumGroups   int
	NumChannels int
	Eps         float32
}

// NewGroupNorm creates a GroupNorm; numChannels must divide into numGroups.
func NewGroupNorm(numGroups, numChannels int) *GroupNorm {
	if numChannels%numGroups != 0 {
		panic(fmt.Sprintf("GroupNorm: %d channels not divisible by %d groups", numChannels, numGroups))
	}
	ones := make([]float32, numChannels)
	for i := range ones {
		ones[i] = 1
	}
	return &GroupNorm{
		BaseModule:  NewBaseModule(),
		Weight:      NewTensor(ones, []int{numChannels}, true),
		Bias:        NewTensor(nil, []int{numChannels}, true),
		NumGroups:   numGroups,
		NumChannels: numChannels,
		Eps:         1e-5,
	}
}

func (gn *GroupNorm) Forward(x *Tensor) *Tensor {
	if len(x.Shape) < 2 || x.Shape[1] != gn.NumChannels {
		panic(fmt.Sprintf("GroupNorm: expected shape [N, %d, ...], got %v", gn.NumChannels, x.Shape))
	}
	eps := gn.Eps
	if eps == 0 {
		eps = 1e-5
	}
	n := x.Shape[0]
	cg := gn.NumChannels / gn.NumGroups
	rest := append([]int(nil), x.Shape[2:]...)
	m := cg * shapeSize(rest)

	// [N, C, ...] -> [N, G, Cg, ...] (contiguous split) -> [N, G, M].
	g := Reshape(x, append([]int{n, gn.NumGroups, cg}, rest...))
	flat := Reshape(g, []int{n, gn.NumGroups, m})
	mu := meanKeep(flat, 2)
	diff := Sub(flat, mu)
	vr := meanKeep(Mul(diff, diff), 2)
	hat := Div(diff, Sqrt(Add(vr, Scalar(eps))))
	hat = Reshape(hat, x.Shape)

	wB := Expand(channelExpand(gn.Weight, len(x.Shape)), x.Shape)
	bB := Expand(channelExpand(gn.Bias, len(x.Shape)), x.Shape)
	return Add(Mul(hat, wB), bB)
}

func (gn *GroupNorm) Parameters() []*Tensor {
	return []*Tensor{gn.Weight, gn.Bias}
}
