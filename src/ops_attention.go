package gotorch

import (
	"fmt"
	"math"
)

// ScaledDotProductAttention computes softmax(Q K^T / sqrt(d)) V.
// q: [..., Sq, D], k/v: [..., Sk, D]/[..., Sk, Dv].
// mask, if non-nil, is an additive broadcastable bias (e.g. CausalMask).
func ScaledDotProductAttention(q, k, v, mask *Tensor) *Tensor {
	dk := q.Shape[len(q.Shape)-1]
	if k.Shape[len(k.Shape)-1] != dk {
		panic(fmt.Sprintf("attention head dim mismatch: q %v vs k %v", q.Shape, k.Shape))
	}
	scores := Scale(MatMul(q, TransposeLastTwo(k)), float32(1/math.Sqrt(float64(dk))))
	if mask != nil {
		scores = Add(scores, mask)
	}
	probs := Softmax(scores, -1)
	return MatMul(probs, v)
}

// CausalMask returns an additive [seq, seq] mask allowing each position to
// attend only to itself and earlier positions (0 kept, -1e9 masked).
func CausalMask(seqLen int) *Tensor {
	data := make([]float32, seqLen*seqLen)
	for i := 0; i < seqLen; i++ {
		for j := 0; j < seqLen; j++ {
			if j > i {
				data[i*seqLen+j] = -1e9
			}
		}
	}
	return NewTensor(data, []int{seqLen, seqLen}, false)
}

// MultiHeadAttention is self-attention with H heads and QKV+O projections.
// Input/output: [B, S, D].
type MultiHeadAttention struct {
	BaseModule
	NumHeads int
	DModel   int
	DHead    int
	WQ       *Linear
	WK       *Linear
	WV       *Linear
	WO       *Linear
	Drop     *DropoutModule
}

// NewMultiHeadAttention creates MHA with dModel divisible by numHeads.
func NewMultiHeadAttention(dModel, numHeads int, dropoutP float32) *MultiHeadAttention {
	if dModel%numHeads != 0 {
		panic(fmt.Sprintf("NewMultiHeadAttention: dModel=%d not divisible by heads=%d", dModel, numHeads))
	}
	return &MultiHeadAttention{
		BaseModule: NewBaseModule(),
		NumHeads:   numHeads,
		DModel:     dModel,
		DHead:      dModel / numHeads,
		WQ:         NewLinear(dModel, dModel, false),
		WK:         NewLinear(dModel, dModel, false),
		WV:         NewLinear(dModel, dModel, false),
		WO:         NewLinear(dModel, dModel, false),
		Drop:       NewDropout(dropoutP),
	}
}

// splitHeads reshapes [B, S, D] to [B, H, S, Dh].
func (m *MultiHeadAttention) splitHeads(x *Tensor) *Tensor {
	b, s := x.Shape[0], x.Shape[1]
	return SwapDims(Reshape(x, []int{b, s, m.NumHeads, m.DHead}), 1, 2)
}

// mergeHeads reshapes [B, H, S, Dh] back to [B, S, D].
func (m *MultiHeadAttention) mergeHeads(x *Tensor) *Tensor {
	b, s := x.Shape[0], x.Shape[2]
	return Reshape(SwapDims(x, 1, 2), []int{b, s, m.DModel})
}

func (m *MultiHeadAttention) Forward(x *Tensor) *Tensor {
	return m.ForwardMasked(x, nil)
}

// ForwardMasked runs self-attention with an additive broadcastable mask.
func (m *MultiHeadAttention) ForwardMasked(x *Tensor, mask *Tensor) *Tensor {
	if len(x.Shape) != 3 || x.Shape[2] != m.DModel {
		panic(fmt.Sprintf("MHA: expected [B, S, %d], got %v", m.DModel, x.Shape))
	}
	q := m.splitHeads(m.WQ.Forward(x))
	k := m.splitHeads(m.WK.Forward(x))
	v := m.splitHeads(m.WV.Forward(x))

	dk := m.DHead
	scores := Scale(MatMul(q, TransposeLastTwo(k)), float32(1/math.Sqrt(float64(dk))))
	if mask != nil {
		scores = Add(scores, mask)
	}
	probs := m.Drop.Forward(Softmax(scores, -1))
	out := MatMul(probs, v)
	return m.WO.Forward(m.mergeHeads(out))
}

func (m *MultiHeadAttention) Parameters() []*Tensor {
	var out []*Tensor
	for _, l := range []*Linear{m.WQ, m.WK, m.WV, m.WO} {
		out = append(out, l.Parameters()...)
	}
	return out
}

// SetTraining propagates mode to projections and dropout.
func (m *MultiHeadAttention) SetTraining(training bool) {
	m.training = training
	m.WQ.SetTraining(training)
	m.WK.SetTraining(training)
	m.WV.SetTraining(training)
	m.WO.SetTraining(training)
	m.Drop.SetTraining(training)
}

// TransformerBlock is a pre-norm transformer layer:
// x + Drop(MHA(LN1(x))) then + Drop(MLP(LN2(x))), MLP = D -> 4D -> D.
type TransformerBlock struct {
	BaseModule
	Attn *MultiHeadAttention
	LN1  *LayerNorm
	LN2  *LayerNorm
	MLP1 *Linear
	MLP2 *Linear
	Drop *DropoutModule
}

// NewTransformerBlock creates a block with the given width, heads, dropout.
func NewTransformerBlock(dModel, numHeads int, dropoutP float32) *TransformerBlock {
	return &TransformerBlock{
		BaseModule: NewBaseModule(),
		Attn:       NewMultiHeadAttention(dModel, numHeads, dropoutP),
		LN1:        NewLayerNorm([]int{dModel}),
		LN2:        NewLayerNorm([]int{dModel}),
		MLP1:       NewLinear(dModel, 4*dModel, true),
		MLP2:       NewLinear(4*dModel, dModel, true),
		Drop:       NewDropout(dropoutP),
	}
}

func (t *TransformerBlock) Forward(x *Tensor) *Tensor {
	h := Add(x, t.Drop.Forward(t.Attn.Forward(t.LN1.Forward(x))))
	mlp := t.MLP2.Forward(GELU(t.MLP1.Forward(t.LN2.Forward(h))))
	return Add(h, t.Drop.Forward(mlp))
}

func (t *TransformerBlock) Parameters() []*Tensor {
	var out []*Tensor
	for _, m := range []Module{t.Attn, t.LN1, t.LN2, t.MLP1, t.MLP2} {
		out = append(out, m.Parameters()...)
	}
	return out
}

// SetTraining propagates mode to children.
func (t *TransformerBlock) SetTraining(training bool) {
	t.training = training
	for _, m := range []Module{t.Attn, t.LN1, t.LN2, t.MLP1, t.MLP2, t.Drop} {
		m.SetTraining(training)
	}
}
