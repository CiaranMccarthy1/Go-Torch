package gotorch

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// Module is a parameterized layer with train/eval modes.
type Module interface {
	Forward(x *Tensor) *Tensor
	Parameters() []*Tensor
	SetTraining(bool)
	IsTraining() bool
}

// BaseModule embeds train/eval state. Embed it in every Module.
type BaseModule struct {
	training bool
}

func NewBaseModule() BaseModule {
	return BaseModule{training: true}
}

func (m *BaseModule) SetTraining(training bool) {
	m.training = training
}

// IsTraining reports train mode (defaults to true on zero value).
func (m *BaseModule) IsTraining() bool {
	if m == nil {
		return true
	}
	return m.training
}

// Train puts a module (and, for containers, its children) in training mode.
func Train(m Module) {
	m.SetTraining(true)
	if s, ok := m.(*Sequential); ok {
		for _, l := range s.Layers {
			Train(l)
		}
	}
}

// Eval puts a module (and children) in eval mode.
func Eval(m Module) {
	m.SetTraining(false)
	if s, ok := m.(*Sequential); ok {
		for _, l := range s.Layers {
			Eval(l)
		}
	}
}

// Sequential chains modules: out = L_n(...L_1(x)).
type Sequential struct {
	BaseModule
	Layers []Module
}

func NewSequential(layers ...Module) *Sequential {
	return &Sequential{BaseModule: NewBaseModule(), Layers: layers}
}

func (s *Sequential) Forward(x *Tensor) *Tensor {
	out := x
	for _, l := range s.Layers {
		out = l.Forward(out)
	}
	return out
}

// Parameters concatenates all child parameters.
func (s *Sequential) Parameters() []*Tensor {
	var out []*Tensor
	for _, l := range s.Layers {
		out = append(out, l.Parameters()...)
	}
	return out
}

// SetTraining propagates the mode to all children.
func (s *Sequential) SetTraining(training bool) {
	s.training = training
	for _, l := range s.Layers {
		l.SetTraining(training)
	}
}

// Linear is y = xW + b with W [in, out] (so MatMul(x, W) applies directly)
// and optional bias [out], broadcast over leading dims.
type Linear struct {
	BaseModule
	Weight *Tensor
	Bias   *Tensor
	In     int
	Out    int
}

// NewLinear creates a Linear layer with Xavier-uniform weights and zero bias.
// Pass bias=false to omit the bias term.
func NewLinear(in, out int, bias bool) *Linear {
	if in <= 0 || out <= 0 {
		panic(fmt.Sprintf("NewLinear: invalid dims in=%d out=%d", in, out))
	}
	l := &Linear{
		BaseModule: NewBaseModule(),
		Weight:     NewTensor(XavierUniform(in, out), []int{in, out}, true),
		In:         in,
		Out:        out,
	}
	if bias {
		l.Bias = NewTensor(nil, []int{out}, true)
	}
	return l
}

// Forward applies the affine map, supporting batched [..., in] inputs.
func (l *Linear) Forward(x *Tensor) *Tensor {
	if len(x.Shape) == 0 || x.Shape[len(x.Shape)-1] != l.In {
		panic(fmt.Sprintf("Linear: expected last dim %d, got shape %v", l.In, x.Shape))
	}
	y := MatMul(x, l.Weight)
	if l.Bias != nil {
		y = Add(y, l.Bias)
	}
	return y
}

func (l *Linear) Parameters() []*Tensor {
	if l.Bias != nil {
		return []*Tensor{l.Weight, l.Bias}
	}
	return []*Tensor{l.Weight}
}

// Embedding is a learnable lookup table [vocab, dim].
type Embedding struct {
	BaseModule
	Weight *Tensor
	Vocab  int
	Dim    int
}

// NewEmbedding creates a table with small random weights.
func NewEmbedding(vocab, dim int) *Embedding {
	if vocab <= 0 || dim <= 0 {
		panic(fmt.Sprintf("NewEmbedding: invalid vocab=%d dim=%d", vocab, dim))
	}
	return &Embedding{
		BaseModule: NewBaseModule(),
		Weight:     NewTensor(RandNorm(vocab*dim, 1), []int{vocab, dim}, true),
		Vocab:      vocab,
		Dim:        dim,
	}
}

func (e *Embedding) Forward(indices *Tensor) *Tensor {
	return Embed(e.Weight, indices)
}

// ForwardInt gathers rows for a Go slice of indices.
func (e *Embedding) ForwardInt(indices []int) *Tensor {
	return EmbedInt(e.Weight, indices)
}

func (e *Embedding) Parameters() []*Tensor {
	return []*Tensor{e.Weight}
}

// FuncModule wraps a plain func(*Tensor) *Tensor (e.g. ReLU, GELU, Softmax)
// as a parameter-free Module for use in Sequential.
type FuncModule struct {
	BaseModule
	F    func(*Tensor) *Tensor
	Name string
}

func NewFuncModule(name string, f func(*Tensor) *Tensor) *FuncModule {
	return &FuncModule{BaseModule: NewBaseModule(), F: f, Name: name}
}

func (m *FuncModule) Forward(x *Tensor) *Tensor {
	return m.F(x)
}

func (m *FuncModule) Parameters() []*Tensor {
	return nil
}

// Binary layout: [magic "GTR1"][u32 count] per param: [u32 rank][rank x u32 dim][u32 len][len x f32 LE]

var modelMagic = []byte{'G', 'T', 'R', '1'}

// SaveParams writes parameters to path in row-major float32 LE.
func SaveParams(path string, params []*Tensor) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	buf := make([]byte, 4)
	if _, err := f.Write(modelMagic); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(buf, uint32(len(params)))
	if _, err := f.Write(buf); err != nil {
		return err
	}
	for i, p := range params {
		if p == nil {
			return fmt.Errorf("param %d is nil", i)
		}
		data := p.Data()
		binary.LittleEndian.PutUint32(buf, uint32(len(p.Shape)))
		if _, err := f.Write(buf); err != nil {
			return err
		}
		for _, d := range p.Shape {
			binary.LittleEndian.PutUint32(buf, uint32(d))
			if _, err := f.Write(buf); err != nil {
				return err
			}
		}
		binary.LittleEndian.PutUint32(buf, uint32(len(data)))
		if _, err := f.Write(buf); err != nil {
			return err
		}
		raw := make([]byte, 4*len(data))
		for j, v := range data {
			binary.LittleEndian.PutUint32(raw[j*4:], math.Float32bits(v))
		}
		if _, err := f.Write(raw); err != nil {
			return err
		}
	}
	return nil
}

// LoadParams reads parameters from path, validating count and shapes.
func LoadParams(path string, params []*Tensor) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	off := 0
	need := func(n int) []byte {
		if off+n > len(raw) {
			return nil
		}
		b := raw[off : off+n]
		off += n
		return b
	}

	if magic := need(4); magic == nil || string(magic) != string(modelMagic) {
		return fmt.Errorf("not a go-torch model file")
	}
	countBytes := need(4)
	if countBytes == nil {
		return fmt.Errorf("truncated model file")
	}
	count := int(binary.LittleEndian.Uint32(countBytes))
	if count != len(params) {
		return fmt.Errorf("param count mismatch: file has %d, model has %d", count, len(params))
	}
	for i, p := range params {
		rb := need(4)
		if rb == nil {
			return fmt.Errorf("truncated model file at param %d", i)
		}
		rank := int(binary.LittleEndian.Uint32(rb))
		shape := make([]int, rank)
		for d := 0; d < rank; d++ {
			db := need(4)
			if db == nil {
				return fmt.Errorf("truncated model file at param %d shape", i)
			}
			shape[d] = int(binary.LittleEndian.Uint32(db))
		}
		if len(shape) != len(p.Shape) {
			return fmt.Errorf("param %d rank mismatch: file %v vs model %v", i, shape, p.Shape)
		}
		for d := range shape {
			if shape[d] != p.Shape[d] {
				return fmt.Errorf("param %d shape mismatch: file %v vs model %v", i, shape, p.Shape)
			}
		}
		lb := need(4)
		if lb == nil {
			return fmt.Errorf("truncated model file at param %d data", i)
		}
		n := int(binary.LittleEndian.Uint32(lb))
		db := need(4 * n)
		if db == nil {
			return fmt.Errorf("truncated model file at param %d values", i)
		}
		data := make([]float32, n)
		for j := range data {
			data[j] = math.Float32frombits(binary.LittleEndian.Uint32(db[j*4:]))
		}
		storage := p.ensureBackend().CopyToDevice(data)
		p.storage = storage
	}
	return nil
}

func SaveModule(path string, m Module) error {
	return SaveParams(path, m.Parameters())
}

func LoadModule(path string, m Module) error {
	return LoadParams(path, m.Parameters())
}
