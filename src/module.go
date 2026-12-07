package gotorch

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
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

// Checkpoints store a magic and u32 count, then rank, dimensions, and values per record.
// GTR2 uses the same encoding as GTR1 and appends persistent buffers after parameters.

const (
	modelMagic  = "GTR1"
	moduleMagic = "GTR2"
)

// SaveParams atomically replaces path with parameters in row-major float32 LE.
func SaveParams(path string, params []*Tensor) error {
	return saveParams(path, modelMagic, params)
}

func saveParams(path, magic string, params []*Tensor) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".gotorch-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()

	if uint64(len(params)) > math.MaxUint32 {
		return fmt.Errorf("too many parameters")
	}
	if _, err := f.WriteString(magic); err != nil {
		return err
	}
	if err := binary.Write(f, binary.LittleEndian, uint32(len(params))); err != nil {
		return err
	}
	for i, p := range params {
		n, err := checkpointParamSize(p)
		if err != nil {
			return fmt.Errorf("param %d: %w", i, err)
		}
		data := p.Data()
		if len(data) != n {
			return fmt.Errorf("param %d has %d values, want %d", i, len(data), n)
		}
		header := make([]uint32, len(p.Shape)+2)
		header[0] = uint32(len(p.Shape))
		for j, dim := range p.Shape {
			header[j+1] = uint32(dim)
		}
		header[len(header)-1] = uint32(n)
		if err := binary.Write(f, binary.LittleEndian, header); err != nil {
			return err
		}
		if err := binary.Write(f, binary.LittleEndian, data); err != nil {
			return err
		}
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func checkpointParamSize(p *Tensor) (int, error) {
	if p == nil {
		return 0, fmt.Errorf("nil parameter")
	}
	if uint64(len(p.Shape)) > math.MaxUint32 {
		return 0, fmt.Errorf("rank exceeds checkpoint format")
	}
	size := uint64(1)
	for _, dim := range p.Shape {
		if dim < 0 || uint64(dim) > math.MaxUint32 {
			return 0, fmt.Errorf("invalid checkpoint shape %v", p.Shape)
		}
		size *= uint64(dim)
		if size > math.MaxUint32 || size > uint64(math.MaxInt/4) {
			return 0, fmt.Errorf("checkpoint parameter too large: %v", p.Shape)
		}
	}
	return int(size), nil
}

// LoadParams replaces parameter storage only after the entire file is validated.
func LoadParams(path string, params []*Tensor) error {
	return loadParams(path, params, nil)
}

func loadParams(path string, params, buffers []*Tensor) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	var magic [4]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		return fmt.Errorf("read checkpoint magic: %w", err)
	}
	switch string(magic[:]) {
	case modelMagic:
	case moduleMagic:
		if len(buffers) == 0 {
			return fmt.Errorf("checkpoint requires a module with persistent buffers")
		}
		params = append(append([]*Tensor(nil), params...), buffers...)
	default:
		return fmt.Errorf("not a go-torch model file")
	}
	readUint32 := func() (uint32, error) {
		var buf [4]byte
		_, err := io.ReadFull(f, buf[:])
		return binary.LittleEndian.Uint32(buf[:]), err
	}
	count, err := readUint32()
	if err != nil {
		return fmt.Errorf("read parameter count: %w", err)
	}
	if uint64(count) != uint64(len(params)) {
		return fmt.Errorf("param count mismatch: file has %d, model has %d", count, len(params))
	}
	values := make([][]float32, len(params))
	for i, p := range params {
		n, err := checkpointParamSize(p)
		if err != nil {
			return fmt.Errorf("param %d: %w", i, err)
		}
		rank, err := readUint32()
		if err != nil {
			return fmt.Errorf("read param %d rank: %w", i, err)
		}
		if uint64(rank) != uint64(len(p.Shape)) {
			return fmt.Errorf("param %d rank mismatch: file has %d, model has %d", i, rank, len(p.Shape))
		}
		for d, want := range p.Shape {
			dim, err := readUint32()
			if err != nil {
				return fmt.Errorf("read param %d dimension %d: %w", i, d, err)
			}
			if dim != uint32(want) {
				return fmt.Errorf("param %d dimension %d mismatch: file has %d, model has %d", i, d, dim, want)
			}
		}
		count, err := readUint32()
		if err != nil {
			return fmt.Errorf("read param %d value count: %w", i, err)
		}
		if count != uint32(n) {
			return fmt.Errorf("param %d value count mismatch: file has %d, model has %d", i, count, n)
		}
		values[i] = make([]float32, n)
		if err := binary.Read(f, binary.LittleEndian, values[i]); err != nil {
			return fmt.Errorf("read param %d values: %w", i, err)
		}
	}
	var extra [1]byte
	if _, err := io.ReadFull(f, extra[:]); err != io.EOF {
		if err != nil {
			return fmt.Errorf("check end of checkpoint: %w", err)
		}
		return fmt.Errorf("unexpected trailing checkpoint data")
	}

	storages := make([]TensorStorage, len(params))
	for i, p := range params {
		storages[i] = resolveBackend(p).CopyToDevice(values[i])
	}
	for i, p := range params {
		p.storage = storages[i]
	}
	return nil
}

type checkpointBufferProvider interface {
	CheckpointBuffers() [][]float32
}

// CheckpointBuffers returns writable persistent state in checkpoint order.
func (s *Sequential) CheckpointBuffers() [][]float32 {
	var buffers [][]float32
	for _, layer := range s.Layers {
		if state, ok := layer.(checkpointBufferProvider); ok {
			buffers = append(buffers, state.CheckpointBuffers()...)
		}
	}
	return buffers
}

func moduleBuffers(m Module) ([][]float32, []*Tensor) {
	state, ok := m.(checkpointBufferProvider)
	if !ok {
		return nil, nil
	}
	buffers := state.CheckpointBuffers()
	tensors := make([]*Tensor, len(buffers))
	for i, data := range buffers {
		tensors[i] = NewTensorWithBackend(data, []int{len(data)}, false, &NativeBackend{})
	}
	return buffers, tensors
}

// SaveModule saves parameters and any persistent buffers exposed by the module.
func SaveModule(path string, m Module) error {
	_, buffers := moduleBuffers(m)
	params := m.Parameters()
	if len(buffers) == 0 {
		return SaveParams(path, params)
	}
	params = append(append([]*Tensor(nil), params...), buffers...)
	return saveParams(path, moduleMagic, params)
}

// LoadModule restores a module checkpoint or loads parameters from a legacy file.
func LoadModule(path string, m Module) error {
	buffers, tensors := moduleBuffers(m)
	if err := loadParams(path, m.Parameters(), tensors); err != nil {
		return err
	}
	for i, data := range buffers {
		copy(data, tensors[i].Data())
	}
	return nil
}
