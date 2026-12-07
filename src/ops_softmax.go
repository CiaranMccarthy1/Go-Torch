package gotorch

import (
	"fmt"
	"math"
)

type SoftmaxOp struct {
	Dim int
}

func (op SoftmaxOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	inputGrad := input.ensureGradStorage(shapeSize(input.Shape))
	grad := backend.SoftmaxBackward(input.ensureStorage(), t.gradStorage, input.Shape, op.Dim)
	backend.AddInPlace(inputGrad, grad)
}

// Softmax applies the softmax function along dim (default: last dimension).
// Negative dims count from the end, e.g. -1 is the last dimension.
func Softmax(t *Tensor, dim ...int) *Tensor {
	d := -1
	if len(dim) > 0 {
		d = dim[0]
	}
	backend := resolveBackend(t)
	out := backend.SoftmaxForward(t.ensureStorage(), t.Shape, d)
	res := newTensorFromStorage(out, append([]int(nil), t.Shape...), t.ReqGrad, backend)
	res.Op = SoftmaxOp{Dim: d}
	res.Parents = []*Tensor{t}
	return res
}

type LogSoftmaxOp struct {
	Dim int
}

func (op LogSoftmaxOp) Backward(t *Tensor) {
	input := t.Parents[0]
	if !input.ReqGrad || t.gradStorage == nil {
		return
	}
	backend := resolveBackend(input, t)
	inputGrad := input.ensureGradStorage(shapeSize(input.Shape))
	grad := backend.LogSoftmaxBackward(input.ensureStorage(), t.gradStorage, input.Shape, op.Dim)
	backend.AddInPlace(inputGrad, grad)
}

// LogSoftmax applies log-softmax along dim (default: last dimension).
// Prefer this over Softmax followed by log for numerical stability.
func LogSoftmax(t *Tensor, dim ...int) *Tensor {
	d := -1
	if len(dim) > 0 {
		d = dim[0]
	}
	backend := resolveBackend(t)
	out := backend.LogSoftmaxForward(t.ensureStorage(), t.Shape, d)
	res := newTensorFromStorage(out, append([]int(nil), t.Shape...), t.ReqGrad, backend)
	res.Op = LogSoftmaxOp{Dim: d}
	res.Parents = []*Tensor{t}
	return res
}

type HSNode struct {
	ID     int
	Weight *Tensor
}
type HSPath struct {
	Nodes      []*HSNode
	Directions []float32
}
type HierarchicalSoftmax struct {
	Nodes     []*HSNode
	Paths     map[int]HSPath
	hiddenDim int
}

func NewHierarchicalSoftmax(vocabSize, hiddenDim int) *HierarchicalSoftmax {
	if vocabSize <= 0 || hiddenDim <= 0 {
		panic(fmt.Sprintf("NewHierarchicalSoftmax: expected positive vocabulary and hidden dimensions, got %d and %d", vocabSize, hiddenDim))
	}
	hs := &HierarchicalSoftmax{hiddenDim: hiddenDim, Nodes: make([]*HSNode, vocabSize-1), Paths: make(map[int]HSPath)}
	for i := 0; i < vocabSize-1; i++ {
		hs.Nodes[i] = &HSNode{ID: i, Weight: NewTensor(nil, []int{1, hiddenDim}, true)}
	}
	for wordID := 0; wordID < vocabSize; wordID++ {
		path := HSPath{}
		curr := wordID + vocabSize - 1
		for curr > 0 {
			parent := (curr - 1) / 2
			path.Nodes = append([]*HSNode{hs.Nodes[parent]}, path.Nodes...)
			dir := float32(0.0)
			if curr%2 == 1 {
				dir = 1.0
			}
			path.Directions = append([]float32{dir}, path.Directions...)
			curr = parent
		}
		hs.Paths[wordID] = path
	}
	return hs
}

type HSLossOp struct {
	HS     *HierarchicalSoftmax
	Target int
}

func (op HSLossOp) Backward(t *Tensor) {
	hidden := t.Parents[0]
	backend := resolveBackend(t, hidden)
	hiddenData := hidden.Data()
	if len(hiddenData) == 0 {
		return
	}

	scale := float32(1.0)
	gradOut := t.Grad()
	if len(gradOut) == 1 {
		scale = gradOut[0]
	}

	var hiddenGradStorage TensorStorage
	if hidden.ReqGrad {
		hiddenGradStorage = hidden.ensureGradStorage(shapeSize(hidden.Shape))
	}

	path := op.HS.Paths[op.Target]
	for i, node := range path.Nodes {
		nodeData := node.Weight.Data()
		var score float32
		for k := range hiddenData {
			score += nodeData[k] * hiddenData[k]
		}

		direction := float64(path.Directions[i])
		grad := float32((1-direction)/(1+math.Exp(-float64(score)))-
			direction/(1+math.Exp(float64(score)))) * scale

		if node.Weight.ReqGrad {
			weightBackend := resolveBackend(node.Weight)
			nodeGradStorage := node.Weight.ensureGradStorage(shapeSize(node.Weight.Shape))
			nodeGrad := make([]float32, len(nodeData))
			for k := range nodeData {
				nodeGrad[k] = grad * hiddenData[k]
			}
			weightBackend.AddInPlace(nodeGradStorage, weightBackend.CopyToDevice(nodeGrad))
		}

		if hidden.ReqGrad {
			hiddenGrad := make([]float32, len(hiddenData))
			for k := range hiddenData {
				hiddenGrad[k] = grad * nodeData[k]
			}
			backend.AddInPlace(hiddenGradStorage, backend.CopyToDevice(hiddenGrad))
		}
	}
}

func HSLoss(hs *HierarchicalSoftmax, hidden *Tensor, targetID int) *Tensor {
	path, ok := hs.Paths[targetID]
	if !ok {
		panic(fmt.Sprintf("HSLoss: unknown target %d", targetID))
	}
	backend := resolveBackend(hidden)
	hiddenData := hidden.Data()
	if hs.hiddenDim > 0 && len(hiddenData) != hs.hiddenDim {
		panic(fmt.Sprintf("HSLoss: got %d hidden values, want %d", len(hiddenData), hs.hiddenDim))
	}
	loss := 0.0
	for i, node := range path.Nodes {
		nodeData := node.Weight.Data()
		if len(hiddenData) != len(nodeData) {
			panic(fmt.Sprintf("HSLoss: got %d hidden values, want %d", len(hiddenData), len(nodeData)))
		}
		var score float32
		for k := range hiddenData {
			score += nodeData[k] * hiddenData[k]
		}
		loss += binaryLogitLoss(float64(score), float64(path.Directions[i]))
	}
	res := NewTensorWithBackend([]float32{float32(loss)}, []int{1}, true, backend)
	res.Op = HSLossOp{HS: hs, Target: targetID}
	res.Parents = []*Tensor{hidden}
	return res
}
