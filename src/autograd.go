package gotorch

import "fmt"

type Operation interface {
	Backward(t *Tensor)
}

func (t *Tensor) Backward() {
	if t.Op != nil {
		t.gradStorage = t.backwardSeed
	}
	if t.gradStorage == nil {
		isScalar := len(t.Shape) == 0 || (len(t.Shape) == 1 && t.Shape[0] == 1)

		if !isScalar {
			panic(fmt.Sprintf(
				"cannot autogenerate gradient for non-scalar tensor with shape %v. "+
					"Call SetGrad() with the appropriate gradient shape before Backward()",
				t.Shape,
			))
		}
		t.gradStorage = t.ensureBackend().CopyToDevice([]float32{1})
	}
	order := []*Tensor{}
	visited := make(map[*Tensor]bool)
	var build func(*Tensor)
	build = func(v *Tensor) {
		if !visited[v] {
			visited[v] = true
			for _, p := range v.Parents {
				build(p)
			}
			order = append(order, v)
		}
	}
	build(t)
	// Intermediate gradients belong to this traversal. Leaf gradients accumulate.
	for _, node := range order {
		if node != t && node.Op != nil {
			node.gradStorage = nil
		}
	}
	for i := len(order) - 1; i >= 0; i-- {
		node := order[i]
		if node.Op != nil && node.gradStorage != nil {
			node.Op.Backward(node)
		}
	}
}
