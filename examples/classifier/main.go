package main

// Binary classifier trained with CrossEntropyLoss + SGD.
// Bias is folded into W via a ones column in X (no broadcast Add needed).
import (
	"fmt"

	gt "github.com/CiaranMccarthy1/go-torch/src"
)

func main() {
	fmt.Println("Running go-torch classifier example...")

	// 4 samples, 2 features + bias column; 2 classes.
	X := gt.NewTensor([]float32{
		1, 0, 1,
		0, 1, 1,
		-1, 0, 1,
		0, -1, 1,
	}, []int{4, 3}, false)
	targets := []int{0, 0, 1, 1}

	W := gt.NewTensor([]float32{0.5, -0.5, -0.5, 0.5, 0, 0}, []int{3, 2}, true)
	opt := gt.NewSGD([]*gt.Tensor{W}, 0.5)

	for iter := 0; iter < 100; iter++ {
		opt.ZeroGrad()
		logits := gt.MatMul(X, W)
		loss := gt.CrossEntropyLoss(logits, targets)
		if iter%20 == 0 {
			fmt.Printf("iter %3d loss %.4f\n", iter, loss.Data()[0])
		}
		loss.Backward()
		opt.Step()
	}

	probs := gt.Softmax(gt.MatMul(X, W)).Data()
	fmt.Printf("P(class 0) per sample: %.3f %.3f %.3f %.3f\n", probs[0], probs[2], probs[4], probs[6])
}
