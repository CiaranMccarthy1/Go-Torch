package main

// MLP classifier built from the Module system: Sequential + Linear +
// LayerNorm + Dropout, trained with Adam, StepLR scheduling, and gradient
// clipping, then saved to disk.
import (
	"fmt"

	gt "github.com/CiaranMccarthy1/go-torch/src"
)

func main() {
	fmt.Println("Running go-torch MLP example...")
	gt.SeedRNG(0)

	X := gt.NewTensor([]float32{
		1, 0,
		0, 1,
		-1, 0,
		0, -1,
	}, []int{4, 2}, false)
	targets := []int{0, 0, 1, 1}

	model := gt.NewSequential(
		gt.NewLinear(2, 16, true),
		gt.NewFuncModule("gelu", gt.GELU),
		gt.NewLayerNorm([]int{16}),
		gt.NewDropout(0.1),
		gt.NewLinear(16, 2, true),
	)
	opt := gt.NewAdam(model.Parameters(), 0.05, 0, 0, 0)
	sched := gt.NewStepLR(opt, 40, 0.5)

	for iter := 1; iter <= 120; iter++ {
		opt.ZeroGrad()
		loss := gt.CrossEntropyLoss(model.Forward(X), targets)
		loss.Backward()
		gt.ClipGradNorm(model.Parameters(), 1.0)
		opt.Step()
		sched.Step()
		if iter%30 == 0 {
			fmt.Printf("iter %3d loss %.4f lr %.4f\n", iter, loss.Data()[0], sched.GetLR())
		}
	}

	gt.Eval(model)
	probs := gt.Softmax(model.Forward(X)).Data()
	fmt.Printf("P(class 0): %.3f %.3f %.3f %.3f\n", probs[0], probs[2], probs[4], probs[6])

	if err := gt.SaveModule("mlp.gtr", model); err != nil {
		panic(err)
	}
	fmt.Println("saved mlp.gtr")
}
