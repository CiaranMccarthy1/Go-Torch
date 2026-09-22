package gotorch

import (
	"fmt"
	"math"
)

// LROptimizer is the scheduler-facing subset of SGD/Adam.
type LROptimizer interface {
	GetLR() float32
	SetLR(float32)
}

// StepLR decays the learning rate by gamma every stepSize epochs.
type StepLR struct {
	Opt      LROptimizer
	StepSize int
	Gamma    float32
	epoch    int
}

// NewStepLR creates a step-decay scheduler capturing the optimizer's current LR.
func NewStepLR(opt LROptimizer, stepSize int, gamma float32) *StepLR {
	if stepSize <= 0 {
		panic(fmt.Sprintf("NewStepLR: stepSize=%d must be positive", stepSize))
	}
	return &StepLR{Opt: opt, StepSize: stepSize, Gamma: gamma}
}

func (s *StepLR) Step() {
	s.epoch++
	if s.epoch%s.StepSize == 0 {
		s.Opt.SetLR(s.Opt.GetLR() * s.Gamma)
	}
}

func (s *StepLR) GetLR() float32 {
	return s.Opt.GetLR()
}

// ExponentialLR multiplies the LR by gamma every epoch.
type ExponentialLR struct {
	Opt   LROptimizer
	Gamma float32
}

// NewExponentialLR creates an exponential-decay scheduler.
func NewExponentialLR(opt LROptimizer, gamma float32) *ExponentialLR {
	return &ExponentialLR{Opt: opt, Gamma: gamma}
}

func (s *ExponentialLR) Step() {
	s.Opt.SetLR(s.Opt.GetLR() * s.Gamma)
}

func (s *ExponentialLR) GetLR() float32 {
	return s.Opt.GetLR()
}

// CosineAnnealingLR follows cosine decay from base LR to etaMin over TMax epochs.
type CosineAnnealingLR struct {
	Opt    LROptimizer
	TMax   int
	EtaMin float32
	baseLR float32
	epoch  int
}

// NewCosineAnnealingLR creates the scheduler, capturing the base LR.
func NewCosineAnnealingLR(opt LROptimizer, tMax int, etaMin float32) *CosineAnnealingLR {
	if tMax <= 0 {
		panic(fmt.Sprintf("NewCosineAnnealingLR: tMax=%d must be positive", tMax))
	}
	return &CosineAnnealingLR{Opt: opt, TMax: tMax, EtaMin: etaMin, baseLR: opt.GetLR()}
}

func (s *CosineAnnealingLR) Step() {
	s.epoch++
	t := s.epoch
	if t > s.TMax {
		t = s.TMax
	}
	lr := s.EtaMin + (s.baseLR-s.EtaMin)*(1+float32(math.Cos(math.Pi*float64(t)/float64(s.TMax))))/2
	s.Opt.SetLR(lr)
}

func (s *CosineAnnealingLR) GetLR() float32 {
	return s.Opt.GetLR()
}

// LinearWarmup ramps LR from 0 to base over warmupSteps epochs, then holds.
type LinearWarmup struct {
	Opt         LROptimizer
	WarmupSteps int
	baseLR      float32
	epoch       int
}

// NewLinearWarmup creates the scheduler, capturing the base LR.
func NewLinearWarmup(opt LROptimizer, warmupSteps int) *LinearWarmup {
	if warmupSteps <= 0 {
		panic(fmt.Sprintf("NewLinearWarmup: warmupSteps=%d must be positive", warmupSteps))
	}
	return &LinearWarmup{Opt: opt, WarmupSteps: warmupSteps, baseLR: opt.GetLR()}
}

func (s *LinearWarmup) Step() {
	s.epoch++
	frac := float32(s.epoch) / float32(s.WarmupSteps)
	if frac > 1 {
		frac = 1
	}
	s.Opt.SetLR(s.baseLR * frac)
}

func (s *LinearWarmup) GetLR() float32 {
	return s.Opt.GetLR()
}
