package gotorch

import (
	"math"
	"math/rand"
	"sync"
	"time"
)

// Central RNG for stochastic ops (Dropout) and weight initialization.
// Guarded by mutex so parallel backends stay race-free. Tests can pin it
// with SeedRNG for deterministic behavior.
var (
	rngMu     sync.Mutex
	globalRNG = rand.New(rand.NewSource(time.Now().UnixNano()))
)

// SeedRNG pins the framework RNG (Dropout masks, initializers).
func SeedRNG(seed int64) {
	rngMu.Lock()
	defer rngMu.Unlock()
	globalRNG = rand.New(rand.NewSource(seed))
}

// randFloat64 draws one uniform [0,1) under lock.
func randFloat64() float64 {
	rngMu.Lock()
	defer rngMu.Unlock()
	return globalRNG.Float64()
}

// randNorm draws one standard normal via Box-Muller under lock.
func randNorm() float64 {
	rngMu.Lock()
	defer rngMu.Unlock()
	u1 := globalRNG.Float64()
	u2 := globalRNG.Float64()
	if u1 < 1e-12 {
		u1 = 1e-12
	}
	return math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
}

// XavierUniform returns fan-scaled uniform initial weights.
func XavierUniform(fanIn, fanOut int) []float32 {
	limit := math.Sqrt(6.0 / float64(fanIn+fanOut))
	rngMu.Lock()
	defer rngMu.Unlock()
	out := make([]float32, fanIn*fanOut)
	for i := range out {
		out[i] = float32((globalRNG.Float64()*2 - 1) * limit)
	}
	return out
}

// KaimingUniform returns He-scaled uniform weights for ReLU-family layers.
func KaimingUniform(fanIn, fanOut int) []float32 {
	limit := math.Sqrt(6.0 / float64(fanIn))
	rngMu.Lock()
	defer rngMu.Unlock()
	out := make([]float32, fanIn*fanOut)
	for i := range out {
		out[i] = float32((globalRNG.Float64()*2 - 1) * limit)
	}
	return out
}

// RandNorm returns standard-normal weights scaled by std.
func RandNorm(size int, std float32) []float32 {
	out := make([]float32, size)
	for i := range out {
		out[i] = float32(randNorm()) * std
	}
	return out
}
