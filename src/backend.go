package gotorch

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

const (
	matMulBlockK = 64
	matMulBlockN = 64
)

type TensorStorage interface {
	Data() []float32
}

type Backend interface {
	Name() string
	NewStorage(data []float32, size int) TensorStorage
	ZeroStorage(size int) TensorStorage
	CopyToHost(s TensorStorage) []float32
	CopyToDevice(data []float32) TensorStorage
	Transpose(a TensorStorage, rows, cols int) TensorStorage
	MatMulForward(a, b TensorStorage, m, k, n int) TensorStorage
	MatMulBackward(a, b, gradOut TensorStorage, m, k, n int, needGradA, needGradB bool) (TensorStorage, TensorStorage)
	ReLUForward(a TensorStorage) TensorStorage
	ReLUBackward(input, gradOut TensorStorage) TensorStorage
	SoftmaxForward(a TensorStorage, shape []int, dim int) TensorStorage
	SoftmaxBackward(input, gradOut TensorStorage, shape []int, dim int) TensorStorage
	LogSoftmaxForward(a TensorStorage, shape []int, dim int) TensorStorage
	LogSoftmaxBackward(input, gradOut TensorStorage, shape []int, dim int) TensorStorage
	SumReduce(a TensorStorage, shape []int, dim int, keepDim bool) TensorStorage
	MeanReduce(a TensorStorage, shape []int, dim int, keepDim bool) TensorStorage
	TanhForward(a TensorStorage) TensorStorage
	TanhBackward(input, gradOut TensorStorage) TensorStorage
	SigmoidForward(a TensorStorage) TensorStorage
	SigmoidBackward(input, gradOut TensorStorage) TensorStorage
	GeluForward(a TensorStorage) TensorStorage
	GeluBackward(input, gradOut TensorStorage) TensorStorage
	SiluForward(a TensorStorage) TensorStorage
	SiluBackward(input, gradOut TensorStorage) TensorStorage
	LeakyReLUForward(a TensorStorage, negativeSlope float32) TensorStorage
	LeakyReLUBackward(input, gradOut TensorStorage, negativeSlope float32) TensorStorage
	AddForward(a, b TensorStorage, aShape, bShape []int) TensorStorage
	SubForward(a, b TensorStorage, aShape, bShape []int) TensorStorage
	MulForward(a, b TensorStorage, aShape, bShape []int) TensorStorage
	DivForward(a, b TensorStorage, aShape, bShape []int) TensorStorage
	ScaleForward(a TensorStorage, scalar float32) TensorStorage
	ScaleBackward(gradOut TensorStorage, scalar float32) TensorStorage
	PowForward(a TensorStorage, exponent float32) TensorStorage
	PowBackward(input, gradOut TensorStorage, exponent float32) TensorStorage
	SqrtForward(a TensorStorage) TensorStorage
	SqrtBackward(input, gradOut TensorStorage) TensorStorage
	ExpForward(a TensorStorage) TensorStorage
	ExpBackward(input, gradOut TensorStorage) TensorStorage
	LogForward(a TensorStorage) TensorStorage
	LogBackward(input, gradOut TensorStorage) TensorStorage
	PermuteForward(a TensorStorage, shape, axes []int) TensorStorage
	PermuteBackward(gradOut TensorStorage, shape, axes []int) TensorStorage
	BatchedMatMulForward(a, b TensorStorage, aShape, bShape []int) TensorStorage
	BatchedMatMulBackward(a, b, gradOut TensorStorage, aShape, bShape []int, needGradA, needGradB bool) (TensorStorage, TensorStorage)
	EmbedForward(weights, indices TensorStorage, batch, dim int) TensorStorage
	EmbedBackward(weights, indices, gradOut TensorStorage, batch, dim int) TensorStorage
	AddInPlace(dst TensorStorage, src TensorStorage)
	ZeroBuffer(s TensorStorage)
	AdamStep(param, grad, m, v TensorStorage, lr, beta1, beta2, eps float32, step int)
	SGDStep(param, grad TensorStorage, lr float32)
	SGDMomentumStep(param, grad, velocity TensorStorage, lr, momentum float32)
}

type sliceStorage struct {
	data []float32
}

func (s *sliceStorage) Data() []float32 {
	return s.data
}

type NativeBackend struct{}

func (b *NativeBackend) Name() string {
	return "cpu"
}

func (b *NativeBackend) NewStorage(data []float32, size int) TensorStorage {
	if data == nil {
		data = make([]float32, size)
	}
	return &sliceStorage{data: data}
}

func (b *NativeBackend) ZeroStorage(size int) TensorStorage {
	return &sliceStorage{data: make([]float32, size)}
}

func (b *NativeBackend) CopyToHost(s TensorStorage) []float32 {
	if s == nil {
		return nil
	}
	return s.Data()
}

func (b *NativeBackend) CopyToDevice(data []float32) TensorStorage {
	if data == nil {
		return &sliceStorage{data: nil}
	}
	return &sliceStorage{data: data}
}

func (b *NativeBackend) Transpose(a TensorStorage, rows, cols int) TensorStorage {
	data := a.Data()
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			out[c*rows+r] = data[r*cols+c]
		}
	}
	return &sliceStorage{data: out}
}

func (cpu *NativeBackend) MatMulForward(aStorage, bStorage TensorStorage, m, k, n int) TensorStorage {
	aData := aStorage.Data()
	bT := cpu.Transpose(bStorage, k, n).Data()
	out := make([]float32, m*n)

	parallelFor(m, func(start, end int) {
		for i := start; i < end; i++ {
			aRow := aData[i*k : (i+1)*k]
			outRow := out[i*n : (i+1)*n]

			for jBase := 0; jBase < n; jBase += matMulBlockN {
				jEnd := minInt(jBase+matMulBlockN, n)
				for kBase := 0; kBase < k; kBase += matMulBlockK {
					kEnd := minInt(kBase+matMulBlockK, k)
					for j := jBase; j < jEnd; j++ {
						bRow := bT[j*k : (j+1)*k]
						sum := outRow[j]

						x := kBase
						for ; x <= kEnd-4; x += 4 {
							sum += aRow[x] * bRow[x]
							sum += aRow[x+1] * bRow[x+1]
							sum += aRow[x+2] * bRow[x+2]
							sum += aRow[x+3] * bRow[x+3]
						}
						for ; x < kEnd; x++ {
							sum += aRow[x] * bRow[x]
						}

						outRow[j] = sum
					}
				}
			}
		}
	})

	return &sliceStorage{data: out}
}

func (cpu *NativeBackend) MatMulBackward(aStorage, bStorage, gradOut TensorStorage, m, k, n int, needGradA, needGradB bool) (TensorStorage, TensorStorage) {
	bData := bStorage.Data()
	gradOutData := gradOut.Data()

	var gradA TensorStorage
	var gradB TensorStorage

	if needGradA {
		gradAData := make([]float32, m*k)

		parallelFor(m, func(start, end int) {
			for i := start; i < end; i++ {
				gradARow := gradAData[i*k : (i+1)*k]
				gradOutRow := gradOutData[i*n : (i+1)*n]

				for kBase := 0; kBase < k; kBase += matMulBlockK {
					kEnd := minInt(kBase+matMulBlockK, k)
					for jBase := 0; jBase < n; jBase += matMulBlockN {
						jEnd := minInt(jBase+matMulBlockN, n)
						for x := kBase; x < kEnd; x++ {
							bRow := bData[x*n : (x+1)*n]
							sum := gradARow[x]

							j := jBase
							for ; j <= jEnd-4; j += 4 {
								sum += gradOutRow[j] * bRow[j]
								sum += gradOutRow[j+1] * bRow[j+1]
								sum += gradOutRow[j+2] * bRow[j+2]
								sum += gradOutRow[j+3] * bRow[j+3]
							}
							for ; j < jEnd; j++ {
								sum += gradOutRow[j] * bRow[j]
							}

							gradARow[x] = sum
						}
					}
				}
			}
		})

		gradA = &sliceStorage{data: gradAData}
	}

	if needGradB {
		gradBData := make([]float32, k*n)

		aT := cpu.Transpose(aStorage, m, k).Data()
		gradOutT := cpu.Transpose(gradOut, m, n).Data()

		parallelFor(k, func(start, end int) {
			for x := start; x < end; x++ {
				aCol := aT[x*m : (x+1)*m]
				gradBRow := gradBData[x*n : (x+1)*n]

				for jBase := 0; jBase < n; jBase += matMulBlockN {
					jEnd := minInt(jBase+matMulBlockN, n)
					for j := jBase; j < jEnd; j++ {
						gradOutCol := gradOutT[j*m : (j+1)*m]
						var sum float32

						i := 0
						for ; i <= m-4; i += 4 {
							sum += aCol[i] * gradOutCol[i]
							sum += aCol[i+1] * gradOutCol[i+1]
							sum += aCol[i+2] * gradOutCol[i+2]
							sum += aCol[i+3] * gradOutCol[i+3]
						}
						for ; i < m; i++ {
							sum += aCol[i] * gradOutCol[i]
						}

						gradBRow[j] = sum
					}
				}
			}
		})

		gradB = &sliceStorage{data: gradBData}
	}

	return gradA, gradB
}

func (b *NativeBackend) ReLUForward(a TensorStorage) TensorStorage {
	aData := a.Data()
	out := make([]float32, len(aData))
	for i, v := range aData {
		if v > 0 {
			out[i] = v
		}
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) ReLUBackward(input, gradOut TensorStorage) TensorStorage {
	inputData := input.Data()
	gradOutData := gradOut.Data()
	out := make([]float32, len(inputData))
	for i, v := range inputData {
		if v > 0 {
			out[i] = gradOutData[i]
		}
	}
	return &sliceStorage{data: out}
}

// normalizeDim resolves negative dims (-1 == last) and validates bounds.
func normalizeDim(dim, rank int) int {
	if dim < 0 {
		dim += rank
	}
	if dim < 0 || dim >= rank {
		panic(fmt.Sprintf("dimension out of range: dim=%d for rank-%d tensor", dim, rank))
	}
	return dim
}

// reducePlan views a tensor as outer*inner independent rows of length n
// along dim, where elements in a row are spaced inner apart.
func reducePlan(shape []int, dim int) (outer, n, inner int) {
	dim = normalizeDim(dim, len(shape))
	outer, n, inner = 1, shape[dim], 1
	for i := 0; i < dim; i++ {
		outer *= shape[i]
	}
	for i := dim + 1; i < len(shape); i++ {
		inner *= shape[i]
	}
	return outer, n, inner
}

func (b *NativeBackend) SoftmaxForward(a TensorStorage, shape []int, dim int) TensorStorage {
	data := a.Data()
	if len(data) != shapeSize(shape) {
		panic(fmt.Sprintf("softmax forward size mismatch: got %d elements for shape %v", len(data), shape))
	}
	outer, n, inner := reducePlan(shape, dim)
	out := make([]float32, len(data))

	parallelFor(outer*inner, func(start, end int) {
		for row := start; row < end; row++ {
			o := row / inner
			i := row % inner
			base := o*n*inner + i

			maxVal := data[base]
			for j := 1; j < n; j++ {
				if v := data[base+j*inner]; v > maxVal {
					maxVal = v
				}
			}
			var sum float32
			for j := 0; j < n; j++ {
				e := float32(math.Exp(float64(data[base+j*inner] - maxVal)))
				out[base+j*inner] = e
				sum += e
			}
			inv := 1 / sum
			for j := 0; j < n; j++ {
				out[base+j*inner] *= inv
			}
		}
	})
	return &sliceStorage{data: out}
}

func (b *NativeBackend) SoftmaxBackward(input, gradOut TensorStorage, shape []int, dim int) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	if len(inData) != shapeSize(shape) || len(gData) != len(inData) {
		panic(fmt.Sprintf("softmax backward size mismatch: input=%d grad=%d shape=%v", len(inData), len(gData), shape))
	}
	outer, n, inner := reducePlan(shape, dim)
	probs := b.SoftmaxForward(input, shape, dim).Data()
	out := make([]float32, len(inData))

	parallelFor(outer*inner, func(start, end int) {
		for row := start; row < end; row++ {
			o := row / inner
			i := row % inner
			base := o*n*inner + i

			var dot float32
			for j := 0; j < n; j++ {
				dot += gData[base+j*inner] * probs[base+j*inner]
			}
			for j := 0; j < n; j++ {
				idx := base + j*inner
				out[idx] = probs[idx] * (gData[idx] - dot)
			}
		}
	})
	return &sliceStorage{data: out}
}

func (b *NativeBackend) LogSoftmaxForward(a TensorStorage, shape []int, dim int) TensorStorage {
	data := a.Data()
	if len(data) != shapeSize(shape) {
		panic(fmt.Sprintf("logsoftmax forward size mismatch: got %d elements for shape %v", len(data), shape))
	}
	outer, n, inner := reducePlan(shape, dim)
	out := make([]float32, len(data))

	parallelFor(outer*inner, func(start, end int) {
		for row := start; row < end; row++ {
			o := row / inner
			i := row % inner
			base := o*n*inner + i

			maxVal := data[base]
			for j := 1; j < n; j++ {
				if v := data[base+j*inner]; v > maxVal {
					maxVal = v
				}
			}
			var sum float32
			for j := 0; j < n; j++ {
				sum += float32(math.Exp(float64(data[base+j*inner] - maxVal)))
			}
			logSum := float32(math.Log(float64(sum)))
			for j := 0; j < n; j++ {
				out[base+j*inner] = (data[base+j*inner] - maxVal) - logSum
			}
		}
	})
	return &sliceStorage{data: out}
}

func (b *NativeBackend) LogSoftmaxBackward(input, gradOut TensorStorage, shape []int, dim int) TensorStorage {
	gData := gradOut.Data()
	if len(gData) != shapeSize(shape) {
		panic(fmt.Sprintf("logsoftmax backward size mismatch: got %d elements for shape %v", len(gData), shape))
	}
	outer, n, inner := reducePlan(shape, dim)
	logProbs := b.LogSoftmaxForward(input, shape, dim).Data()
	out := make([]float32, len(gData))

	parallelFor(outer*inner, func(start, end int) {
		for row := start; row < end; row++ {
			o := row / inner
			i := row % inner
			base := o*n*inner + i

			var gradSum float32
			for j := 0; j < n; j++ {
				gradSum += gData[base+j*inner]
			}
			for j := 0; j < n; j++ {
				idx := base + j*inner
				prob := float32(math.Exp(float64(logProbs[idx])))
				out[idx] = gData[idx] - prob*gradSum
			}
		}
	})
	return &sliceStorage{data: out}
}

// reducedShape computes the output shape of reducing dim.
func reducedShape(shape []int, dim int, keepDim bool) []int {
	dim = normalizeDim(dim, len(shape))
	if keepDim {
		out := append([]int(nil), shape...)
		out[dim] = 1
		return out
	}
	out := make([]int, 0, len(shape)-1)
	for i, s := range shape {
		if i != dim {
			out = append(out, s)
		}
	}
	if len(out) == 0 {
		return []int{1}
	}
	return out
}

func (b *NativeBackend) SumReduce(a TensorStorage, shape []int, dim int, keepDim bool) TensorStorage {
	data := a.Data()
	if len(data) != shapeSize(shape) {
		panic(fmt.Sprintf("sum size mismatch: got %d elements for shape %v", len(data), shape))
	}
	outer, n, inner := reducePlan(shape, dim)
	out := make([]float32, outer*inner)

	parallelFor(outer*inner, func(start, end int) {
		for row := start; row < end; row++ {
			o := row / inner
			i := row % inner
			base := o*n*inner + i
			var sum float32
			for j := 0; j < n; j++ {
				sum += data[base+j*inner]
			}
			out[row] = sum
		}
	})
	return &sliceStorage{data: out}
}

func (b *NativeBackend) MeanReduce(a TensorStorage, shape []int, dim int, keepDim bool) TensorStorage {
	out := b.SumReduce(a, shape, dim, keepDim)
	_, n, _ := reducePlan(shape, dim)
	inv := 1 / float32(n)
	for i, v := range out.Data() {
		out.Data()[i] = v * inv
	}
	return out
}

func (b *NativeBackend) TanhForward(a TensorStorage) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = float32(math.Tanh(float64(v)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) TanhBackward(input, gradOut TensorStorage) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		t := float32(math.Tanh(float64(v)))
		out[i] = gData[i] * (1 - t*t)
	}
	return &sliceStorage{data: out}
}

func sigmoid32(x float32) float32 {
	return float32(1 / (1 + math.Exp(float64(-x))))
}

func (b *NativeBackend) SigmoidForward(a TensorStorage) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = sigmoid32(v)
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) SigmoidBackward(input, gradOut TensorStorage) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		s := sigmoid32(v)
		out[i] = gData[i] * s * (1 - s)
	}
	return &sliceStorage{data: out}
}

// geluApprox implements GELU with the tanh approximation (BERT-style).
func geluApprox(x float32) float32 {
	const c = 0.7978845608028654 // sqrt(2/pi)
	x3 := x * x * x
	return 0.5 * x * (1 + float32(math.Tanh(float64(c*(x+0.044715*x3)))))
}

func geluGrad(x float32) float32 {
	const c = 0.7978845608028654
	x2 := x * x
	u := c * (x + 0.044715*x2*x)
	t := float32(math.Tanh(float64(u)))
	sech2 := 1 - t*t
	du := c * (1 + 3*0.044715*x2)
	return 0.5*(1+t) + 0.5*x*sech2*du
}

func (b *NativeBackend) GeluForward(a TensorStorage) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = geluApprox(v)
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) GeluBackward(input, gradOut TensorStorage) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		out[i] = gData[i] * geluGrad(v)
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) SiluForward(a TensorStorage) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = v * sigmoid32(v)
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) SiluBackward(input, gradOut TensorStorage) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		s := sigmoid32(v)
		out[i] = gData[i] * s * (1 + v*(1-s))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) LeakyReLUForward(a TensorStorage, negativeSlope float32) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		if v > 0 {
			out[i] = v
		} else {
			out[i] = negativeSlope * v
		}
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) LeakyReLUBackward(input, gradOut TensorStorage, negativeSlope float32) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		if v > 0 {
			out[i] = gData[i]
		} else {
			out[i] = gData[i] * negativeSlope
		}
	}
	return &sliceStorage{data: out}
}

// broadcastShapes applies NumPy right-aligned broadcasting rules.
// A 0-d shape ([]) is a universal scalar. Size-1 dims stretch.
func broadcastShapes(a, b []int) []int {
	ra, rb := len(a), len(b)
	r := ra
	if rb > r {
		r = rb
	}
	out := make([]int, r)
	for i := 0; i < r; i++ {
		da, db := 1, 1
		if i < ra {
			da = a[ra-1-i]
		}
		if i < rb {
			db = b[rb-1-i]
		}
		if da != db && da != 1 && db != 1 {
			panic(fmt.Sprintf("broadcast shape mismatch: %v vs %v (dim %d: %d vs %d)", a, b, r-1-i, da, db))
		}
		if da > db {
			out[r-1-i] = da
		} else {
			out[r-1-i] = db
		}
	}
	return out
}

// broadcastStrides returns row-major strides for inShape aligned to outRank,
// with stride 0 on stretched dims (and missing leading dims).
func broadcastStrides(inShape []int, outRank int) []int {
	strides := make([]int, outRank)
	stride := 1
	for i := outRank - 1; i >= 0; i-- {
		inDim := i - (outRank - len(inShape))
		var dim int
		if inDim < 0 {
			dim = 1
		} else {
			dim = inShape[inDim]
		}
		if dim == 1 {
			strides[i] = 0
		} else {
			strides[i] = stride
			stride *= dim
		}
	}
	return strides
}

// outStrides returns dense row-major strides for a shape.
func outStrides(shape []int) []int {
	strides := make([]int, len(shape))
	stride := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// elementwiseBinary applies fn with NumPy broadcasting over flat storages.
func elementwiseBinary(aData []float32, aShape []int, bData []float32, bShape []int, fn func(x, y float32) float32) []float32 {
	outShape := broadcastShapes(aShape, bShape)
	n := shapeSize(outShape)
	if len(aData) != shapeSize(aShape) || len(bData) != shapeSize(bShape) {
		panic(fmt.Sprintf("elementwise size mismatch: a=%d for %v, b=%d for %v", len(aData), aShape, len(bData), bShape))
	}
	aStr := broadcastStrides(aShape, len(outShape))
	bStr := broadcastStrides(bShape, len(outShape))
	oStr := outStrides(outShape)
	out := make([]float32, n)
	parallelFor(n, func(start, end int) {
		for flat := start; flat < end; flat++ {
			rem := flat
			ai, bi := 0, 0
			for d := 0; d < len(outShape); d++ {
				coord := rem / oStr[d]
				rem %= oStr[d]
				ai += coord * aStr[d]
				bi += coord * bStr[d]
			}
			out[flat] = fn(aData[ai], bData[bi])
		}
	})
	return out
}

// reduceToShape sums data (of shape outShape) down to inShape by collapsing
// stretched dims and dropped leading dims. Used for broadcast backward.
func reduceToShape(data []float32, outShape, inShape []int) []float32 {
	if len(data) != shapeSize(outShape) {
		panic(fmt.Sprintf("reduce size mismatch: got %d for shape %v", len(data), outShape))
	}
	n := shapeSize(inShape)
	out := make([]float32, n)
	iStr := broadcastStrides(inShape, len(outShape))
	oStr := outStrides(outShape)
	for flat := range data {
		rem := flat
		idx := 0
		for d := 0; d < len(outShape); d++ {
			coord := rem / oStr[d]
			rem %= oStr[d]
			idx += coord * iStr[d]
		}
		out[idx] += data[flat]
	}
	return out
}

func (b *NativeBackend) AddForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	return &sliceStorage{data: elementwiseBinary(a.Data(), aShape, b2.Data(), bShape, func(x, y float32) float32 { return x + y })}
}

func (b *NativeBackend) SubForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	return &sliceStorage{data: elementwiseBinary(a.Data(), aShape, b2.Data(), bShape, func(x, y float32) float32 { return x - y })}
}

func (b *NativeBackend) MulForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	return &sliceStorage{data: elementwiseBinary(a.Data(), aShape, b2.Data(), bShape, func(x, y float32) float32 { return x * y })}
}

func (b *NativeBackend) DivForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	return &sliceStorage{data: elementwiseBinary(a.Data(), aShape, b2.Data(), bShape, func(x, y float32) float32 { return x / y })}
}

func (b *NativeBackend) ScaleForward(a TensorStorage, scalar float32) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = v * scalar
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) ScaleBackward(gradOut TensorStorage, scalar float32) TensorStorage {
	return b.ScaleForward(gradOut, scalar)
}

func (b *NativeBackend) PowForward(a TensorStorage, exponent float32) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = float32(math.Pow(float64(v), float64(exponent)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) PowBackward(input, gradOut TensorStorage, exponent float32) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		out[i] = gData[i] * exponent * float32(math.Pow(float64(v), float64(exponent-1)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) SqrtForward(a TensorStorage) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = float32(math.Sqrt(float64(v)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) SqrtBackward(input, gradOut TensorStorage) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		out[i] = gData[i] * 0.5 / float32(math.Sqrt(float64(v)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) ExpForward(a TensorStorage) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = float32(math.Exp(float64(v)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) ExpBackward(input, gradOut TensorStorage) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		out[i] = gData[i] * float32(math.Exp(float64(v)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) LogForward(a TensorStorage) TensorStorage {
	data := a.Data()
	out := make([]float32, len(data))
	for i, v := range data {
		out[i] = float32(math.Log(float64(v)))
	}
	return &sliceStorage{data: out}
}

func (b *NativeBackend) LogBackward(input, gradOut TensorStorage) TensorStorage {
	inData := input.Data()
	gData := gradOut.Data()
	out := make([]float32, len(inData))
	for i, v := range inData {
		out[i] = gData[i] / v
	}
	return &sliceStorage{data: out}
}

// validateAxes checks a permutation of [0, rank).
func validateAxes(axes []int, rank int) []int {
	if len(axes) != rank {
		panic(fmt.Sprintf("permute axes %v do not match rank %d", axes, rank))
	}
	seen := make([]bool, rank)
	out := make([]int, rank)
	for i, ax := range axes {
		if ax < 0 {
			ax += rank
		}
		if ax < 0 || ax >= rank || seen[ax] {
			panic(fmt.Sprintf("invalid permute axes %v for rank %d", axes, rank))
		}
		seen[ax] = true
		out[i] = ax
	}
	return out
}

func permuteShape(shape, axes []int) []int {
	out := make([]int, len(shape))
	for i, ax := range axes {
		out[i] = shape[ax]
	}
	return out
}

func (b *NativeBackend) PermuteForward(a TensorStorage, shape, axes []int) TensorStorage {
	ax := validateAxes(axes, len(shape))
	data := a.Data()
	if len(data) != shapeSize(shape) {
		panic(fmt.Sprintf("permute size mismatch: got %d for shape %v", len(data), shape))
	}
	outShape := permuteShape(shape, ax)
	n := shapeSize(shape)
	iStr := outStrides(shape)
	oStr := outStrides(outShape)
	out := make([]float32, n)
	parallelFor(n, func(start, end int) {
		coord := make([]int, len(shape))
		for flat := start; flat < end; flat++ {
			rem := flat
			for d := 0; d < len(outShape); d++ {
				coord[d] = rem / oStr[d]
				rem %= oStr[d]
			}
			src := 0
			for d := 0; d < len(shape); d++ {
				src += coord[d] * iStr[ax[d]]
			}
			out[flat] = data[src]
		}
	})
	return &sliceStorage{data: out}
}

func (b *NativeBackend) PermuteBackward(gradOut TensorStorage, shape, axes []int) TensorStorage {
	ax := validateAxes(axes, len(shape))
	inv := make([]int, len(ax))
	for i, v := range ax {
		inv[v] = i
	}
	return b.PermuteForward(gradOut, permuteShape(shape, ax), inv)
}

// BatchedMatMulForward computes broadcast-batch [..., M, K] x [..., K, N].
func (b *NativeBackend) BatchedMatMulForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	aData := a.Data()
	bData := b2.Data()
	ar, br := len(aShape), len(bShape)
	m, kk := aShape[ar-2], aShape[ar-1]
	kk2, n := bShape[br-2], bShape[br-1]
	if kk != kk2 {
		panic(fmt.Sprintf("batched matmul inner mismatch: %v vs %v", aShape, bShape))
	}
	aB := append([]int(nil), aShape[:ar-2]...)
	bB := append([]int(nil), bShape[:br-2]...)
	batchShape := broadcastShapes(aB, bB)
	batches := shapeSize(batchShape)
	aStr := broadcastStrides(aB, len(batchShape))
	bStr := broadcastStrides(bB, len(batchShape))
	oStr := outStrides(batchShape)
	bSize := kk * n
	out := make([]float32, batches*m*n)

	parallelFor(batches*m, func(start, end int) {
		for flat := start; flat < end; flat++ {
			bi := flat / m
			row := flat % m
			rem := bi
			ai, bj := 0, 0
			for d := 0; d < len(batchShape); d++ {
				coord := rem / oStr[d]
				rem %= oStr[d]
				ai += coord * aStr[d]
				bj += coord * bStr[d]
			}
			aBase := (ai*m + row) * kk
			bBase := bj * bSize
			oBase := (bi*m + row) * n
			for j := 0; j < n; j++ {
				var sum float32
				x := 0
				for ; x <= kk-4; x += 4 {
					sum += aData[aBase+x] * bData[bBase+x*n+j]
					sum += aData[aBase+x+1] * bData[bBase+(x+1)*n+j]
					sum += aData[aBase+x+2] * bData[bBase+(x+2)*n+j]
					sum += aData[aBase+x+3] * bData[bBase+(x+3)*n+j]
				}
				for ; x < kk; x++ {
					sum += aData[aBase+x] * bData[bBase+x*n+j]
				}
				out[oBase+j] = sum
			}
		}
	})
	return &sliceStorage{data: out}
}

func (b *NativeBackend) BatchedMatMulBackward(a, b2, gradOut TensorStorage, aShape, bShape []int, needGradA, needGradB bool) (TensorStorage, TensorStorage) {
	aData := a.Data()
	bData := b2.Data()
	gData := gradOut.Data()
	ar, br := len(aShape), len(bShape)
	m, kk := aShape[ar-2], aShape[ar-1]
	n := bShape[br-1]
	aB := append([]int(nil), aShape[:ar-2]...)
	bB := append([]int(nil), bShape[:br-2]...)
	batchShape := broadcastShapes(aB, bB)
	batches := shapeSize(batchShape)
	aStr := broadcastStrides(aB, len(batchShape))
	bStr := broadcastStrides(bB, len(batchShape))
	oStr := outStrides(batchShape)

	var gradA, gradB []float32
	if needGradA {
		gradA = make([]float32, shapeSize(aShape))
	}
	if needGradB {
		gradB = make([]float32, shapeSize(bShape))
	}

	// Sum per-batch grads into the input slots. Slots shared under
	// broadcasting accumulate. The loop stays serial to avoid racing
	// on shared slots; the inner dot products dominate cost.
	for bi := 0; bi < batches; bi++ {
		rem := bi
		ai, bj := 0, 0
		for d := 0; d < len(batchShape); d++ {
			coord := rem / oStr[d]
			rem %= oStr[d]
			ai += coord * aStr[d]
			bj += coord * bStr[d]
		}
		gBase := bi * m * n
		if needGradA {
			aBase := ai * m * kk
			for row := 0; row < m; row++ {
				for x := 0; x < kk; x++ {
					var sum float32
					for j := 0; j < n; j++ {
						sum += gData[gBase+row*n+j] * bData[bj*kk*n+x*n+j]
					}
					gradA[aBase+row*kk+x] += sum
				}
			}
		}
		if needGradB {
			bBase := bj * kk * n
			for x := 0; x < kk; x++ {
				for j := 0; j < n; j++ {
					var sum float32
					for row := 0; row < m; row++ {
						sum += aData[ai*m*kk+row*kk+x] * gData[gBase+row*n+j]
					}
					gradB[bBase+x*n+j] += sum
				}
			}
		}
	}

	var gA, gB TensorStorage
	if needGradA {
		gA = &sliceStorage{data: gradA}
	}
	if needGradB {
		gB = &sliceStorage{data: gradB}
	}
	return gA, gB
}

func (b *NativeBackend) EmbedForward(weights, indices TensorStorage, batch, dim int) TensorStorage {
	weightsData := weights.Data()
	indicesData := indices.Data()

	if len(indicesData) < batch {
		panic("indices storage shorter than batch size")
	}

	vocabSize := len(weightsData) / dim
	out := make([]float32, batch*dim)

	for i := 0; i < batch; i++ {
		idxFloat := indicesData[i]
		idx := int(idxFloat)

		if float32(idx) != idxFloat {
			panic(fmt.Sprintf("non-integer index at position %d: %f", i, idxFloat))
		}

		if idx < 0 || idx >= vocabSize {
			panic(fmt.Sprintf("embedding index %d out of range [0, %d)", idx, vocabSize))
		}

		copy(out[i*dim:(i+1)*dim], weightsData[idx*dim:(idx+1)*dim])
	}

	return &sliceStorage{data: out}
}

func (b *NativeBackend) EmbedBackward(weights, indices, gradOut TensorStorage, batch, dim int) TensorStorage {
	weightsData := weights.Data()
	indicesData := indices.Data()
	gradOutData := gradOut.Data()

	if len(indicesData) < batch {
		panic("indices storage shorter than batch size")
	}

	vocabSize := len(weightsData) / dim
	gradWeights := make([]float32, len(weightsData))

	for i := 0; i < batch; i++ {
		idxFloat := indicesData[i]
		idx := int(idxFloat)

		// Check if it's an integer
		if float32(idx) != idxFloat {
			panic(fmt.Sprintf("non-integer index at position %d: %f", i, idxFloat))
		}

		if idx < 0 || idx >= vocabSize {
			panic(fmt.Sprintf("embedding index %d out of range [0, %d)", idx, vocabSize))
		}

		for k := 0; k < dim; k++ {
			gradWeights[idx*dim+k] += gradOutData[i*dim+k]
		}
	}

	return &sliceStorage{data: gradWeights}
}

func (b *NativeBackend) AddInPlace(dst TensorStorage, src TensorStorage) {
	if dst == nil || src == nil {
		return
	}

	dstData := dst.Data()
	srcData := src.Data()
	if len(dstData) != len(srcData) {
		panic("storage size mismatch in AddInPlace")
	}

	for i, v := range srcData {
		dstData[i] += v
	}
}

func (b *NativeBackend) ZeroBuffer(s TensorStorage) {
	if s == nil {
		return
	}
	for i := range s.Data() {
		s.Data()[i] = 0
	}
}

func (b *NativeBackend) AdamStep(param, grad, m, v TensorStorage, lr, beta1, beta2, eps float32, step int) {
	if param == nil || grad == nil || m == nil || v == nil {
		return
	}

	paramData := param.Data()
	gradData := grad.Data()
	mData := m.Data()
	vData := v.Data()

	if len(paramData) != len(gradData) || len(paramData) != len(mData) || len(paramData) != len(vData) {
		panic("storage size mismatch in AdamStep")
	}

	beta1Pow := float32(math.Pow(float64(beta1), float64(step)))
	beta2Pow := float32(math.Pow(float64(beta2), float64(step)))
	oneMinusBeta1Pow := float32(1.0) - beta1Pow
	oneMinusBeta2Pow := float32(1.0) - beta2Pow

	for i := range paramData {
		g := gradData[i]
		if !isFinite32(g) || !isFinite32(paramData[i]) {
			panic("non-finite value in AdamStep")
		}

		mData[i] = beta1*mData[i] + (1-beta1)*g
		vData[i] = beta2*vData[i] + (1-beta2)*g*g

		mHat := mData[i] / oneMinusBeta1Pow
		vHat := vData[i] / oneMinusBeta2Pow
		if !isFinite32(mHat) || !isFinite32(vHat) {
			panic("non-finite moment in AdamStep")
		}

		update := lr * mHat / (float32(math.Sqrt(float64(vHat))) + eps)
		if !isFinite32(update) {
			panic("non-finite update in AdamStep")
		}
		paramData[i] -= update
		if !isFinite32(paramData[i]) {
			panic("non-finite parameter in AdamStep")
		}
	}
}

func isFinite32(v float32) bool {
	return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0)
}

func (b *NativeBackend) SGDStep(param, grad TensorStorage, lr float32) {
	if param == nil || grad == nil {
		return
	}
	paramData := param.Data()
	gradData := grad.Data()
	if len(paramData) != len(gradData) {
		panic("storage size mismatch in SGDStep")
	}
	for i, g := range gradData {
		if !isFinite32(g) || !isFinite32(paramData[i]) {
			panic("non-finite value in SGDStep")
		}
		paramData[i] -= lr * g
	}
}

func (b *NativeBackend) SGDMomentumStep(param, grad, velocity TensorStorage, lr, momentum float32) {
	if param == nil || grad == nil || velocity == nil {
		return
	}
	paramData := param.Data()
	gradData := grad.Data()
	velData := velocity.Data()
	if len(paramData) != len(gradData) || len(paramData) != len(velData) {
		panic("storage size mismatch in SGDMomentumStep")
	}
	for i, g := range gradData {
		if !isFinite32(g) || !isFinite32(paramData[i]) || !isFinite32(velData[i]) {
			panic("non-finite value in SGDMomentumStep")
		}
		velData[i] = momentum*velData[i] + g
		paramData[i] -= lr * velData[i]
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func parallelFor(total int, fn func(start, end int)) {
	if total <= 0 {
		return
	}

	if total < 32 {
		fn(0, total)
		return
	}

	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}
	if workers > total {
		workers = total
	}

	chunkSize := (total + workers - 1) / workers

	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		start := worker * chunkSize
		if start >= total {
			break
		}
		end := minInt(start+chunkSize, total)

		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			fn(s, e)
		}(start, end)
	}

	wg.Wait()
}

var defaultBackend Backend = &NativeBackend{}

func DefaultBackend() Backend {
	return defaultBackend
}

func SetDefaultBackend(backend Backend) {
	if backend == nil {
		panic("backend cannot be nil")
	}
	defaultBackend = backend
}

func resolveBackend(tensors ...*Tensor) Backend {
	for _, t := range tensors {
		if t != nil && t.Backend != nil {
			return t.Backend
		}
	}
	return DefaultBackend()
}
