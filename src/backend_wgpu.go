//go:build wgpu

package gotorch

import (
	"context"
	"embed"
	"fmt"
	"math"
	"os"
	"sync"
	"time"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	_ "github.com/gogpu/wgpu/hal/allbackends"
)

//go:embed shaders/*.wgsl
var shaderFS embed.FS

// WebGPUStorage implements TensorStorage for GPU-resident data.
type WebGPUStorage struct {
	buffer   *wgpu.Buffer
	staging  *wgpu.Buffer
	size     int
	hostData []float32
	dirty    bool
	device   *wgpu.Device
	queue    *wgpu.Queue
}

func (s *WebGPUStorage) Data() []float32 {
	if s.dirty {
		s.syncToHost()
	}
	return s.hostData
}

func (s *WebGPUStorage) Release() {
	if s.buffer != nil {
		s.buffer.Release()
		s.buffer = nil
	}
	if s.staging != nil {
		s.staging.Release()
		s.staging = nil
	}
}

func (s *WebGPUStorage) syncToHost() {
	if s.buffer == nil || s.size == 0 {
		s.dirty = false
		return
	}

	byteSize := uint64(s.size * 4)

	if s.staging == nil {
		var err error
		s.staging, err = s.device.CreateBuffer(&wgpu.BufferDescriptor{
			Label: "readback_staging",
			Size:  byteSize,
			Usage: wgpu.BufferUsageCopyDst | wgpu.BufferUsageMapRead,
		})
		if err != nil {
			panic(fmt.Sprintf("wgpu: failed to create staging buffer: %v", err))
		}
	}

	encoder, err := s.device.CreateCommandEncoder(nil)
	if err != nil {
		panic(fmt.Sprintf("wgpu: failed to create command encoder: %v", err))
	}
	encoder.CopyBufferToBuffer(s.buffer, 0, s.staging, 0, byteSize)
	cmd, err := encoder.Finish()
	if err != nil {
		panic(fmt.Sprintf("wgpu: encoder.Finish: %v", err))
	}
	defer cmd.Release()

	if _, err := s.queue.Submit(cmd); err != nil {
		panic(fmt.Sprintf("wgpu: queue.Submit: %v", err))
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := s.staging.Map(ctx, wgpu.MapModeRead, 0, byteSize); err != nil {
		panic(fmt.Sprintf("wgpu: map readback buffer: %v", err))
	}

	rng, err := s.staging.MappedRange(0, byteSize)
	if err != nil {
		_ = s.staging.Unmap()
		panic(fmt.Sprintf("wgpu: MappedRange failed: %v", err))
	}

	raw := rng.Bytes()
	src := unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), s.size)
	copy(s.hostData, src)
	rng.Release()

	if err := s.staging.Unmap(); err != nil {
		panic(fmt.Sprintf("wgpu: Unmap failed: %v", err))
	}
	s.dirty = false
}

type pipelineBundle struct {
	pipeline *wgpu.ComputePipeline
	bgLayout *wgpu.BindGroupLayout
}

// WebGPUBackend implements Backend using WebGPU compute shaders.
type WebGPUBackend struct {
	device    *wgpu.Device
	queue     *wgpu.Queue
	pipelines map[string]*pipelineBundle
	mu        sync.Mutex
}

// NewWebGPUBackend creates a backend with an existing compute-capable device.
func NewWebGPUBackend(device *wgpu.Device) *WebGPUBackend {
	return &WebGPUBackend{
		device:    device,
		queue:     device.Queue(),
		pipelines: make(map[string]*pipelineBundle),
	}
}

// NewWebGPUBackendAuto automatically creates an instance, adapter, and device.
func NewWebGPUBackendAuto() (Backend, error) {
	backends := wgpu.BackendsAll
	if s := os.Getenv("GOGPU_GRAPHICS_API"); s != "" {
		switch s {
		case "dx12", "d3d12":
			backends = wgpu.BackendsDX12
		case "vulkan", "vk":
			backends = wgpu.BackendsVulkan
		case "metal":
			backends = wgpu.BackendsMetal
		case "gl", "gles":
			backends = wgpu.BackendsGL
		}
	}

	instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{
		Backends: backends,
	})
	if err != nil {
		return nil, fmt.Errorf("wgpu: CreateInstance: %w", err)
	}

	adapter, err := instance.RequestAdapter(nil)
	if err != nil {
		instance.Release()
		return nil, fmt.Errorf("wgpu: RequestAdapter: %w", err)
	}

	if !adapter.DownlevelCapabilities().Flags.Contains(gputypes.DownlevelFlagsComputeShaders) {
		adapter.Release()
		instance.Release()
		return nil, fmt.Errorf("wgpu: selected adapter does not support compute shaders")
	}

	device, err := adapter.RequestDevice(nil)
	if err != nil {
		adapter.Release()
		instance.Release()
		return nil, fmt.Errorf("wgpu: RequestDevice: %w", err)
	}

	return NewWebGPUBackend(device), nil
}

func (b *WebGPUBackend) Name() string { return "wgpu" }

func (b *WebGPUBackend) NewStorage(data []float32, size int) TensorStorage {
	if size == 0 {
		return &WebGPUStorage{size: 0, hostData: nil, device: b.device, queue: b.queue}
	}

	hostData := make([]float32, size)
	if data != nil {
		copy(hostData, data)
	}

	buf := b.createBufferWithData(hostData)
	staging := b.createStagingBuffer(size)
	return &WebGPUStorage{
		buffer:   buf,
		staging:  staging,
		size:     size,
		hostData: hostData,
		dirty:    false,
		device:   b.device,
		queue:    b.queue,
	}
}

func (b *WebGPUBackend) ZeroStorage(size int) TensorStorage {
	if size == 0 {
		return &WebGPUStorage{size: 0, hostData: nil, device: b.device, queue: b.queue}
	}

	hostData := make([]float32, size)
	buf := b.createBufferWithData(hostData)
	staging := b.createStagingBuffer(size)
	return &WebGPUStorage{
		buffer:   buf,
		staging:  staging,
		size:     size,
		hostData: hostData,
		dirty:    false,
		device:   b.device,
		queue:    b.queue,
	}
}

func (b *WebGPUBackend) CopyToHost(s TensorStorage) []float32 {
	if s == nil {
		return nil
	}
	return s.Data()
}

func (b *WebGPUBackend) CopyToDevice(data []float32) TensorStorage {
	if data == nil {
		return &WebGPUStorage{size: 0, hostData: nil, device: b.device, queue: b.queue}
	}
	return b.NewStorage(data, len(data))
}

func (b *WebGPUBackend) createBufferWithData(data []float32) *wgpu.Buffer {
	byteSize := uint64(len(data) * 4)
	if byteSize == 0 {
		byteSize = 4
	}
	buf, err := b.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "storage",
		Size:  byteSize,
		Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc | wgpu.BufferUsageCopyDst,
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateBuffer: %v", err))
	}
	if len(data) > 0 {
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)
		if err := b.queue.WriteBuffer(buf, 0, raw); err != nil {
			panic(fmt.Sprintf("wgpu: WriteBuffer: %v", err))
		}
	}
	return buf
}

func (b *WebGPUBackend) createOutputBuffer(size int) *wgpu.Buffer {
	byteSize := uint64(size * 4)
	if byteSize == 0 {
		byteSize = 4
	}
	buf, err := b.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "output",
		Size:  byteSize,
		Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc | wgpu.BufferUsageCopyDst,
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateBuffer(output): %v", err))
	}
	return buf
}

func (b *WebGPUBackend) createStagingBuffer(size int) *wgpu.Buffer {
	byteSize := uint64(size * 4)
	if byteSize == 0 {
		byteSize = 4
	}
	buf, err := b.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "staging",
		Size:  byteSize,
		Usage: wgpu.BufferUsageCopyDst | wgpu.BufferUsageMapRead,
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateBuffer(staging): %v", err))
	}
	return buf
}

func (b *WebGPUBackend) createUniformBuffer(data []byte) *wgpu.Buffer {
	alignedSize := (len(data) + 15) & ^15
	if alignedSize < 16 {
		alignedSize = 16
	}
	padded := make([]byte, alignedSize)
	copy(padded, data)

	buf, err := b.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "uniform",
		Size:  uint64(alignedSize),
		Usage: wgpu.BufferUsageUniform | wgpu.BufferUsageCopyDst,
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateBuffer(uniform): %v", err))
	}

	if err := b.queue.WriteBuffer(buf, 0, padded); err != nil {
		panic(fmt.Sprintf("wgpu: WriteBuffer(uniform): %v", err))
	}
	return buf
}

func (b *WebGPUBackend) gpuStorage(s TensorStorage) *WebGPUStorage {
	ws, ok := s.(*WebGPUStorage)
	if !ok {
		panic("wgpu backend: expected WebGPUStorage")
	}
	return ws
}

func (b *WebGPUBackend) makeResult(buf *wgpu.Buffer, size int) *WebGPUStorage {
	return &WebGPUStorage{
		buffer:   buf,
		size:     size,
		hostData: make([]float32, size),
		dirty:    true,
		device:   b.device,
		queue:    b.queue,
	}
}

var pipelineSpecs = map[string][]gputypes.BufferBindingType{
	"matmul.wgsl": {
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"relu.wgsl": {
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"relu_backward.wgsl": {
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"transpose.wgsl": {
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"add_inplace.wgsl": {
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"zero.wgsl": {
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"embed.wgsl": {
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"embed_backward.wgsl": {
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
	"adam.wgsl": {
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeReadOnlyStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeStorage,
		gputypes.BufferBindingTypeUniform,
	},
}

func (b *WebGPUBackend) getPipeline(shaderName string) *pipelineBundle {
	b.mu.Lock()
	defer b.mu.Unlock()

	if p, ok := b.pipelines[shaderName]; ok {
		return p
	}

	bindingTypes, ok := pipelineSpecs[shaderName]
	if !ok {
		panic(fmt.Sprintf("wgpu: unknown shader spec: %s", shaderName))
	}

	entries := make([]gputypes.BindGroupLayoutEntry, len(bindingTypes))
	for i, bt := range bindingTypes {
		entries[i] = gputypes.BindGroupLayoutEntry{
			Binding:    uint32(i),
			Visibility: wgpu.ShaderStageCompute,
			Buffer:     &gputypes.BufferBindingLayout{Type: bt},
		}
	}

	bgLayout, err := b.device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{
		Label:   shaderName + "_bgl",
		Entries: entries,
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateBindGroupLayout(%s): %v", shaderName, err))
	}

	codeData, err := shaderFS.ReadFile("shaders/" + shaderName)
	if err != nil {
		panic(fmt.Sprintf("wgpu: read shader %s: %v", shaderName, err))
	}

	module, err := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: shaderName,
		WGSL:  string(codeData),
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateShaderModule(%s): %v", shaderName, err))
	}
	defer module.Release()

	plLayout, err := b.device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            shaderName + "_pl",
		BindGroupLayouts: []*wgpu.BindGroupLayout{bgLayout},
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreatePipelineLayout(%s): %v", shaderName, err))
	}
	defer plLayout.Release()

	pipeline, err := b.device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
		Label:      shaderName + "_pipeline",
		Layout:     plLayout,
		Module:     module,
		EntryPoint: "main",
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateComputePipeline(%s): %v", shaderName, err))
	}

	bundle := &pipelineBundle{pipeline: pipeline, bgLayout: bgLayout}
	b.pipelines[shaderName] = bundle
	return bundle
}

func (b *WebGPUBackend) runCompute(shaderName string, wgX, wgY, wgZ uint32, buffers ...*wgpu.Buffer) {
	bundle := b.getPipeline(shaderName)

	entries := make([]wgpu.BindGroupEntry, len(buffers))
	for i, buf := range buffers {
		entries[i] = wgpu.BindGroupEntry{
			Binding: uint32(i),
			Buffer:  buf,
			Size:    buf.Size(),
		}
	}

	bg, err := b.device.CreateBindGroup(&wgpu.BindGroupDescriptor{
		Label:   shaderName + "_bg",
		Layout:  bundle.bgLayout,
		Entries: entries,
	})
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateBindGroup(%s): %v", shaderName, err))
	}
	defer bg.Release()

	encoder, err := b.device.CreateCommandEncoder(nil)
	if err != nil {
		panic(fmt.Sprintf("wgpu: CreateCommandEncoder: %v", err))
	}
	pass, err := encoder.BeginComputePass(nil)
	if err != nil {
		panic(fmt.Sprintf("wgpu: BeginComputePass: %v", err))
	}
	pass.SetPipeline(bundle.pipeline)
	pass.SetBindGroup(0, bg, nil)
	pass.Dispatch(wgX, wgY, wgZ)
	if err := pass.End(); err != nil {
		panic(fmt.Sprintf("wgpu: pass.End: %v", err))
	}
	cmd, err := encoder.Finish()
	if err != nil {
		panic(fmt.Sprintf("wgpu: encoder.Finish: %v", err))
	}
	defer cmd.Release()

	if _, err := b.queue.Submit(cmd); err != nil {
		panic(fmt.Sprintf("wgpu: queue.Submit: %v", err))
	}
}

func (b *WebGPUBackend) Transpose(a TensorStorage, rows, cols int) TensorStorage {
	ws := b.gpuStorage(a)
	size := rows * cols
	outBuf := b.createOutputBuffer(size)

	uniformBuf := b.createUniformBuffer(u32Bytes(uint32(rows), uint32(cols)))
	defer uniformBuf.Release()

	wgX := (uint32(cols) + 15) / 16
	wgY := (uint32(rows) + 15) / 16
	b.runCompute("transpose.wgsl", wgX, wgY, 1, ws.buffer, outBuf, uniformBuf)

	return b.makeResult(outBuf, size)
}

func (b *WebGPUBackend) ReLUForward(a TensorStorage) TensorStorage {
	ws := b.gpuStorage(a)
	outBuf := b.createOutputBuffer(ws.size)

	uniformBuf := b.createUniformBuffer(u32Bytes(uint32(ws.size)))
	defer uniformBuf.Release()

	b.runCompute("relu.wgsl", uint32((ws.size+255)/256), 1, 1, ws.buffer, outBuf, uniformBuf)
	return b.makeResult(outBuf, ws.size)
}

func (b *WebGPUBackend) ReLUBackward(input, gradOut TensorStorage) TensorStorage {
	wsIn := b.gpuStorage(input)
	wsGrad := b.gpuStorage(gradOut)
	outBuf := b.createOutputBuffer(wsIn.size)

	uniformBuf := b.createUniformBuffer(u32Bytes(uint32(wsIn.size)))
	defer uniformBuf.Release()

	b.runCompute("relu_backward.wgsl", uint32((wsIn.size+255)/256), 1, 1, wsIn.buffer, wsGrad.buffer, outBuf, uniformBuf)
	return b.makeResult(outBuf, wsIn.size)
}

func (b *WebGPUBackend) MatMulForward(aStorage, bStorage TensorStorage, m, k, n int) TensorStorage {
	wsA := b.gpuStorage(aStorage)
	wsB := b.gpuStorage(bStorage)
	outBuf := b.createOutputBuffer(m * n)

	dimsData := u32Bytes(uint32(m), uint32(k), uint32(n), 0)
	uniformBuf := b.createUniformBuffer(dimsData)
	defer uniformBuf.Release()

	wgX := (uint32(n) + 15) / 16
	wgY := (uint32(m) + 15) / 16
	b.runCompute("matmul.wgsl", wgX, wgY, 1, wsA.buffer, wsB.buffer, outBuf, uniformBuf)

	return b.makeResult(outBuf, m*n)
}

func (b *WebGPUBackend) MatMulBackward(aStorage, bStorage, gradOut TensorStorage, m, k, n int, needGradA, needGradB bool) (TensorStorage, TensorStorage) {
	var gradA, gradB TensorStorage
	if needGradA {
		bT := b.Transpose(bStorage, k, n)
		gradA = b.MatMulForward(gradOut, bT, m, n, k)
	}
	if needGradB {
		aT := b.Transpose(aStorage, m, k)
		gradB = b.MatMulForward(aT, gradOut, k, m, n)
	}
	return gradA, gradB
}

func (b *WebGPUBackend) EmbedForward(weights, indices TensorStorage, batch, dim int) TensorStorage {
	wsW := b.gpuStorage(weights)
	wsI := b.gpuStorage(indices)
	outSize := batch * dim
	outBuf := b.createOutputBuffer(outSize)

	uniformBuf := b.createUniformBuffer(u32Bytes(uint32(batch), uint32(dim)))
	defer uniformBuf.Release()

	b.runCompute("embed.wgsl", uint32((outSize+255)/256), 1, 1, wsW.buffer, wsI.buffer, outBuf, uniformBuf)
	return b.makeResult(outBuf, outSize)
}

func (b *WebGPUBackend) EmbedBackward(weights, indices, gradOut TensorStorage, batch, dim int) TensorStorage {
	wsW := b.gpuStorage(weights)
	wsI := b.gpuStorage(indices)
	wsG := b.gpuStorage(gradOut)

	gradBuf := b.createOutputBuffer(wsW.size)
	b.zeroGPUBuffer(gradBuf, wsW.size)

	uniformBuf := b.createUniformBuffer(u32Bytes(uint32(batch), uint32(dim)))
	defer uniformBuf.Release()

	b.runCompute("embed_backward.wgsl", uint32((batch*dim+255)/256), 1, 1, wsI.buffer, wsG.buffer, gradBuf, uniformBuf)
	return b.makeResult(gradBuf, wsW.size)
}

func (b *WebGPUBackend) AddInPlace(dst TensorStorage, src TensorStorage) {
	if dst == nil || src == nil {
		return
	}
	wsDst := b.gpuStorage(dst)
	wsSrc := b.gpuStorage(src)
	if wsDst.size == 0 {
		return
	}

	uniformBuf := b.createUniformBuffer(u32Bytes(uint32(wsDst.size)))
	defer uniformBuf.Release()

	b.runCompute("add_inplace.wgsl", uint32((wsDst.size+255)/256), 1, 1, wsDst.buffer, wsSrc.buffer, uniformBuf)
	wsDst.dirty = true
}

func (b *WebGPUBackend) ZeroBuffer(s TensorStorage) {
	if s == nil {
		return
	}
	ws := b.gpuStorage(s)
	if ws.size == 0 {
		return
	}
	b.zeroGPUBuffer(ws.buffer, ws.size)
	for i := range ws.hostData {
		ws.hostData[i] = 0
	}
	ws.dirty = false
}

func (b *WebGPUBackend) zeroGPUBuffer(buf *wgpu.Buffer, size int) {
	if size == 0 {
		return
	}
	uniformBuf := b.createUniformBuffer(u32Bytes(uint32(size)))
	defer uniformBuf.Release()
	b.runCompute("zero.wgsl", uint32((size+255)/256), 1, 1, buf, uniformBuf)
}

func (b *WebGPUBackend) AdamStep(param, grad, mStorage, vStorage TensorStorage, lr, beta1, beta2, eps float32, step int) {
	if param == nil || grad == nil || mStorage == nil || vStorage == nil {
		return
	}

	wsP := b.gpuStorage(param)
	wsG := b.gpuStorage(grad)
	wsM := b.gpuStorage(mStorage)
	wsV := b.gpuStorage(vStorage)
	size := wsP.size
	if size == 0 {
		return
	}

	beta1Pow := float32(math.Pow(float64(beta1), float64(step)))
	beta2Pow := float32(math.Pow(float64(beta2), float64(step)))

	hyperData := make([]byte, 32)
	putF32(hyperData[0:], lr)
	putF32(hyperData[4:], beta1)
	putF32(hyperData[8:], beta2)
	putF32(hyperData[12:], eps)
	putF32(hyperData[16:], beta1Pow)
	putF32(hyperData[20:], beta2Pow)
	putU32(hyperData[24:], uint32(size))

	uniformBuf := b.createUniformBuffer(hyperData)
	defer uniformBuf.Release()

	b.runCompute("adam.wgsl", uint32((size+255)/256), 1, 1, wsP.buffer, wsG.buffer, wsM.buffer, wsV.buffer, uniformBuf)
	wsP.dirty = true
	wsM.dirty = true
	wsV.dirty = true
}

// The ops below run on synced host data and upload the result.
func (b *WebGPUBackend) fallbackUnary(a TensorStorage, fn func(*NativeBackend, TensorStorage) TensorStorage) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(fn(cpu, a).Data())
}

func (b *WebGPUBackend) fallbackBinary(x, y TensorStorage, fn func(*NativeBackend, TensorStorage, TensorStorage) TensorStorage) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(fn(cpu, x, y).Data())
}

func (b *WebGPUBackend) SoftmaxForward(a TensorStorage, shape []int, dim int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.SoftmaxForward(a, shape, dim).Data())
}

func (b *WebGPUBackend) SoftmaxBackward(input, gradOut TensorStorage, shape []int, dim int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.SoftmaxBackward(input, gradOut, shape, dim).Data())
}

func (b *WebGPUBackend) LogSoftmaxForward(a TensorStorage, shape []int, dim int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.LogSoftmaxForward(a, shape, dim).Data())
}

func (b *WebGPUBackend) LogSoftmaxBackward(input, gradOut TensorStorage, shape []int, dim int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.LogSoftmaxBackward(input, gradOut, shape, dim).Data())
}

func (b *WebGPUBackend) SumReduce(a TensorStorage, shape []int, dim int, keepDim bool) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.SumReduce(a, shape, dim, keepDim).Data())
}

func (b *WebGPUBackend) MeanReduce(a TensorStorage, shape []int, dim int, keepDim bool) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.MeanReduce(a, shape, dim, keepDim).Data())
}

func (b *WebGPUBackend) TanhForward(a TensorStorage) TensorStorage {
	return b.fallbackUnary(a, (*NativeBackend).TanhForward)
}

func (b *WebGPUBackend) TanhBackward(input, gradOut TensorStorage) TensorStorage {
	return b.fallbackBinary(input, gradOut, (*NativeBackend).TanhBackward)
}

func (b *WebGPUBackend) SigmoidForward(a TensorStorage) TensorStorage {
	return b.fallbackUnary(a, (*NativeBackend).SigmoidForward)
}

func (b *WebGPUBackend) SigmoidBackward(input, gradOut TensorStorage) TensorStorage {
	return b.fallbackBinary(input, gradOut, (*NativeBackend).SigmoidBackward)
}

func (b *WebGPUBackend) GeluForward(a TensorStorage) TensorStorage {
	return b.fallbackUnary(a, (*NativeBackend).GeluForward)
}

func (b *WebGPUBackend) GeluBackward(input, gradOut TensorStorage) TensorStorage {
	return b.fallbackBinary(input, gradOut, (*NativeBackend).GeluBackward)
}

func (b *WebGPUBackend) SiluForward(a TensorStorage) TensorStorage {
	return b.fallbackUnary(a, (*NativeBackend).SiluForward)
}

func (b *WebGPUBackend) SiluBackward(input, gradOut TensorStorage) TensorStorage {
	return b.fallbackBinary(input, gradOut, (*NativeBackend).SiluBackward)
}

func (b *WebGPUBackend) LeakyReLUForward(a TensorStorage, negativeSlope float32) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.LeakyReLUForward(a, negativeSlope).Data())
}

func (b *WebGPUBackend) LeakyReLUBackward(input, gradOut TensorStorage, negativeSlope float32) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.LeakyReLUBackward(input, gradOut, negativeSlope).Data())
}

// writeHostToDevice pushes mutated hostData back to the GPU buffer.
func (b *WebGPUBackend) writeHostToDevice(ws *WebGPUStorage) {
	if ws.buffer == nil || ws.size == 0 || len(ws.hostData) == 0 {
		ws.dirty = false
		return
	}
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&ws.hostData[0])), ws.size*4)
	if err := b.queue.WriteBuffer(ws.buffer, 0, raw); err != nil {
		panic(fmt.Sprintf("wgpu: WriteBuffer: %v", err))
	}
	ws.dirty = false
}

func (b *WebGPUBackend) SGDStep(param, grad TensorStorage, lr float32) {
	if param == nil || grad == nil {
		return
	}
	wsP := b.gpuStorage(param)
	if wsP.size == 0 {
		return
	}
	cpu := &NativeBackend{}
	cpu.SGDStep(&sliceStorage{data: wsP.Data()}, &sliceStorage{data: grad.Data()}, lr)
	b.writeHostToDevice(wsP)
}

func (b *WebGPUBackend) SGDMomentumStep(param, grad, velocity TensorStorage, lr, momentum float32) {
	if param == nil || grad == nil || velocity == nil {
		return
	}
	wsP := b.gpuStorage(param)
	wsV := b.gpuStorage(velocity)
	if wsP.size == 0 {
		return
	}
	cpu := &NativeBackend{}
	cpu.SGDMomentumStep(&sliceStorage{data: wsP.Data()}, &sliceStorage{data: grad.Data()}, &sliceStorage{data: wsV.Data()}, lr, momentum)
	b.writeHostToDevice(wsP)
	b.writeHostToDevice(wsV)
}

func (b *WebGPUBackend) AddForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.AddForward(a, b2, aShape, bShape).Data())
}

func (b *WebGPUBackend) SubForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.SubForward(a, b2, aShape, bShape).Data())
}

func (b *WebGPUBackend) MulForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.MulForward(a, b2, aShape, bShape).Data())
}

func (b *WebGPUBackend) DivForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.DivForward(a, b2, aShape, bShape).Data())
}

func (b *WebGPUBackend) ScaleForward(a TensorStorage, scalar float32) TensorStorage {
	return b.fallbackUnary(a, func(cpu *NativeBackend, s TensorStorage) TensorStorage {
		return cpu.ScaleForward(s, scalar)
	})
}

func (b *WebGPUBackend) ScaleBackward(gradOut TensorStorage, scalar float32) TensorStorage {
	return b.fallbackUnary(gradOut, func(cpu *NativeBackend, s TensorStorage) TensorStorage {
		return cpu.ScaleBackward(s, scalar)
	})
}

func (b *WebGPUBackend) PowForward(a TensorStorage, exponent float32) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.PowForward(a, exponent).Data())
}

func (b *WebGPUBackend) PowBackward(input, gradOut TensorStorage, exponent float32) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.PowBackward(input, gradOut, exponent).Data())
}

func (b *WebGPUBackend) SqrtForward(a TensorStorage) TensorStorage {
	return b.fallbackUnary(a, (*NativeBackend).SqrtForward)
}

func (b *WebGPUBackend) SqrtBackward(input, gradOut TensorStorage) TensorStorage {
	return b.fallbackBinary(input, gradOut, (*NativeBackend).SqrtBackward)
}

func (b *WebGPUBackend) ExpForward(a TensorStorage) TensorStorage {
	return b.fallbackUnary(a, (*NativeBackend).ExpForward)
}

func (b *WebGPUBackend) ExpBackward(input, gradOut TensorStorage) TensorStorage {
	return b.fallbackBinary(input, gradOut, (*NativeBackend).ExpBackward)
}

func (b *WebGPUBackend) LogForward(a TensorStorage) TensorStorage {
	return b.fallbackUnary(a, (*NativeBackend).LogForward)
}

func (b *WebGPUBackend) LogBackward(input, gradOut TensorStorage) TensorStorage {
	return b.fallbackBinary(input, gradOut, (*NativeBackend).LogBackward)
}

func (b *WebGPUBackend) PermuteForward(a TensorStorage, shape, axes []int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.PermuteForward(a, shape, axes).Data())
}

func (b *WebGPUBackend) PermuteBackward(gradOut TensorStorage, shape, axes []int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.PermuteBackward(gradOut, shape, axes).Data())
}

func (b *WebGPUBackend) BatchedMatMulForward(a, b2 TensorStorage, aShape, bShape []int) TensorStorage {
	cpu := &NativeBackend{}
	return b.CopyToDevice(cpu.BatchedMatMulForward(a, b2, aShape, bShape).Data())
}

func (b *WebGPUBackend) BatchedMatMulBackward(a, b2, gradOut TensorStorage, aShape, bShape []int, needGradA, needGradB bool) (TensorStorage, TensorStorage) {
	cpu := &NativeBackend{}
	gA, gB := cpu.BatchedMatMulBackward(a, b2, gradOut, aShape, bShape, needGradA, needGradB)
	var oA, oB TensorStorage
	if gA != nil {
		oA = b.CopyToDevice(gA.Data())
	}
	if gB != nil {
		oB = b.CopyToDevice(gB.Data())
	}
	return oA, oB
}

func u32Bytes(vals ...uint32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		putU32(out[i*4:], v)
	}
	return out
}

func putU32(b []byte, v uint32) {
	b[0] = byte(v)
	b[1] = byte(v >> 8)
	b[2] = byte(v >> 16)
	b[3] = byte(v >> 24)
}

func putF32(b []byte, v float32) {
	putU32(b, math.Float32bits(v))
}
