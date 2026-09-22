@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>; // float32 indices (cast to u32)
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: vec2<u32>; // (batch, dim)

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = dims.x;
    let dim = dims.y;
    let size = batch * dim;
    
    if (gid.x >= size) { return; }
    
    let b = gid.x / dim;
    let d = gid.x % dim;
    
    let idx = u32(indices[b]);
    output[gid.x] = weights[idx * dim + d];
}
