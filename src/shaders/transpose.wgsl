@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: vec2<u32>; // (rows, cols)

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rows = dims.x;
    let cols = dims.y;
    
    let col = gid.x;
    let row = gid.y;
    
    if (row >= rows || col >= cols) { return; }
    
    output[col * rows + row] = input[row * cols + col];
}
