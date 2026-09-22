@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> grad_out: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> size: u32;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= size) { return; }
    if (input[gid.x] > 0.0) {
        output[gid.x] = grad_out[gid.x];
    } else {
        output[gid.x] = 0.0;
    }
}
