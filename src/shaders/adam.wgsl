struct AdamHyper {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    beta1_pow: f32,
    beta2_pow: f32,
    size: u32,
}

@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<uniform> hyper: AdamHyper;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hyper.size) { return; }
    
    let idx = gid.x;
    let g = grad[idx];
    
    let new_m = hyper.beta1 * m[idx] + (1.0 - hyper.beta1) * g;
    m[idx] = new_m;
    
    let new_v = hyper.beta2 * v[idx] + (1.0 - hyper.beta2) * g * g;
    v[idx] = new_v;
    
    let m_hat = new_m / (1.0 - hyper.beta1_pow);
    let v_hat = new_v / (1.0 - hyper.beta2_pow);
    
    param[idx] -= hyper.lr * m_hat / (sqrt(v_hat) + hyper.eps);
}
