@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> dims: vec4<u32>; // (M, K, N, 0)

var<workgroup> tileA: array<array<f32, 16>, 16>;
var<workgroup> tileB: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let M = dims.x;
    let K = dims.y;
    let N = dims.z;

    let row = gid.y;
    let col = gid.x;
    
    var sum: f32 = 0.0;
    
    let numTiles = (K + 15u) / 16u;
    
    for (var t = 0u; t < numTiles; t = t + 1u) {
        let tiled_col_a = t * 16u + lid.x;
        if (row < M && tiled_col_a < K) {
            tileA[lid.y][lid.x] = A[row * K + tiled_col_a];
        } else {
            tileA[lid.y][lid.x] = 0.0;
        }
        
        let tiled_row_b = t * 16u + lid.y;
        if (tiled_row_b < K && col < N) {
            tileB[lid.y][lid.x] = B[tiled_row_b * N + col];
        } else {
            tileB[lid.y][lid.x] = 0.0;
        }
        
        workgroupBarrier();
        
        for (var k = 0u; k < 16u; k = k + 1u) {
            sum = sum + tileA[lid.y][k] * tileB[k][lid.x];
        }
        
        workgroupBarrier();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
