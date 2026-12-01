use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

impl Vertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
    };
}

/// Unit UV sphere with +Z as the pole axis.
pub fn uv_sphere(stacks: u32, slices: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(((stacks + 1) * (slices + 1)) as usize);
    for i in 0..=stacks {
        let phi = std::f32::consts::PI * i as f32 / stacks as f32;
        for j in 0..=slices {
            let theta = std::f32::consts::TAU * j as f32 / slices as f32;
            let p = [phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos()];
            vertices.push(Vertex {
                position: p,
                normal: p,
            });
        }
    }

    let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);
    let row = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * row + j;
            let b = a + row;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    (vertices, indices)
}

/// Box centered on the origin with the given half extents along x, y and z. Each face
/// gets its own four vertices so it is flat shaded.
pub fn cuboid(half_extents: [f32; 3]) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    let axis = |i: usize| {
        let mut a = [0.0; 3];
        a[i] = 1.0;
        a
    };
    for normal_axis in 0..3 {
        for sign in [1.0, -1.0] {
            // pick in-face axes with u x v == normal, so the corners below wind CCW
            // when seen from outside
            let (mut u, mut v) = ((normal_axis + 1) % 3, (normal_axis + 2) % 3);
            if sign < 0.0 {
                std::mem::swap(&mut u, &mut v);
            }
            let normal = axis(normal_axis).map(|c| c * sign);
            let base = vertices.len() as u32;
            for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut p = [0.0; 3];
                p[normal_axis] = sign;
                p[u] = su;
                p[v] = sv;
                vertices.push(Vertex {
                    position: [0, 1, 2].map(|i| p[i] * half_extents[i]),
                    normal,
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    (vertices, indices)
}
