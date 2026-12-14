//! GPU backend: wgpu compute shader (WGSL). Headless; renders into a
//! storage buffer and reads the pixels back. Runs on Metal, Vulkan and
//! DX12 without code changes.

use crate::backends::{RenderConfig, RenderOutput};
use crate::scene::{MaterialKind, Scene};
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("../shaders/pathtrace.wgsl");

#[repr(C)]
struct GpuMaterial {
    albedo: [f32; 4],
    emissive: [f32; 4],
    kind: u32,
    roughness: f32,
    ri: f32,
    pad0: f32,
}

fn f32s_to_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn scene_bytes(scene: &Scene) -> (Vec<u8>, Vec<u8>) {
    let mut spheres = Vec::with_capacity(scene.spheres.len() * 16);
    for s in &scene.spheres {
        spheres.extend_from_slice(&s.center.x.to_le_bytes());
        spheres.extend_from_slice(&s.center.y.to_le_bytes());
        spheres.extend_from_slice(&s.center.z.to_le_bytes());
        spheres.extend_from_slice(&s.radius.to_le_bytes());
    }
    let mut materials = Vec::with_capacity(scene.materials.len() * 48);
    for m in &scene.materials {
        let kind = match m.kind {
            MaterialKind::Lambert => 0u32,
            MaterialKind::Metal => 1u32,
            MaterialKind::Dielectric => 2u32,
        };
        let m = GpuMaterial {
            albedo: [m.albedo.x, m.albedo.y, m.albedo.z, 0.0],
            emissive: [m.emissive.x, m.emissive.y, m.emissive.z, 0.0],
            kind,
            roughness: m.roughness,
            ri: m.ri,
            pad0: 0.0,
        };
        for f in m.albedo.into_iter().chain(m.emissive) {
            materials.extend_from_slice(&f.to_le_bytes());
        }
        materials.extend_from_slice(&m.kind.to_le_bytes());
        materials.extend_from_slice(&m.roughness.to_le_bytes());
        materials.extend_from_slice(&m.ri.to_le_bytes());
        materials.extend_from_slice(&m.pad0.to_le_bytes());
    }
    (spheres, materials)
}

// Match the 16-byte-aligned vec3 fields of Node and Triangle in WGSL.
fn mesh_bytes(scene: &Scene) -> (Vec<u8>, Vec<u8>) {
    fn pack(dst: &mut Vec<u8>, v: glam::Vec3, id: usize) {
        for f in v.to_array() {
            dst.extend_from_slice(&f.to_le_bytes());
        }
        dst.extend_from_slice(&(id as u32).to_le_bytes());
    }
    let Some(mesh) = &scene.mesh else {
        // Runtime arrays require at least one element even when unused.
        return (vec![0; 48], vec![0; 96]);
    };
    let mut nodes = Vec::with_capacity(48 * mesh.nodes.len());
    for node in &mesh.nodes {
        pack(&mut nodes, node.min, node.skip);
        pack(&mut nodes, node.max, node.first);
        nodes.extend_from_slice(&(node.count as u32).to_le_bytes());
        nodes.extend_from_slice(&[0; 12]);
    }
    let mut triangles = Vec::with_capacity(96 * mesh.triangles.len());
    for t in &mesh.triangles {
        pack(&mut triangles, t.a, t.material);
        pack(&mut triangles, t.ab, 0);
        pack(&mut triangles, t.ac, 0);
        for n in t.normals {
            pack(&mut triangles, n, 0);
        }
    }
    (nodes, triangles)
}

fn params_bytes(cfg: &RenderConfig, camera: &crate::scene::Camera) -> Vec<u8> {
    let packed = camera.pack();
    let mut out = Vec::with_capacity(6 * 16 + 32);
    for v in packed {
        out.extend_from_slice(&f32s_to_bytes(&v));
    }
    for d in [
        cfg.width,
        cfg.height,
        cfg.spp,
        cfg.max_depth,
        cfg.scene.spheres.len() as u32,
        cfg.scene.mesh.as_ref().map_or(0, |m| m.nodes.len() as u32),
        0,
        0,
    ] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out
}

async fn render_async(
    cfg: &RenderConfig<'_>,
    camera: &crate::scene::Camera,
) -> Result<RenderOutput, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("no suitable GPU adapter: {e}"))?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default())
        .await
        .map_err(|e| format!("failed to create device: {e}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pathtrace"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let info = shader.get_compilation_info().await;
    for msg in &info.messages {
        eprintln!("wgsl: {msg:?}");
    }
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pathtrace"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let (mut sphere_data, material_data) = scene_bytes(cfg.scene);
    if sphere_data.is_empty() {
        sphere_data.resize(16, 0);
    }
    let (nodes, triangles) = mesh_bytes(cfg.scene);
    let storage = |name, data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(name),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let nodes_buf = storage("BVH nodes", &nodes);
    let triangles_buf = storage("triangles", &triangles);
    let spheres_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("spheres"),
        contents: &sphere_data,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let materials_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("materials"),
        contents: &material_data,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: &params_bytes(cfg, camera),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let pixel_count = (cfg.width * cfg.height) as usize;
    let pixels_size = (pixel_count * 16) as u64;
    let pixels_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pixels"),
        size: pixels_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let counter_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ray counter"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let pixels_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pixels staging"),
        size: pixels_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let counter_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("counter staging"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pathtrace"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: spheres_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: materials_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: pixels_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: counter_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: triangles_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pathtrace"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pathtrace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(cfg.width.div_ceil(8), cfg.height.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&pixels_buf, 0, &pixels_staging, 0, pixels_size);
    encoder.copy_buffer_to_buffer(&counter_buf, 0, &counter_staging, 0, 4);
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    pixels_staging.map_async(wgpu::MapMode::Read, .., {
        let tx = tx.clone();
        move |res| {
            let _ = tx.send(res);
        }
    });
    counter_staging.map_async(wgpu::MapMode::Read, .., move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("device poll failed: {e}"))?;
    for _ in 0..2 {
        rx.recv()
            .map_err(|e| format!("map callback dropped: {e}"))?
            .map_err(|e| format!("buffer map failed: {e}"))?;
    }

    let mapped = pixels_staging
        .get_mapped_range(..)
        .map_err(|e| format!("pixels map range failed: {e}"))?;
    let mut pixels = Vec::with_capacity(pixel_count);
    for px in mapped.as_chunks::<16>().0 {
        let c = |i: usize| f32::from_le_bytes([px[i], px[i + 1], px[i + 2], px[i + 3]]);
        pixels.push([c(0), c(4), c(8)]);
    }
    drop(mapped);
    pixels_staging.unmap();

    let mapped = counter_staging
        .get_mapped_range(..)
        .map_err(|e| format!("counter map range failed: {e}"))?;
    let rays = u32::from_le_bytes([mapped[0], mapped[1], mapped[2], mapped[3]]) as u64;
    drop(mapped);
    counter_staging.unmap();

    Ok(RenderOutput { pixels, rays })
}

pub fn render(cfg: &RenderConfig, camera: &crate::scene::Camera) -> Result<RenderOutput, String> {
    pollster::block_on(render_async(cfg, camera))
}
