//! Training-data capture for the BUSKA interpolation model (`ml/`).
//!
//! Off unless `LARP_TRAINCAP_DIR` is set. While on, every upscaler
//! dispatch (see `dlssfg::dispatched`) may record one frame's colour,
//! depth and motion vectors into a ring of capture-owned textures, in
//! bursts: `LARP_TRAINCAP_EVERY` presents between bursts (default 900),
//! `LARP_TRAINCAP_BURST` consecutive frames per burst (default 10),
//! `LARP_TRAINCAP_MAX` written frames in total (default unlimited).
//! A worker thread reads aged slots back to
//! `<dir>/frame_%06d/{color,depth,mv}.bin` plus `meta.json` (sizes,
//! DXGI formats, footprints and the dispatch's jitter/scale/flags).
//! `ml/build_dataset.py` turns those into training samples.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed}};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::dlssfg::Dispatched;
use crate::host::{HostList, transition};
use crate::resource::HostTexture;

struct Config {
    dir: PathBuf,
    every: u64,
    burst: u64,
    max: u64,
}

fn config() -> Option<&'static Config> {
    static CFG: OnceLock<Option<Config>> = OnceLock::new();
    CFG.get_or_init(|| {
        let dir = std::env::var_os("LARP_TRAINCAP_DIR").filter(|v| !v.is_empty())?;
        let num = |name: &str, fallback: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(fallback)
        };
        Some(Config {
            dir: PathBuf::from(dir),
            every: num("LARP_TRAINCAP_EVERY", 900).max(1),
            burst: num("LARP_TRAINCAP_BURST", 10).max(1),
            max: num("LARP_TRAINCAP_MAX", 0),
        })
    })
    .as_ref()
}

pub(crate) fn enabled() -> bool {
    config().is_some()
}

/// Upscaler dispatches since capture started (one per presented frame,
/// roughly): burst timing and the worker's ageing both read it.
static FRAMES: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
struct Meta {
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    reset: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum SlotState {
    Free,
    Recording,
    Writing,
}

struct Slot {
    state: SlotState,
    seq: u64,
    color: Option<ID3D12Resource>,
    depth: Option<ID3D12Resource>,
    mv: Option<ID3D12Resource>,
    meta: Option<Meta>,
}

static SLOTS: Mutex<Vec<Slot>> = Mutex::new(Vec::new());
const POOL: usize = 16;
/// A slot's copies ride title lists; the worker reads a slot back only
/// once this many later dispatches have gone by, when those lists have
/// certainly run.
const AGE: u64 = 30;

fn capture_desc(src: &ID3D12Resource) -> D3D12_RESOURCE_DESC {
    let mut desc = unsafe { src.GetDesc() };
    desc.MipLevels = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    desc
}

fn slot_texture(
    device: &ID3D12Device,
    held: &mut Option<ID3D12Resource>,
    src: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    let desc = capture_desc(src);
    if let Some(t) = held {
        let d = unsafe { t.GetDesc() };
        if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
            return Some(t.clone());
        }
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut tex: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; the texture starts in COPY_DEST, its rest state here.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut tex,
            )
            .ok()?;
    }
    let tex = tex?;
    *held = Some(tex.clone());
    Some(tex)
}

/// Called from `dlssfg::dispatched` with the frame's depth/vectors still
/// bracketed into copy-source: records this frame's copies into a free
/// slot when it falls in a burst.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_dispatch(list: &HostList, d: &Dispatched, color: &std::sync::Arc<HostTexture>, depth: &std::sync::Arc<HostTexture>, vectors: &std::sync::Arc<HostTexture>) {
    let Some(cfg) = config() else { return };
    let seq = FRAMES.fetch_add(1, Relaxed) + 1;
    if cfg.max != 0 && WRITTEN.load(Relaxed) >= cfg.max {
        return;
    }
    if (seq - 1) % cfg.every >= cfg.burst {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    let device = &host.device;
    let (slot_color, slot_depth, slot_mv) = {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if slots.is_empty() {
            slots.resize_with(POOL, || Slot {
                state: SlotState::Free,
                seq: 0,
                color: None,
                depth: None,
                mv: None,
                meta: None,
            });
        }
        let Some(slot) = slots.iter_mut().find(|s| s.state == SlotState::Free) else { return };
        let (Some(c), Some(dep), Some(mv)) = (
            slot_texture(device, &mut slot.color, &color.texture),
            slot_texture(device, &mut slot.depth, &depth.texture),
            slot_texture(device, &mut slot.mv, &vectors.texture),
        ) else {
            return;
        };
        slot.state = SlotState::Recording;
        slot.seq = seq;
        slot.meta = Some(Meta {
            jitter: d.jitter,
            vectors_scale: d.vectors_scale,
            render: d.render,
            upscale: d.upscale,
            depth_inverted: d.depth_inverted,
            vectors_jittered: d.vectors_jittered,
            vectors_at_output: d.vectors_at_output,
            reset: d.reset,
        });
        (c, dep, mv)
    };
    use crate::barriers::{ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE, around, holds, record_textures};
    // Colour still needs its guide transitions (depth/vectors are already
    // bracketed copy-source by the caller); slot textures rest in COPY_DEST.
    let (mut read, mut restore) = (Vec::new(), Vec::new());
    if color.rest().is_none() {
        let result = crate::dlssfg::guide_transitions(color.shape(), |i| list.layout_of_now(color, i), |sub, layout| {
            let [mut to, mut back] = around(&color.texture, sub, layout, ACCESS_COPY_SOURCE);
            if holds(layout, ACCESS_SHADER_RESOURCE) {
                to.access[0] = ACCESS_SHADER_RESOURCE;
                back.access[1] = ACCESS_SHADER_RESOURCE;
            }
            read.push(to);
            restore.push(back);
        });
        if result.is_none() {
            return;
        }
    }
    list.uses(d.color, color, ACCESS_COPY_SOURCE);
    list.flush_pending_barriers();
    record_textures(&list.list, &read);
    // SAFETY: sources copy-readable here (see `dispatched`), slots live and
    // held below until their lists have run.
    unsafe {
        list.list.CopyResource(&slot_color, &color.texture);
        list.list.CopyResource(&slot_depth, &depth.texture);
        list.list.CopyResource(&slot_mv, &vectors.texture);
    }
    record_textures(&list.list, &restore);
    list.hold(Box::new((slot_color, slot_depth, slot_mv)));
    start_worker();
}

static WORKER: OnceLock<()> = OnceLock::new();

fn start_worker() {
    WORKER.get_or_init(|| {
        std::thread::Builder::new()
            .name("larp-traincap".into())
            .spawn(worker_loop)
            .ok();
    });
}

struct Job {
    seq: u64,
    color: ID3D12Resource,
    depth: ID3D12Resource,
    mv: ID3D12Resource,
    meta: Meta,
}

fn worker_loop() {
    let Some(host) = crate::host::host() else { return };
    let device = host.device.clone();
    // SAFETY: plain queue/list/fence creation on the gameplay device.
    let (queue, alloc, list, fence) = unsafe {
        let Some(queue) = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        }).ok() else { return };
        let Ok(alloc) = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) else { return };
        let Ok(list) = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) else { return };
        let Ok(fence) = device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else { return };
        (queue, alloc, list, fence)
    };
    let mut value = 0u64;
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let cur = FRAMES.load(Acquire);
        let jobs: Vec<Job> = {
            let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let mut jobs = Vec::new();
            for slot in slots.iter_mut() {
                if slot.state == SlotState::Recording && cur >= slot.seq + AGE {
                    slot.state = SlotState::Writing;
                    if let (Some(c), Some(dep), Some(mv), Some(meta)) = (
                        slot.color.clone(),
                        slot.depth.clone(),
                        slot.mv.clone(),
                        slot.meta.clone(),
                    ) {
                        jobs.push(Job { seq: slot.seq, color: c, depth: dep, mv, meta });
                    } else {
                        slot.state = SlotState::Free;
                    }
                }
            }
            jobs
        };
        for job in jobs {
            write_frame(&device, &queue, &alloc, &list, &fence, &mut value, &job);
            let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = slots.iter_mut().find(|s| s.seq == job.seq && s.state == SlotState::Writing) {
                slot.state = SlotState::Free;
            }
        }
    }
}

fn read_one(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(Vec<u8>, u32, usize, usize)> {
    // Slot rests in COPY_DEST; readback needs COPY_SOURCE.
    unsafe {
        list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
    }
    let (buffer, footprint) = crate::capture::read_back(device, list, texture)?;
    unsafe {
        list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
    }
    let f = footprint.Footprint;
    let (pitch, height) = (f.RowPitch as usize, f.Height as usize);
    let len = pitch.checked_mul(height)?;
    let offset = footprint.Offset as usize;
    let mut bytes = vec![0u8; len];
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: a fresh readback buffer we own; mapped for the copy-out.
    unsafe {
        buffer.Map(0, None, Some(&mut ptr)).ok()?;
        std::ptr::copy_nonoverlapping((ptr as *const u8).add(offset), bytes.as_mut_ptr(), len);
        buffer.Unmap(0, None);
    }
    Some((bytes, f.Format.0 as u32, pitch, offset))
}

fn write_frame(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    alloc: &ID3D12CommandAllocator,
    list: &ID3D12GraphicsCommandList,
    fence: &ID3D12Fence,
    value: &mut u64,
    job: &Job,
) {
    let Some(cfg) = config() else { return };
    let mut parts: Vec<Option<(Vec<u8>, u32, usize, usize)>> = Vec::new();
    // SAFETY: our list was closed by the previous batch (or just created open).
    unsafe {
        let _ = alloc.Reset();
        let _ = list.Reset(&*alloc, None);
    }
    for tex in [&job.color, &job.depth, &job.mv] {
        parts.push(read_one(device, list, tex));
    }
    if parts.iter().any(|p| p.is_none()) {
        // SAFETY: close the (possibly empty) list so it can be reset next time.
        unsafe { let _ = list.Close(); }
        return;
    }
    // SAFETY: an open list with our recordings; fence of ours behind it.
    unsafe {
        if list.Close().is_err() {
            return;
        }
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        *value += 1;
        let _ = queue.Signal(fence, *value);
    }
    while unsafe { fence.GetCompletedValue() } < *value {
        std::thread::sleep(Duration::from_micros(200));
    }
    let dir = cfg.dir.join(format!("frame_{:06}", job.seq));
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let names = ["color.bin", "depth.bin", "mv.bin"];
    let mut meta = String::from(&format!("{{\"seq\": {},", job.seq));
    for ((part, name), key) in parts.iter().zip(names.iter()).zip(["color", "depth", "mv"]) {
        let (bytes, fmt, pitch, offset) = part.as_ref().unwrap();
        let desc = unsafe {
            match key {
                "color" => job.color.GetDesc(),
                "depth" => job.depth.GetDesc(),
                _ => job.mv.GetDesc(),
            }
        };
        if std::fs::write(dir.join(*name), bytes).is_ok() {
            meta += &format!(
                "\"{key}\": {{\"w\": {}, \"h\": {}, \"format\": {}, \"pitch\": {}, \"offset\": {}}},",
                desc.Width, desc.Height, fmt, pitch, offset
            );
        }
    }
    let m = &job.meta;
    meta += &format!(
        "\"jitter\": [{}, {}], \"vectors_scale\": [{}, {}], \"render\": [{}, {}], \"upscale\": [{}, {}], \
         \"depth_inverted\": {}, \"vectors_jittered\": {}, \"vectors_at_output\": {}, \"reset\": {}}}",
        m.jitter[0], m.jitter[1], m.vectors_scale[0], m.vectors_scale[1],
        m.render[0], m.render[1], m.upscale[0], m.upscale[1],
        m.depth_inverted, m.vectors_jittered, m.vectors_at_output, m.reset
    );
    let _ = std::fs::write(dir.join("meta.json"), meta);
    WRITTEN.fetch_add(1, Relaxed);
    tracing::info!(seq = job.seq, dir = %dir.display(), "traincap: frame written");
}
