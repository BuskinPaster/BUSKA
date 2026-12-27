//! Training-data capture for the BUSKA interpolation model (`ml/`).
//!
//! Off unless `LARP_TRAINCAP_DIR` is set. While on, the present hook
//! (`dlssfg::present`) hands each frame's shown picture plus the dispatch
//! copies of its depth/motion vectors to [`on_present`], which records
//! them into a ring of capture-owned textures on its own list (submitted
//! over the picture like the colour filter's sends, never on title
//! lists), in bursts: `LARP_TRAINCAP_EVERY` presents between bursts
//! (default 900), `LARP_TRAINCAP_BURST` consecutive frames per burst
//! (default 10), `LARP_TRAINCAP_MAX` written frames total (default
//! unlimited). A worker waits each slot's fence, then reads it back to
//! `<dir>/frame_%06d/{color,depth,mv}.bin` plus `meta.json`.
//! `ml/build_dataset.py` turns those into training samples.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::{Host, HostList, transition};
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

/// Presents since capture started: burst timing and the worker's ageing.
static FRAMES: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
/// Signals handed to our fence, one per recorded capture list.
static SENT: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
pub(crate) struct Meta {
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
    pub reset: bool,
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
    fence: Option<ID3D12Fence>,
    value: u64,
}

// Capture lists live here, on the presenter thread that submits them:
// a list is dropped only once its fence value has passed (checked at
// the next capture), so its allocator outlives the GPU work.
thread_local! {
    static CAPTURE_LISTS: std::cell::RefCell<Vec<(u64, HostList)>> = const { std::cell::RefCell::new(Vec::new()) };
}

static SLOTS: Mutex<Vec<Slot>> = Mutex::new(Vec::new());
const POOL: usize = 16;
static FENCE: OnceLock<Option<ID3D12Fence>> = OnceLock::new();

fn fence(device: &ID3D12Device) -> Option<&'static ID3D12Fence> {
    FENCE
        .get_or_init(|| unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok() })
        .as_ref()
}

fn capture_desc(src: &ID3D12Resource) -> D3D12_RESOURCE_DESC {
    let mut desc = unsafe { src.GetDesc() };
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
        if (d.Width, d.Height, d.Format, d.MipLevels) == (desc.Width, desc.Height, desc.Format, desc.MipLevels) {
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

/// Records one frame into a free slot on a list of ours, submitted over
/// the picture. `depth`/`vectors` are the dispatch copies resting in
/// `INPUT_REST` (non-pixel shader resource; see `dlssfg`).
pub(crate) fn on_present(
    host: &Host,
    shown: &HostTexture,
    depth: &ID3D12Resource,
    vectors: &ID3D12Resource,
    meta: Meta,
) {
    let Some(cfg) = config() else { return };
    let seq = FRAMES.fetch_add(1, Relaxed) + 1;
    if cfg.max != 0 && WRITTEN.load(Relaxed) >= cfg.max {
        return;
    }
    if (seq - 1) % cfg.every >= cfg.burst {
        return;
    }
    let Some(fence) = fence(&host.device) else { return };
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if slots.is_empty() {
        slots.resize_with(POOL, || Slot {
            state: SlotState::Free,
            seq: 0,
            color: None,
            depth: None,
            mv: None,
            meta: None,
            fence: None,
            value: 0,
        });
    }
    let Some(slot) = slots.iter_mut().find(|s| s.state == SlotState::Free) else { return };
    let (Some(slot_color), Some(slot_depth), Some(slot_mv)) = (
        slot_texture(&host.device, &mut slot.color, &shown.texture),
        slot_texture(&host.device, &mut slot.depth, depth),
        slot_texture(&host.device, &mut slot.mv, vectors),
    ) else {
        return;
    };
    slot.state = SlotState::Recording;
    slot.seq = seq;
    slot.meta = Some(meta);
    drop(slots);

    let Ok(work) = host.new_closed_list_for(false) else {
        release(seq);
        return;
    };
    if work.released() {
        work.open();
    } else {
        work.reset();
    }
    work.note_gpu_work();
    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
    let list = &work.list;
    crate::barriers::record_textures(list, &read);
    // SAFETY: an open list of ours; `shown` bracketed copy-source above;
    // the dispatch copies rest in non-pixel-shader-resource, taken to
    // copy-source and back here; slots rest in copy-dest.
    unsafe {
        list.ResourceBarrier(&[
            transition(depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(vectors, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        list.CopyResource(&slot_color, &shown.texture);
        list.CopyResource(&slot_depth, depth);
        list.CopyResource(&slot_mv, vectors);
        list.ResourceBarrier(&[
            transition(depth, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            transition(vectors, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        ]);
    }
    crate::barriers::record_textures(list, &unread);
    work.close();
    let value = SENT.fetch_add(1, Relaxed) + 1;
    if host.run_own_over_picture(&work.list, fence, value).is_err() {
        release(seq);
        return;
    }
    // Drop capture lists whose fence has passed, then keep this one here
    // until its own value passes at a later capture.
    CAPTURE_LISTS.with(|lists| {
        let done = unsafe { fence.GetCompletedValue() };
        lists.borrow_mut().retain(|(v, _)| *v > done);
        lists.borrow_mut().push((value, work));
    });
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = slots.iter_mut().find(|s| s.seq == seq && s.state == SlotState::Recording) {
        slot.fence = Some(fence.clone());
        slot.value = value;
    }
    start_worker();
}

fn release(seq: u64) {
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = slots.iter_mut().find(|s| s.seq == seq) {
        slot.state = SlotState::Free;
    }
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
    fence: ID3D12Fence,
    value: u64,
}

fn worker_loop() {
    let Some(host) = crate::host::host() else { return };
    let device = host.device.clone();
    // SAFETY: plain queue/list/fence creation on the gameplay device.
    let (queue, alloc, list, own_fence) = unsafe {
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
        let jobs: Vec<Job> = {
            let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let mut jobs = Vec::new();
            for slot in slots.iter_mut() {
                if slot.state == SlotState::Recording && slot.fence.is_some() {
                    // Claimed only; the fence wait happens outside the lock.
                    slot.state = SlotState::Writing;
                    if let (Some(c), Some(dep), Some(mv), Some(meta), Some(fence)) = (
                        slot.color.clone(),
                        slot.depth.clone(),
                        slot.mv.clone(),
                        slot.meta.clone(),
                        slot.fence.clone(),
                    ) {
                        jobs.push(Job { seq: slot.seq, color: c, depth: dep, mv, meta, fence, value: slot.value });
                    } else {
                        slot.state = SlotState::Free;
                                    }
                }
            }
            jobs
        };
        for job in jobs {
            write_frame(&device, &queue, &alloc, &list, &own_fence, &mut value, &job);
            let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = slots.iter_mut().find(|s| s.seq == job.seq && s.state == SlotState::Writing) {
                slot.state = SlotState::Free;
                    }
        }
    }
}

fn wait_done(fence: &ID3D12Fence, value: u64) -> bool {
    let t0 = std::time::Instant::now();
    loop {
        // SAFETY: a plain query (`u64::MAX` once removed counts as done).
        let done = unsafe { fence.GetCompletedValue() };
        if done >= value {
            return true;
        }
        if t0.elapsed() > Duration::from_secs(30) {
            return false;
        }
        std::thread::sleep(Duration::from_micros(200));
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
        if ptr.is_null() {
            return None;
        }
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
    if !wait_done(&job.fence, job.value) {
        tracing::warn!(seq = job.seq, "traincap: slot fence timed out; frame dropped, slot retired");
        return;
    }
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
    if !wait_done(fence, *value) {
        return;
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
