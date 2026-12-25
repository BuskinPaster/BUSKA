//! Limit only the rising-band decision. The motion threshold is shared
//! with other streaming policies and must stay untouched. Credit for the
//! speed-limit idea goes to Jarvis-69 and the bogdy fork.

use larp_hle::modules::dstorage::score;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Title,
    Soft,
    Off,
    #[cfg(feature = "diagnostics")]
    Force,
}

impl Rule {
    fn parse(value: Option<&str>) -> Self {
        // Soft by default: the title's demote stays for far/side objects
        // and as the emergency fallback, but near frontal upgrades are
        // not held back while the read queue is coping. Explicit
        // `LARP_STREAM_SPEED_RULE=title|off` opts back out.
        match value.map(str::trim) {
            Some("title") => Self::Title,
            Some("off") => Self::Off,
            #[cfg(feature = "diagnostics")]
            Some("force") => Self::Force,
            _ => Self::Soft,
        }
    }

    fn applies(self, wanted: u8, current: u8, at_speed: impl FnOnce() -> bool) -> bool {
        #[cfg(feature = "diagnostics")]
        let forced = self == Self::Force;
        #[cfg(not(feature = "diagnostics"))]
        let forced = false;
        wanted > current && self != Self::Off && (forced || at_speed())
    }

    fn limit(self, wanted: u8, current: u8, large: bool, side: bool, emergency: bool, age_us: u64) -> u8 {
        if self == Self::Soft && !emergency && age_us <= SOFT_QUEUE_MAX_US {
            // Finest (3) only for large frontal objects; side and small
            // objects cap at 2 while moving, so the finest level lands
            // where it fills the screen instead of everywhere — texture
            // memory does not grow globally at speed.
            return wanted.min(if large && !side { 3 } else { 2 });
        }
        let title = if !large { 0 } else if side { 1 } else { wanted.min(2) };
        // A transient backlog can postpone an upgrade, but must not undo
        // the preceding soft upgrade and force another load on recovery.
        if self == Self::Soft { title.max(current) } else { title }
    }
}

/// Oldest queued read age (µs) up to which soft keeps relaxing at
/// speed. Past it the title's demote resumes (never below the current
/// band, so no reload churn).
const SOFT_QUEUE_MAX_US: u64 = 125_000;

/// Whether the oldest queued read stopped aging over a >=50 ms window:
/// the queue is draining or stable, not growing. Sampled only on the
/// emergency path (critical VRAM), at most once per window.
fn queue_not_growing(age: u64) -> bool {
    static TREND: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let now = Instant::now();
    let mut slot = TREND.lock().unwrap_or_else(|e| e.into_inner());
    match *slot {
        Some((at, prev)) if now.duration_since(at) >= Duration::from_millis(50) => {
            let not_growing = age <= prev;
            *slot = Some((now, age));
            not_growing
        }
        Some(_) => false,
        None => {
            *slot = Some((now, age));
            false
        }
    }
}

static MOTION: OnceLock<(usize, Rule)> = OnceLock::new();

fn driving(state: usize) -> (bool, bool) {
    // SAFETY: the exact build's mapped motion globals, naturally aligned.
    unsafe {
        let vehicle = ((state + 0x1d) as *const u8).read_volatile() == 1;
        let active = vehicle && ((state + 0x10) as *const f32).read_volatile()
            >= ((state + 0x30) as *const f32).read_volatile();
        (vehicle, active)
    }
}

pub(super) fn frame() {
    if score::enabled() && let Some(&(motion, _)) = MOTION.get() {
        // Report actual vehicle state even in a forced camera flight.
        let (vehicle, active) = driving(motion);
        score::frame(vehicle, active, super::camera().map(|c| c.matrix[3]));
    }
}

extern "system" fn choose(wanted: u8, current: u8, object: usize) -> u32 {
    let Some(&(state, rule)) = MOTION.get() else { return u32::from(wanted) };
    if !rule.applies(wanted, current, || driving(state).1) {
        return u32::from(wanted);
    }
    // SAFETY: callers pass a resolved object or null. The original's
    // unordered comparison takes the large arm for a NaN.
    let large = object != 0 && unsafe {
        let value = ((object + 0xc8) as *const f32).read_unaligned();
        value >= 7.0 || value.is_nan()
    };
    // SAFETY: the mapped motion state's direction flag.
    let side = large && unsafe { ((state + 0x20) as *const u8).read_volatile() != 0 };
    // Emergency fallback only at critical VRAM (over 97% of budget)
    // with a queue that stopped growing: ordinary pressure no longer
    // collapses soft back to the title demote mid-drive.
    let (emergency, age) = if rule == Rule::Soft {
        let age = score::oldest_us();
        let emergency = age <= SOFT_QUEUE_MAX_US
            && larp_hle::cardmem::vram_critical()
            && queue_not_growing(age);
        (emergency, age)
    } else {
        (false, 0)
    };
    let answer = rule.limit(wanted, current, large, side, emergency, age);
    score::held(wanted - answer);
    u32::from(answer)
}

pub(super) fn install(hash: &str, base: usize) {
    let score_on = std::env::var("LARP_STREAM_SCORE").as_deref() == Ok("1");
    let rule = Rule::parse(std::env::var("LARP_STREAM_SPEED_RULE").ok().as_deref());
    if !score_on && rule == Rule::Title { return; }
    let Some((f, m)) = larp_game::hooks::hooks(hash).and_then(|h| h.stream_speed.zip(h.mip_counts)) else {
        tracing::warn!("stream speed: unknown motion rule");
        return;
    };
    // SAFETY: build matched, before title startup. replace compares the
    // complete entry before writing. CL and DL are bands, R8 the object.
    // Return the band in EAX since one caller forwards the full register.
    match unsafe { larp_loader::replace(base + f.rva, f.entry, choose as *const () as usize) } {
        Ok(()) => {
            let _ = MOTION.set((base + m.motion, rule));
            if score_on { score::enable(); }
            if rule == Rule::Soft { score::observe_queue(); }
            tracing::info!(?rule, score_on, "stream speed: installed");
        }
        Err(e) => tracing::warn!("stream speed: motion rule unchanged: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_soft_and_non_rising_bands_preserve_the_title() {
        for value in [None, Some("soft"), Some("1"), Some("unknown")] {
            assert_eq!(Rule::parse(value), Rule::Soft, "{value:?}");
        }
        assert_eq!(Rule::parse(Some("title")), Rule::Title);
        #[cfg(not(feature = "diagnostics"))]
        assert_eq!(Rule::parse(Some("force")), Rule::Soft);
        #[cfg(feature = "diagnostics")]
        assert_eq!(Rule::parse(Some("force")), Rule::Force);
        for rule in [Rule::Title, Rule::Soft, Rule::Off] {
            assert!(!rule.applies(2, 3, || unreachable!()));
            assert!(!rule.applies(2, 2, || unreachable!()));
        }
        #[cfg(feature = "diagnostics")]
        {
            assert!(!Rule::Force.applies(2, 3, || unreachable!()));
            assert!(!Rule::Force.applies(2, 2, || unreachable!()));
            assert!(Rule::Force.applies(3, 0, || unreachable!()));
        }
        assert!(!Rule::Off.applies(3, 0, || unreachable!()));
        assert!(!Rule::Soft.applies(3, 0, || false));
        assert!(Rule::Title.applies(3, 0, || true));
    }

    #[test]
    fn soft_relaxes_until_the_queue_ages_out_and_never_exceeds_demand() {
        // (large, side, title cap, soft cap): finest (3) only for large
        // frontal objects; side and small stay at 2 while soft holds.
        for (large, side, title, soft) in [
            (false, false, 0, 2), (true, false, 2, 3), (true, true, 1, 2),
        ] {
            #[cfg(feature = "diagnostics")]
            assert_eq!(Rule::Force.limit(3, 0, large, side, false, 0), title);
            assert_eq!(Rule::Title.limit(3, 0, large, side, false, 0), title);
            assert_eq!(Rule::Soft.limit(3, 0, large, side, false, SOFT_QUEUE_MAX_US), soft);
            assert_eq!(Rule::Soft.limit(3, 0, large, side, false, SOFT_QUEUE_MAX_US + 1), title);
            assert_eq!(Rule::Soft.limit(3, 0, large, side, true, 0), title);
            assert_eq!(Rule::Soft.limit(1, 0, large, side, false, 0), 1);
        }
    }

    #[test]
    fn soft_never_demotes_below_current_on_backlog_or_emergency() {
        for (large, side) in [(false, false), (true, true), (true, false)] {
            assert_eq!(Rule::Soft.limit(3, 2, large, side, false, SOFT_QUEUE_MAX_US + 1), 2);
            assert_eq!(Rule::Soft.limit(3, 2, large, side, true, 0), 2);
        }
        assert_eq!(Rule::Soft.limit(3, 2, true, true, false, 0), 2);
        assert_eq!(Rule::Soft.limit(3, 2, true, false, false, 0), 3);
        assert_eq!(Rule::Title.limit(3, 2, false, false, false, 0), 0);
        #[cfg(feature = "diagnostics")]
        assert_eq!(Rule::Force.limit(3, 2, true, true, false, 0), 1);
    }

    #[test]
    fn vehicle_flag_and_inclusive_speed_threshold_are_both_required() {
        let mut state = [0u32; 13];
        let sample = |v: &[u32; 13]| driving(v.as_ptr() as usize);
        state[12] = 28f32.to_bits();
        state[4] = 28f32.to_bits();
        assert_eq!(sample(&state), (false, false));
        state[7] = 1 << 8;
        assert_eq!(sample(&state), (true, true));
        state[4] = 27.9f32.to_bits();
        assert_eq!(sample(&state), (true, false));
        state[4] = f32::NAN.to_bits();
        assert_eq!(sample(&state), (true, false));
    }
}
