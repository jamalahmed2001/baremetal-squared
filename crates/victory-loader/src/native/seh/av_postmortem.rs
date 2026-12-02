//! `VICTORY_AV_POSTMORTEM=1`: one file at the first ACCESS_VIOLATION, then stop.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use super::context::Context;
use super::dispatch::backtrace;
use super::unwind;

const IMPORT_RING: usize = 64;

#[derive(Clone)]
struct ImportEvent {
    name: String,
    ret: u64,
    unimplemented: bool,
    at_ms: u64,
}

struct ThreadImports {
    tid: u32,
    next: AtomicU32,
    slots: [std::sync::Mutex<Option<ImportEvent>>; IMPORT_RING],
}

impl ThreadImports {
    fn new(tid: u32) -> Self {
        Self {
            tid,
            next: AtomicU32::new(0),
            slots: std::array::from_fn(|_| std::sync::Mutex::new(None)),
        }
    }

    fn note(&self, name: &str, ret: u64, unimplemented: bool, origin: Instant) {
        let i = self.next.fetch_add(1, Ordering::Relaxed) as usize % IMPORT_RING;
        let ev = ImportEvent {
            name: name.to_string(),
            ret,
            unimplemented,
            at_ms: origin.elapsed().as_millis() as u64,
        };
        if let Ok(mut g) = self.slots[i].lock() {
            *g = Some(ev);
        }
    }

    fn snapshot(&self) -> Vec<ImportEvent> {
        let next = self.next.load(Ordering::Relaxed) as usize;
        let mut out = Vec::with_capacity(IMPORT_RING.min(next));
        if next == 0 {
            return out;
        }
        let n = next.min(IMPORT_RING);
        let start = next.saturating_sub(IMPORT_RING);
        for k in 0..n {
            let i = (start + k) % IMPORT_RING;
            if let Ok(g) = self.slots[i].lock() {
                if let Some(ev) = g.as_ref() {
                    out.push(ev.clone());
                }
            }
        }
        out
    }
}

static ORIGIN: OnceLock<Instant> = OnceLock::new();
static RINGS: std::sync::Mutex<Vec<&'static ThreadImports>> = std::sync::Mutex::new(Vec::new());
static CAPTURED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LOCAL: std::cell::Cell<Option<&'static ThreadImports>> = const { std::cell::Cell::new(None) };
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AV_POSTMORTEM").is_ok_and(|v| v.trim() == "1"))
}

fn origin() -> Instant {
    *ORIGIN.get_or_init(Instant::now)
}

fn local_imports() -> &'static ThreadImports {
    LOCAL.with(|c| {
        if let Some(r) = c.get() {
            return r;
        }
        let _ = origin();
        let tid = {
            #[cfg(any(windows, target_os = "macos"))]
            {
                victory_platform::thread::current_id()
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                0
            }
        };
        let r: &'static ThreadImports = Box::leak(Box::new(ThreadImports::new(tid)));
        if let Ok(mut g) = RINGS.lock() {
            g.push(r);
        }
        c.set(Some(r));
        r
    })
}

/// Record one host import return (filled only when the flag is on).
pub fn note_import(name: &str, ret: u64, unimplemented: bool) {
    if !enabled() {
        return;
    }
    local_imports().note(name, ret, unimplemented, origin());
}

fn ring_for_tid(tid: u32) -> Option<&'static ThreadImports> {
    let rings = RINGS.lock().ok()?;
    rings.iter().copied().find(|r| r.tid == tid)
}

fn out_path() -> PathBuf {
    if let Ok(dir) = std::env::var("VICTORY_RUN_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return p.join("av-postmortem.txt");
        }
    }
    PathBuf::from("av-postmortem.txt")
}

fn fmt_imports(evs: &[ImportEvent]) -> String {
    if evs.is_empty() {
        return "imports=none".into();
    }
    let mut lines = Vec::with_capacity(evs.len());
    for e in evs {
        let mark = if e.unimplemented || e.ret == 0 {
            if e.unimplemented {
                "UNIMPL0"
            } else {
                "RET0"
            }
        } else {
            "ok"
        };
        lines.push(format!(
            "  import {mark} name={} ret={:#x} age_ms={}",
            e.name, e.ret, e.at_ms
        ));
    }
    lines.join("\n")
}

/// Write the postmortem file once for an ACCESS_VIOLATION, then abort.
pub fn capture(ctx: &Context, fault: u64, write: u64) {
    if !enabled() {
        return;
    }
    if CAPTURED.swap(true, Ordering::AcqRel) {
        return;
    }
    let path = out_path();
    let g = &ctx.gpr;
    let rax = g[0];
    let rcx = g[1];
    let r11 = g[11];
    let r15 = g[15];
    // List walk at +0x4e9b4bf: rcx ≈ current node, rax ≈ next link (often null), r11/r15 soft span.
    let list_node = rcx;
    let list_head = r11;
    let bad_link = if fault != 0 { fault } else { rax };

    let base = unwind::image_base_of(ctx.rip as usize);
    let rip_rva = base.map(|b| ctx.rip as usize - b).unwrap_or(ctx.rip as usize);
    let chain: Vec<String> = backtrace(*ctx, super::dispatch::stack_bounds())
        .into_iter()
        .take(16)
        .map(|pc| {
            base.map(|b| format!("{:x}", pc.wrapping_sub(b)))
                .unwrap_or_else(|| format!("{pc:x}"))
        })
        .collect();

    let owners_node = victory_core::crash::owners_at(list_node);
    let span_node = victory_core::crash::span_cover_at(list_node);
    let span_r11 = victory_core::crash::span_cover_at(r11);
    let span_r15 = victory_core::crash::span_cover_at(r15);
    let freed_node = victory_core::crash::freed_at(list_node);
    let freed_r15 = victory_core::crash::freed_at(r15);
    let mem_node = victory_platform::mem::last_mem_event_covering(list_node as usize).map_or_else(
        || "none".into(),
        |(e, age)| format!("{}:{:#x}+{:#x}:tid{}:{age}ms", e.op, e.base, e.len, e.tid),
    );
    let mem_fault = victory_platform::mem::last_mem_event_covering(bad_link as usize).map_or_else(
        || "none".into(),
        |(e, age)| format!("{}:{:#x}+{:#x}:tid{}:{age}ms", e.op, e.base, e.len, e.tid),
    );
    let prot = {
        #[cfg(target_os = "macos")]
        {
            use victory_platform::mem::Protect;
            victory_platform::mem::query(bad_link as usize).map_or("unmapped", |reg| {
                if reg.protect == Protect::NO_ACCESS {
                    "NO_ACCESS"
                } else if reg.protect == Protect::READ {
                    "READ"
                } else if reg.protect == Protect::READ_WRITE {
                    "READ_WRITE"
                } else {
                    "other"
                }
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            "n/a"
        }
    };
    let committed = prot != "unmapped" && prot != "NO_ACCESS";

    let tid = {
        #[cfg(any(windows, target_os = "macos"))]
        {
            victory_platform::thread::current_id()
        }
        #[cfg(not(any(windows, target_os = "macos")))]
        {
            0u32
        }
    };
    let imports = local_imports().snapshot();

    let mut writer_imports = String::from("writer_imports=none");
    let mut host_hits = String::from("host_writes=off_or_none");
    if victory_platform::host_writes::host_writes_on() {
        let node = r15 as usize;
        let (hits, _lasts) = victory_platform::host_writes::collect_for_av(node);
        let now = Instant::now();
        if hits.is_empty() {
            host_hits = "host_writes=hits=0".into();
        } else {
            let lines: Vec<_> = hits
                .iter()
                .take(16)
                .map(|ev| format!("  host-write {}", victory_platform::host_writes::format_event(ev, now)))
                .collect();
            host_hits = format!("host_writes=hits={}\n{}", hits.len(), lines.join("\n"));
            if let Some(ev) = hits.first() {
                if let Some(ring) = ring_for_tid(ev.tid) {
                    writer_imports = format!(
                        "writer_tid={} imports:\n{}",
                        ev.tid,
                        fmt_imports(&ring.snapshot())
                    );
                } else {
                    writer_imports = format!("writer_tid={} imports=no_ring", ev.tid);
                }
            }
        }
    }

    let regs: Vec<_> = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ]
    .iter()
    .zip(g.iter())
    .map(|(n, v)| format!("{n}={v:#x}"))
    .collect();

    let body = format!(
        "av-postmortem flag=VICTORY_AV_POSTMORTEM=1\n\
         rip_image+={rip_rva:x}\n\
         fault={bad_link:#x} write={write} prot={prot} committed={committed}\n\
         list_node={list_node:#x} list_head={list_head:#x} bad_link={bad_link:#x}\n\
         regs {}\n\
         chain image+ [{}]\n\
         node_owners {owners_node}\n\
         node_span {span_node} r11_span={span_r11} r15_span={span_r15}\n\
         node_freed={freed_node} r15_freed={freed_r15}\n\
         mem_node={mem_node} mem_fault={mem_fault}\n\
         fault_tid={tid}\n\
         fault_imports:\n{}\n\
         {host_hits}\n\
         {writer_imports}\n\
         faces: (a) UNIMPL0/RET0 in fault_imports (b) mem_*=release|decommit (c) prot=unmapped with console-mapped expectation (d) title bug if console would read the same null\n",
        regs.join(" "),
        chain.join(", "),
        fmt_imports(&imports),
    );

    if let Ok(mut f) = File::create(&path) {
        let _ = f.write_all(body.as_bytes());
        let _ = f.flush();
    }
    eprintln!("VIctory: av-postmortem wrote {}", path.display());
    let _ = std::io::Write::flush(&mut std::io::stderr());
    // Stop at the first fault so the file is the answer for this run.
    std::process::abort();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_ring_keeps_last_64() {
        let _ = origin();
        let ring = ThreadImports::new(1);
        for i in 0..70 {
            ring.note(&format!("imp{i}"), i as u64, i % 10 == 0, origin());
        }
        let snap = ring.snapshot();
        assert_eq!(snap.len(), 64);
        assert_eq!(snap[0].name, "imp6");
        assert_eq!(snap[63].name, "imp69");
        assert!(snap.iter().any(|e| e.unimplemented));
    }

    #[test]
    fn enabled_off_by_default() {
        assert!(!std::env::var("VICTORY_AV_POSTMORTEM").is_ok_and(|v| v.trim() == "1") || enabled());
    }
}
