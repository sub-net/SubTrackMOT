//! Command-line tool for `SubTrackMOT` (`track`, `eval`, `info`, `verify`, `bench`).

use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::process::ExitCode;
use std::time::Instant;

use sub_trackmot_core::{
    crc32c, decode_stm1_frame, encode_stm1_frame, Box2D, CostMetric, Detection, FixedTracker,
    JvWorkspace, RecordKind, StmHeader, TrackSnapshot, TrackState, TrackerConfig, TrackerMode,
    DET_RECORD_2D_BYTES, HEADER_BYTES, MAX_PAYLOAD_BYTES, STM1_VERSION, TRACK_RECORD_2D_BYTES,
    TRAILER_BYTES,
};

const MAX_STM1_FILE_BYTES: u64 =
    (HEADER_BYTES as u64) + (MAX_PAYLOAD_BYTES as u64) + (TRAILER_BYTES as u64);

fn read_stm1_file(path: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let mut raw = Vec::new();
    file.take(MAX_STM1_FILE_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {path}: {e}"))?;
    if raw.len() as u64 > MAX_STM1_FILE_BYTES {
        return Err(format!(
            "file {path} is {} bytes; STM1 max is {MAX_STM1_FILE_BYTES}",
            raw.len()
        ));
    }
    Ok(raw)
}

fn usage() {
    eprintln!(
        "Usage:
  sub-trackmot track --synthetic [--frames N] [--mode bytetrack|ocsort|bytetrax|mr2] --output FILE
  sub-trackmot eval --synthetic [--mode bytetrack|ocsort|bytetrax|mr2] [--json]
  sub-trackmot info --input FILE [--json]
  sub-trackmot verify --input FILE
  sub-trackmot bench [--json]"
    );
}

fn parse_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_mode(s: &str) -> Result<TrackerMode, String> {
    match s {
        "bytetrack" => Ok(TrackerMode::ByteTrack),
        "ocsort" => Ok(TrackerMode::OcSort),
        "bytetrax" => Ok(TrackerMode::ByteTraX),
        "mr2" => Ok(TrackerMode::Mr2Rescored),
        _ => Err(format!("unknown mode: {s}")),
    }
}

fn empty_snap() -> TrackSnapshot {
    TrackSnapshot {
        track_id: 0,
        bbox: Box2D::default(),
        vx_px_s: 0.0,
        vy_px_s: 0.0,
        score: 0.0,
        class_id: 0,
        age_frames: 0,
        hits: 0,
        time_since_update: 0,
        state: TrackState::Removed,
    }
}

const MAX_TRACK_FRAMES: u64 = 100_000;

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let target = std::path::Path::new(path);
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut created = None;
    for attempt in 0..8u32 {
        let tmp_path = parent.join(format!(".tmp.{pid}.{nonce}.{attempt}"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => {
                created = Some((tmp_path, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file {}: {e}", tmp_path.display())),
        }
    }
    let (tmp_path, mut file) =
        created.ok_or_else(|| format!("create temp file for {path}: too many collisions"))?;
    let write_res = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("write temp file {}: {e}", tmp_path.display()));
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("rename {} -> {path}: {e}", tmp_path.display()));
    }
    Ok(())
}

fn cmd_track(args: &[String]) -> Result<(), String> {
    let out_path = parse_flag(args, "--output").ok_or("missing --output")?;
    let mode = parse_mode(parse_flag(args, "--mode").unwrap_or("bytetrack"))?;
    let frames: u64 = parse_flag(args, "--frames")
        .unwrap_or("30")
        .parse()
        .map_err(|_| "invalid --frames")?;
    if frames > MAX_TRACK_FRAMES {
        return Err(format!("--frames {frames} exceeds max {MAX_TRACK_FRAMES}"));
    }
    let mut tracker = FixedTracker::<64, 64>::new(TrackerConfig {
        mode,
        ..TrackerConfig::default()
    });
    let mut snaps = [empty_snap(); 64];
    let mut last_count = 0usize;
    for f in 0..frames {
        let x = 100.0 + (f as f32) * 3.0;
        let dets = [Detection {
            bbox: Box2D {
                x1: x,
                y1: 50.0,
                x2: x + 40.0,
                y2: 110.0,
            },
            score: 0.85,
            class_id: 1,
        }];
        last_count = tracker.update_at(
            &dets,
            f.saturating_mul(33_333),
            mode == TrackerMode::Mr2Rescored && (f & 1) == 1,
            &mut snaps,
        );
    }
    let body_len = last_count * TRACK_RECORD_2D_BYTES;
    let mut body = vec![0u8; body_len];
    for (i, s) in snaps[..last_count].iter().enumerate() {
        let o = i * TRACK_RECORD_2D_BYTES;
        body[o..o + 8].copy_from_slice(&s.track_id.to_le_bytes());
        body[o + 8..o + 12].copy_from_slice(&s.bbox.x1.to_le_bytes());
        body[o + 12..o + 16].copy_from_slice(&s.bbox.y1.to_le_bytes());
        body[o + 16..o + 20].copy_from_slice(&s.bbox.x2.to_le_bytes());
        body[o + 20..o + 24].copy_from_slice(&s.bbox.y2.to_le_bytes());
        body[o + 24..o + 28].copy_from_slice(&s.vx_px_s.to_le_bytes());
        body[o + 28..o + 32].copy_from_slice(&s.vy_px_s.to_le_bytes());
        body[o + 32..o + 36].copy_from_slice(&s.score.to_le_bytes());
        body[o + 36..o + 40].copy_from_slice(&s.class_id.to_le_bytes());
        body[o + 40..o + 42].copy_from_slice(&s.age_frames.to_le_bytes());
        body[o + 42..o + 44].copy_from_slice(&s.hits.to_le_bytes());
        body[o + 44..o + 46].copy_from_slice(&s.time_since_update.to_le_bytes());
        body[o + 46] = s.state as u8;
        body[o + 47] = 0;
    }
    let hdr = StmHeader {
        version: STM1_VERSION,
        mode,
        cost_metric: CostMetric::IoU,
        flags: 0,
        frame_index: frames.saturating_sub(1),
        timestamp_us: frames.saturating_mul(33_333),
        img_width_px: 1920,
        img_height_px: 1080,
        record_count: last_count as u32,
        record_kind: RecordKind::Tracks,
        payload_len: body_len as u32,
    };
    let mut frame = vec![0u8; HEADER_BYTES + body_len + TRAILER_BYTES];
    encode_stm1_frame(&hdr, &body, &mut frame).map_err(|e| e.to_string())?;
    write_atomic(out_path, &frame)?;
    println!(
        "wrote STM1 frame ({last_count} tracks, {} bytes)",
        frame.len()
    );
    Ok(())
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let mode = parse_mode(parse_flag(args, "--mode").unwrap_or("bytetrack"))?;
    let mut tracker = FixedTracker::<64, 64>::new(TrackerConfig {
        mode,
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    let mut snaps = [empty_snap(); 64];
    let mut id_switches = 0u32;
    let mut prev_id = 0u64;
    for f in 0..60u32 {
        let score = if f % 7 == 3 { 0.25 } else { 0.88 };
        let x = 80.0 + (f as f32) * 3.5;
        let dets = [Detection {
            bbox: Box2D {
                x1: x,
                y1: 40.0,
                x2: x + 36.0,
                y2: 100.0,
            },
            score,
            class_id: 0,
        }];
        let n = tracker.update(&dets, (f & 1) == 1, &mut snaps);
        if n > 0 {
            if prev_id != 0 && snaps[0].track_id != prev_id {
                id_switches += 1;
            }
            prev_id = snaps[0].track_id;
        }
    }
    if has_flag(args, "--json") {
        println!(
            "{{\"mode\":{},\"frames\":60,\"id_switches\":{id_switches}}}",
            mode as u8
        );
    } else {
        println!("eval mode={mode:?} frames=60 id_switches={id_switches}");
    }
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let raw = read_stm1_file(in_path)?;
    let (hdr, _) = decode_stm1_frame(&raw).map_err(|e| e.to_string())?;
    if has_flag(args, "--json") {
        println!(
            "{{\"magic\":\"STM1\",\"version\":{},\"mode\":{},\"cost_metric\":{},\"frame_index\":{},\"record_count\":{},\"record_kind\":{}}}",
            hdr.version, hdr.mode as u8, hdr.cost_metric as u8, hdr.frame_index, hdr.record_count, hdr.record_kind as u32
        );
    } else {
        println!(
            "STM1 v{} mode={:?} metric={:?} frame={} records={} kind={:?} det_stride={}",
            hdr.version,
            hdr.mode,
            hdr.cost_metric,
            hdr.frame_index,
            hdr.record_count,
            hdr.record_kind,
            DET_RECORD_2D_BYTES
        );
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let raw = read_stm1_file(in_path)?;
    let (hdr, _) = decode_stm1_frame(&raw).map_err(|e| e.to_string())?;
    println!("verify OK: {} records", hdr.record_count);
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut ws = JvWorkspace::<200, 100>::new();
    let mut costs = vec![0.0f64; 64 * 64];
    for (i, slot) in costs.iter_mut().enumerate() {
        *slot = ((i * 37) % 100) as f64 / 100.0;
    }
    let mut rm = [-1i32; 200];
    let mut cm = [-1i32; 100];
    let iters = 200usize;
    for _ in 0..80 {
        let _ = ws.solve(&costs, 64, 64, 0.85, &mut rm[..64], &mut cm[..64]);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = ws.solve(&costs, 64, 64, 0.85, &mut rm[..64], &mut cm[..64]);
    }
    let jv64_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let mut tracker = FixedTracker::<64, 64>::new(TrackerConfig::default());
    let mut dets = Vec::with_capacity(50);
    for i in 0..50usize {
        let x = (i as f32) * 30.0;
        dets.push(Detection {
            bbox: Box2D {
                x1: x,
                y1: 50.0,
                x2: x + 24.0,
                y2: 100.0,
            },
            score: 0.85,
            class_id: 0,
        });
    }
    let mut snaps = [empty_snap(); 64];
    let frames = 100usize;
    let t1 = Instant::now();
    for _ in 0..frames {
        let _ = tracker.update(&dets, false, &mut snaps);
    }
    let fps = (frames as f64) / t1.elapsed().as_secs_f64();

    let jv_rect_us = bench_jv(48, 32, 200);
    let t32_us = bench_tracker_n(32, 40);
    let t33_us = bench_tracker_n(33, 40);
    let ocsort_us = bench_ocsort_gap(40);
    let wide_us = bench_jv(16, 96, 200);
    let crc_mbs = bench_crc_mbs(256 * 1024, 40);

    if has_flag(args, "--json") {
        println!(
            "{{\"jv_64x64_us\":{jv64_us:.2},\"tracker_50obj_fps\":{fps:.1},\"jv_48x32_us\":{jv_rect_us:.2},\"tracker_32_us\":{t32_us:.2},\"tracker_33_us\":{t33_us:.2},\"ocsort_gap_us\":{ocsort_us:.2},\"jv_16x96_us\":{wide_us:.2},\"crc32c_mbs\":{crc_mbs:.1}}}"
        );
    } else {
        println!("JV 64x64 avg: {jv64_us:.2} us");
        println!("ByteTrack 50-obj throughput: {fps:.1} FPS");
        println!("JV 48x32 avg: {jv_rect_us:.2} us");
        println!("ByteTrack 32-obj frame: {t32_us:.2} us");
        println!("ByteTrack 33-obj frame: {t33_us:.2} us");
        println!("OC-SORT gap frame: {ocsort_us:.2} us");
        println!("JV 16x96 avg: {wide_us:.2} us");
        println!("CRC32C throughput: {crc_mbs:.1} MB/s");
    }
    Ok(())
}

fn bench_jv(rows: usize, cols: usize, iters: usize) -> f64 {
    let mut ws = JvWorkspace::<200, 100>::new();
    let mut costs = vec![0.0f64; rows * cols];
    for (i, slot) in costs.iter_mut().enumerate() {
        *slot = ((i * 37) % 100) as f64 / 100.0;
    }
    let mut rm = [-1i32; 200];
    let mut cm = [-1i32; 100];
    for _ in 0..40 {
        let _ = ws.solve(&costs, rows, cols, 0.85, &mut rm[..rows], &mut cm[..cols]);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = ws.solve(&costs, rows, cols, 0.85, &mut rm[..rows], &mut cm[..cols]);
    }
    t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
}

fn bench_tracker_n(n: usize, frames: usize) -> f64 {
    let mut tracker = FixedTracker::<64, 64>::new(TrackerConfig {
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    let mut dets = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f32) * 18.0;
        dets.push(Detection {
            bbox: Box2D {
                x1: x,
                y1: 20.0,
                x2: x + 16.0,
                y2: 48.0,
            },
            score: 0.9,
            class_id: 0,
        });
    }
    let mut snaps = [empty_snap(); 64];
    let t0 = Instant::now();
    for _ in 0..frames {
        let _ = tracker.update(&dets, false, &mut snaps);
    }
    t0.elapsed().as_secs_f64() * 1e6 / (frames as f64)
}

fn bench_ocsort_gap(frames: usize) -> f64 {
    let mut tracker = FixedTracker::<16, 16>::new(TrackerConfig {
        mode: TrackerMode::OcSort,
        min_init_hits: 1,
        max_lost_frames: 20,
        ..TrackerConfig::default()
    });
    let mut snaps = [empty_snap(); 16];
    let det = [Detection {
        bbox: Box2D {
            x1: 10.0,
            y1: 10.0,
            x2: 40.0,
            y2: 50.0,
        },
        score: 0.9,
        class_id: 0,
    }];
    let _ = tracker.update(&det, false, &mut snaps);
    let t0 = Instant::now();
    for f in 0..frames {
        if f % 6 == 5 {
            let _ = tracker.update(&det, false, &mut snaps);
        } else {
            let _ = tracker.update(&[], false, &mut snaps);
        }
    }
    t0.elapsed().as_secs_f64() * 1e6 / (frames as f64)
}

fn bench_crc_mbs(len: usize, iters: usize) -> f64 {
    let buf = vec![0x5Au8; len];
    let t0 = Instant::now();
    let mut acc = 0u32;
    for _ in 0..iters {
        acc ^= crc32c(&buf);
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    let _ = acc;
    (len * iters) as f64 / secs / 1_000_000.0
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(|s| s.as_str()) else {
        usage();
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    let res = match cmd {
        "track" => cmd_track(rest),
        "eval" => cmd_eval(rest),
        "info" => cmd_info(rest),
        "verify" => cmd_verify(rest),
        "bench" => cmd_bench(rest),
        "-h" | "--help" => {
            usage();
            return ExitCode::SUCCESS;
        }
        _ => {
            usage();
            return ExitCode::from(2);
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
