//! Compact binary trajectory format (`DMTJ` v1 & v2) supporting topology-versioned segments
//! for M4 solvent evaporation and OPV thin-film structural analysis.
//! - v1: full `f32` coordinates (12 bytes/atom)
//! - v2: per-frame bounding-box `u16` quantized coordinates (6 bytes/atom, 50% smaller than v1,
//!   ~0.00023 nm resolution on a 15 nm box — 4x finer than GROMACS XTC default 0.001 nm).

use dynamol_core::{Cell, Vec3};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"DMTJ";
const FORMAT_V1: u32 = 1;
const FORMAT_V2_QUANT16: u32 = 2;

#[derive(Debug, Clone)]
pub struct TrajFrame {
    pub topology_version: u64,
    pub step: u64,
    pub time_ps: f64,
    pub cell: Cell,
    pub positions: Vec<Vec3>,
}

pub struct TrajWriter {
    w: BufWriter<File>,
    version: u32,
    frame_buf: Vec<u8>,
}

impl TrajWriter {
    pub fn create(path: &Path) -> Result<Self, String> {
        Self::create_with_version(path, FORMAT_V1)
    }

    pub fn create_compressed(path: &Path) -> Result<Self, String> {
        Self::create_with_version(path, FORMAT_V2_QUANT16)
    }

    fn create_with_version(path: &Path, version: u32) -> Result<Self, String> {
        let f = File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&version.to_le_bytes())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            w,
            version,
            frame_buf: Vec::new(),
        })
    }

    /// Opens an existing `.dmtj` file for appending frames (preserving its v1/v2 format),
    /// or creates a new v1 `.dmtj` file if missing/empty.
    pub fn open_append(path: &Path) -> Result<Self, String> {
        if path.exists() {
            let meta = std::fs::metadata(path)
                .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
            if meta.len() > 0 {
                let mut rf = File::open(path)
                    .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
                let mut hdr = [0u8; 8];
                rf.read_exact(&mut hdr)
                    .map_err(|e| format!("cannot read DMTJ header {}: {e}", path.display()))?;
                if &hdr[0..4] != MAGIC {
                    return Err(format!("cannot append to {}: invalid DMTJ magic", path.display()));
                }
                let version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
                if version != FORMAT_V1 && version != FORMAT_V2_QUANT16 {
                    return Err(format!(
                        "cannot append to {}: unsupported DMTJ version {version}",
                        path.display()
                    ));
                }
                let f = OpenOptions::new()
                    .append(true)
                    .open(path)
                    .map_err(|e| format!("cannot append {}: {e}", path.display()))?;
                return Ok(Self {
                    w: BufWriter::with_capacity(256 * 1024, f),
                    version,
                    frame_buf: Vec::new(),
                });
            }
        }
        Self::create(path)
    }

    pub fn write_frame(&mut self, frame: &TrajFrame) -> Result<(), String> {
        self.frame_buf.clear();
        self.frame_buf
            .extend_from_slice(&frame.topology_version.to_le_bytes());
        self.frame_buf.extend_from_slice(&frame.step.to_le_bytes());
        self.frame_buf
            .extend_from_slice(&frame.time_ps.to_le_bytes());
        for &v in frame.cell.diagonal.iter().chain(frame.cell.tilt.iter()) {
            if !v.is_finite() {
                return Err("DMTJ trajectory frame contains non-finite cell entry".into());
            }
            self.frame_buf.extend_from_slice(&v.to_le_bytes());
        }
        for p in &frame.positions {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err("DMTJ trajectory frame contains non-finite coordinates".into());
            }
        }
        let n = frame.positions.len() as u32;
        self.frame_buf.extend_from_slice(&n.to_le_bytes());
        if self.version == FORMAT_V2_QUANT16 {
            let mut min_c = [f64::INFINITY; 3];
            let mut max_c = [f64::NEG_INFINITY; 3];
            for p in &frame.positions {
                for a in 0..3 {
                    if p[a] < min_c[a] {
                        min_c[a] = p[a];
                    }
                    if p[a] > max_c[a] {
                        max_c[a] = p[a];
                    }
                }
            }
            if frame.positions.is_empty() {
                min_c = [0.0; 3];
                max_c = [0.0; 3];
            }
            let mut span = [0.0f64; 3];
            for a in 0..3 {
                span[a] = (max_c[a] - min_c[a]).max(1e-9);
                self.frame_buf
                    .extend_from_slice(&(min_c[a] as f32).to_le_bytes());
                self.frame_buf
                    .extend_from_slice(&(span[a] as f32).to_le_bytes());
            }
            for p in &frame.positions {
                for a in 0..3 {
                    let norm = ((p[a] - min_c[a]) / span[a]).clamp(0.0, 1.0);
                    let q = (norm * 65535.0).round() as u16;
                    self.frame_buf.extend_from_slice(&q.to_le_bytes());
                }
            }
        } else {
            for p in &frame.positions {
                for &coord in p {
                    self.frame_buf
                        .extend_from_slice(&(coord as f32).to_le_bytes());
                }
            }
        }
        self.w.write_all(&self.frame_buf).map_err(|e| e.to_string())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        self.w.flush().map_err(|e| e.to_string())
    }
}

impl Drop for TrajWriter {
    fn drop(&mut self) {
        let _ = self.w.flush();
    }
}

pub fn read_trajectory(path: &Path) -> Result<Vec<TrajFrame>, String> {
    read_trajectory_strided(path, 1, None)
}

pub fn read_trajectory_strided(
    path: &Path,
    stride: usize,
    max_frames: Option<usize>,
) -> Result<Vec<TrajFrame>, String> {
    let mut frames = Vec::new();
    for_each_trajectory_chunk(path, stride, 0, max_frames, 64, |chunk| {
        frames.extend_from_slice(chunk);
        Ok(())
    })?;
    Ok(frames)
}

pub fn count_trajectory_frames_strided(
    path: &Path,
    stride: usize,
    max_frames: Option<usize>,
) -> Result<usize, String> {
    if stride == 0 {
        return Err("frame stride must be >= 1".into());
    }
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let file_len = f.metadata().map_err(|e| format!("metadata failed: {e}"))?.len();
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| format!("truncated magic: {e}"))?;
    let magic_be = i32::from_be_bytes(magic);
    if magic_be == crate::xtc::XTC_MAGIC_1995 || magic_be == crate::xtc::XTC_MAGIC_2023 {
        drop(r);
        return crate::xtc::count_xtc_frames_strided(path, stride, max_frames);
    }
    if &magic != MAGIC {
        return Err("invalid trajectory magic (expected DMTJ or GROMACS XTC 1995/2023)".into());
    }
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
    let ver = u32::from_le_bytes(u32_buf);
    if ver != FORMAT_V1 && ver != FORMAT_V2_QUANT16 {
        return Err(format!("unsupported DMTJ version {ver}"));
    }
    let mut u64_buf = [0u8; 8];
    let mut frame_idx = 0usize;
    let mut kept = 0usize;
    loop {
        if max_frames.is_some_and(|m| kept >= m) {
            break;
        }
        match r.read_exact(&mut u64_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.to_string()),
        }
        // skip step (8), time_ps (8), cell (48)
        let pos_hdr = r.seek(std::io::SeekFrom::Current(64))
            .map_err(|e| e.to_string())?;
        if pos_hdr > file_len {
            return Err("truncated DMTJ frame header".into());
        }
        r.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
        let n = u32::from_le_bytes(u32_buf) as i64;
        let body_bytes = if ver == FORMAT_V2_QUANT16 {
            24 + n * 6
        } else {
            n * 12
        };
        let pos_body = r.seek(std::io::SeekFrom::Current(body_bytes))
            .map_err(|e| e.to_string())?;
        if pos_body > file_len {
            return Err("truncated DMTJ frame body".into());
        }
        if frame_idx.is_multiple_of(stride) {
            kept += 1;
        }
        frame_idx += 1;
    }
    Ok(kept)
}

pub fn for_each_trajectory_chunk<F>(
    path: &Path,
    stride: usize,
    skip_kept: usize,
    max_frames: Option<usize>,
    chunk_size: usize,
    mut on_chunk: F,
) -> Result<usize, String>
where
    F: FnMut(&[TrajFrame]) -> Result<(), String>,
{
    if stride == 0 {
        return Err("frame stride must be >= 1".into());
    }
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| format!("truncated magic: {e}"))?;
    let magic_be = i32::from_be_bytes(magic);
    if magic_be == crate::xtc::XTC_MAGIC_1995 || magic_be == crate::xtc::XTC_MAGIC_2023 {
        drop(r);
        return crate::xtc::for_each_xtc_chunk(
            path,
            stride,
            skip_kept,
            max_frames,
            chunk_size,
            on_chunk,
        );
    }
    if &magic != MAGIC {
        return Err("invalid trajectory magic (expected DMTJ or GROMACS XTC 1995/2023)".into());
    }
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
    let ver = u32::from_le_bytes(u32_buf);
    if ver != FORMAT_V1 && ver != FORMAT_V2_QUANT16 {
        return Err(format!("unsupported DMTJ version {ver}"));
    }

    let chunk_cap = chunk_size.max(1);
    let mut chunk = Vec::with_capacity(chunk_cap);
    let mut u64_buf = [0u8; 8];
    let mut frame_idx = 0usize;
    let mut kept_total = 0usize;
    let mut emitted_total = 0usize;
    loop {
        if max_frames.is_some_and(|m| kept_total >= m) {
            break;
        }
        match r.read_exact(&mut u64_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.to_string()),
        }
        let topology_version = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u64_buf).map_err(|e| e.to_string())?;
        let step = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u64_buf).map_err(|e| e.to_string())?;
        let time_ps = f64::from_le_bytes(u64_buf);

        let mut c = [0.0f64; 6];
        for slot in &mut c {
            r.read_exact(&mut u64_buf).map_err(|e| e.to_string())?;
            *slot = f64::from_le_bytes(u64_buf);
        }
        let cell = Cell {
            diagonal: [c[0], c[1], c[2]],
            tilt: [c[3], c[4], c[5]],
        };
        r.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
        let n = u32::from_le_bytes(u32_buf) as usize;
        let is_strided = frame_idx.is_multiple_of(stride);
        let keep = is_strided && kept_total >= skip_kept;
        if is_strided {
            kept_total += 1;
        }
        let mut positions = if keep {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        if ver == FORMAT_V2_QUANT16 {
            let mut min_c = [0.0f64; 3];
            let mut span = [0.0f64; 3];
            let mut f32_buf = [0u8; 4];
            for a in 0..3 {
                r.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
                min_c[a] = f32::from_le_bytes(f32_buf) as f64;
                r.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
                span[a] = f32::from_le_bytes(f32_buf) as f64;
            }
            let mut u16_buf = [0u8; 2];
            for _ in 0..n {
                let mut p = [0.0f64; 3];
                for a in 0..3 {
                    r.read_exact(&mut u16_buf).map_err(|e| e.to_string())?;
                    if keep {
                        let q = u16::from_le_bytes(u16_buf) as f64;
                        p[a] = min_c[a] + (q / 65535.0) * span[a];
                    }
                }
                if keep {
                    positions.push(p);
                }
            }
        } else {
            let mut f32_buf = [0u8; 4];
            for _ in 0..n {
                let mut p = [0.0f64; 3];
                for coord in &mut p {
                    r.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
                    if keep {
                        *coord = f32::from_le_bytes(f32_buf) as f64;
                    }
                }
                if keep {
                    positions.push(p);
                }
            }
        }
        if keep {
            chunk.push(TrajFrame {
                topology_version,
                step,
                time_ps,
                cell,
                positions,
            });
            emitted_total += 1;
            if chunk.len() >= chunk_cap {
                on_chunk(&chunk)?;
                chunk.clear();
            }
        }
        frame_idx += 1;
    }
    if !chunk.is_empty() {
        on_chunk(&chunk)?;
    }
    Ok(emitted_total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dmtj_roundtrip_preserves_topology_versions_and_frames() {
        let path = std::env::temp_dir().join("dynamol_test_v1.dmtj");
        let f0 = TrajFrame {
            topology_version: 0,
            step: 0,
            time_ps: 0.0,
            cell: Cell {
                diagonal: [4.0, 4.0, 6.0],
                tilt: [0.0; 3],
            },
            positions: vec![[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]],
        };
        let f1 = TrajFrame {
            topology_version: 1,
            step: 10,
            time_ps: 0.02,
            cell: f0.cell,
            positions: vec![[1.1, 2.1, 3.1]],
        };
        {
            let mut w = TrajWriter::create(&path).unwrap();
            w.write_frame(&f0).unwrap();
            w.write_frame(&f1).unwrap();
            w.flush().unwrap();
        }
        let loaded = read_trajectory(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].topology_version, 0);
        assert_eq!(loaded[0].positions.len(), 2);
        assert_eq!(loaded[1].topology_version, 1);
        assert_eq!(loaded[1].positions.len(), 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dmtj_v2_compressed_halves_size_with_sub_angstrom_precision() {
        let p_v1 = std::env::temp_dir().join("dynamol_test_cmp_v1.dmtj");
        let p_v2 = std::env::temp_dir().join("dynamol_test_cmp_v2.dmtj");
        let pos: Vec<Vec3> = (0..2000)
            .map(|i| {
                let f = i as f64;
                [(f * 0.0051) % 10.0, (f * 0.0073) % 10.0, (f * 0.0097) % 12.0]
            })
            .collect();
        let frame = TrajFrame {
            topology_version: 0,
            step: 100,
            time_ps: 0.2,
            cell: Cell {
                diagonal: [10.0, 10.0, 12.0],
                tilt: [0.0; 3],
            },
            positions: pos.clone(),
        };
        {
            let mut w1 = TrajWriter::create(&p_v1).unwrap();
            w1.write_frame(&frame).unwrap();
            w1.flush().unwrap();
            let mut w2 = TrajWriter::create_compressed(&p_v2).unwrap();
            w2.write_frame(&frame).unwrap();
            w2.flush().unwrap();
        }
        let sz1 = std::fs::metadata(&p_v1).unwrap().len();
        let sz2 = std::fs::metadata(&p_v2).unwrap().len();
        assert!(sz2 * 100 <= sz1 * 52, "expected ~50% size: v1={sz1}, v2={sz2}");
        let loaded = read_trajectory(&p_v2).unwrap();
        assert_eq!(loaded.len(), 1);
        let max_err = loaded[0]
            .positions
            .iter()
            .zip(&pos)
            .flat_map(|(a, b)| [(a[0] - b[0]).abs(), (a[1] - b[1]).abs(), (a[2] - b[2]).abs()])
            .fold(0.0f64, f64::max);
        assert!(max_err < 2e-4, "max quantization error too large: {max_err}");
        let _ = std::fs::remove_file(&p_v1);
        let _ = std::fs::remove_file(&p_v2);
    }
}
