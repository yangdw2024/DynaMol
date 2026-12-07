//! Compact binary trajectory format (`DMTJ` v1) supporting topology-versioned segments
//! for M4 solvent evaporation and M5 OPV structural analysis.

use dynamol_core::{Cell, Vec3};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"DMTJ";
const FORMAT_VERSION: u32 = 1;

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
}

impl TrajWriter {
    pub fn create(path: &Path) -> Result<Self, String> {
        let f = File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&FORMAT_VERSION.to_le_bytes())
            .map_err(|e| e.to_string())?;
        Ok(Self { w })
    }

    pub fn write_frame(&mut self, frame: &TrajFrame) -> Result<(), String> {
        self.w
            .write_all(&frame.topology_version.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.w
            .write_all(&frame.step.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.w
            .write_all(&frame.time_ps.to_le_bytes())
            .map_err(|e| e.to_string())?;
        for &v in frame.cell.diagonal.iter().chain(frame.cell.tilt.iter()) {
            self.w
                .write_all(&v.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        let n = frame.positions.len() as u32;
        self.w
            .write_all(&n.to_le_bytes())
            .map_err(|e| e.to_string())?;
        for p in &frame.positions {
            for &coord in p {
                self.w
                    .write_all(&(coord as f32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        self.w.flush().map_err(|e| e.to_string())
    }
}

pub fn read_trajectory(path: &Path) -> Result<Vec<TrajFrame>, String> {
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| format!("truncated magic: {e}"))?;
    if &magic != MAGIC {
        return Err("invalid DMTJ trajectory magic".into());
    }
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
    let ver = u32::from_le_bytes(u32_buf);
    if ver != FORMAT_VERSION {
        return Err(format!("unsupported DMTJ version {ver}"));
    }

    let mut frames = Vec::new();
    let mut u64_buf = [0u8; 8];
    loop {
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
        let mut positions = Vec::with_capacity(n);
        let mut f32_buf = [0u8; 4];
        for _ in 0..n {
            let mut p = [0.0f64; 3];
            for coord in &mut p {
                r.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
                *coord = f32::from_le_bytes(f32_buf) as f64;
            }
            positions.push(p);
        }
        frames.push(TrajFrame {
            topology_version,
            step,
            time_ps,
            cell,
            positions,
        });
    }
    Ok(frames)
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
}
