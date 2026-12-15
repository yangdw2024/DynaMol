//! Clean-room pure-Rust reader for GROMACS XDR/XTC compressed trajectories (`magic = 1995` and `2023`).
//!
//! Supports both uncompressed small systems (`natoms <= 9`) and 3D integer-packed
//! compressed frames (`natoms > 9`), including large boxes (`> 0xFFFFFF` fallback),
//! triclinic box matrices, and fast seek-based striding without decompressing skipped frames.

use crate::traj::TrajFrame;
use dynamol_core::{Cell, Vec3};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const XTC_MAGIC_1995: i32 = 1995;
pub const XTC_MAGIC_2023: i32 = 2023;

const FIRSTIDX: usize = 9;
const MAGICINTS: [u32; 73] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203, 256,
    322, 406, 512, 645, 812, 1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192, 10321,
    13003, 16384, 20642, 26007, 32768, 41285, 52015, 65536, 82570, 104031, 131072, 165140, 208063,
    262144, 330280, 416127, 524287, 660561, 832255, 1048576, 1321122, 1664510, 2097152, 2642245,
    3329021, 4194304, 5284491, 6658042, 8388607, 10568983, 13316085, 16777216,
];

fn read_i32_be_opt<R: Read>(r: &mut R) -> Result<Option<i32>, String> {
    let mut buf = [0u8; 4];
    match r.read_exact(&mut buf) {
        Ok(()) => Ok(Some(i32::from_be_bytes(buf))),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(format!("XTC read error: {e}")),
    }
}

fn read_i32_be<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("truncated XTC i32: {e}"))?;
    Ok(i32::from_be_bytes(buf))
}

fn read_u32_be<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("truncated XTC u32: {e}"))?;
    Ok(u32::from_be_bytes(buf))
}

fn read_u64_be<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)
        .map_err(|e| format!("truncated XTC u64: {e}"))?;
    Ok(u64::from_be_bytes(buf))
}

fn read_f32_be<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("truncated XTC f32: {e}"))?;
    Ok(f32::from_be_bytes(buf))
}

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    lastbyte: u32,
    lastbits: u32,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            lastbyte: 0,
            lastbits: 0,
        }
    }

    #[inline]
    fn next_byte(&mut self) -> Result<u32, String> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| "XTC compressed bitstream truncated".to_string())?;
        self.pos += 1;
        Ok(b as u32)
    }

    fn receive_bits(&mut self, mut nbits: u32) -> Result<u32, String> {
        if nbits == 0 {
            return Ok(0);
        }
        if nbits > 32 {
            return Err(format!("invalid XTC bit width {nbits}"));
        }
        let mut num: u32 = 0;
        while nbits >= 8 {
            let b = self.next_byte()?;
            self.lastbyte = (self.lastbyte << 8) | b;
            let chunk = (self.lastbyte >> self.lastbits) & 0xFF;
            num |= chunk << (nbits - 8);
            nbits -= 8;
        }
        if nbits > 0 {
            if self.lastbits < nbits {
                let b = self.next_byte()?;
                self.lastbyte = (self.lastbyte << 8) | b;
                self.lastbits += 8;
            }
            self.lastbits -= nbits;
            let mask = (1u32 << nbits) - 1;
            num |= (self.lastbyte >> self.lastbits) & mask;
        }
        Ok(num)
    }

    fn receive_ints(&mut self, mut nbits: u32, sizes: [u32; 3]) -> Result<[i32; 3], String> {
        if nbits > 96 {
            return Err(format!("invalid XTC receive_ints bit width {nbits}"));
        }
        let mut val: u128 = 0;
        let mut shift = 0u32;
        while nbits >= 8 {
            let b = self.receive_bits(8)? as u128;
            val |= b << shift;
            shift += 8;
            nbits -= 8;
        }
        if nbits > 0 {
            let b = self.receive_bits(nbits)? as u128;
            val |= b << shift;
        }
        let s1 = sizes[1].max(1) as u128;
        let s2 = sizes[2].max(1) as u128;
        let n2 = (val % s2) as i32;
        val /= s2;
        let n1 = (val % s1) as i32;
        val /= s1;
        let n0 = val as i32;
        Ok([n0, n1, n2])
    }
}

fn sizeof_int(size: u32) -> u32 {
    let mut num = 1u64;
    let mut num_bits = 0u32;
    let target = size as u64;
    while target >= num && num_bits < 32 {
        num_bits += 1;
        num <<= 1;
    }
    num_bits
}

fn sizeof_ints(sizes: [u32; 3]) -> u32 {
    let prod = (sizes[0] as u128) * (sizes[1] as u128) * (sizes[2] as u128);
    if prod <= 1 {
        return 0;
    }
    128 - (prod - 1).leading_zeros()
}

/// Read all frames from a GROMACS `.xtc` file.
pub fn read_xtc(path: &Path) -> Result<Vec<TrajFrame>, String> {
    read_xtc_strided(path, 1, None)
}

/// Read frames from a GROMACS `.xtc` file keeping every `stride`-th frame up to `max_frames`.
/// Skipped frames are seeked past without decompressing their coordinate bitstreams.
pub fn read_xtc_strided(
    path: &Path,
    stride: usize,
    max_frames: Option<usize>,
) -> Result<Vec<TrajFrame>, String> {
    let mut frames = Vec::new();
    for_each_xtc_chunk(path, stride, 0, max_frames, 64, |chunk| {
        frames.extend_from_slice(chunk);
        Ok(())
    })?;
    Ok(frames)
}

/// Count how many frames in a GROMACS `.xtc` file match `stride` (up to `max_frames`)
/// without decompressing coordinate bitstreams.
pub fn count_xtc_frames_strided(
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
    let mut frame_idx = 0usize;
    let mut kept = 0usize;
    loop {
        if max_frames.is_some_and(|m| kept >= m) {
            break;
        }
        let Some(magic) = read_i32_be_opt(&mut r)? else {
            break;
        };
        if magic != XTC_MAGIC_1995 && magic != XTC_MAGIC_2023 {
            return Err(format!(
                "invalid XTC magic {magic} at frame {frame_idx} in {}",
                path.display()
            ));
        }
        let natoms_i = read_i32_be(&mut r)?;
        if natoms_i < 0 {
            return Err(format!("negative XTC atom count {natoms_i}"));
        }
        let natoms = natoms_i as usize;
        let _step_i = read_i32_be(&mut r)?;
        let _time_ps = read_f32_be(&mut r)?;
        for _ in 0..9 {
            let _ = read_f32_be(&mut r)?;
        }
        let lsize = read_i32_be(&mut r)?;
        if lsize != natoms_i {
            return Err(format!(
                "XTC coordinate size {lsize} mismatches natoms {natoms_i}"
            ));
        }
        if natoms <= 9 {
            let skip_bytes = (natoms as i64) * 12;
            let pos = r.seek(SeekFrom::Current(skip_bytes))
                .map_err(|e| format!("XTC seek failed: {e}"))?;
            if pos > file_len {
                return Err(format!("truncated XTC frame {frame_idx} in {}", path.display()));
            }
        } else {
            let _precision = read_f32_be(&mut r)?;
            for _ in 0..7 {
                let _ = read_i32_be(&mut r)?;
            }
            let nbytes: u64 = if magic == XTC_MAGIC_2023 {
                read_u64_be(&mut r)?
            } else {
                read_u32_be(&mut r)? as u64
            };
            let pad = (4 - (nbytes % 4)) % 4;
            let total_skip = nbytes
                .checked_add(pad)
                .ok_or_else(|| "XTC frame size overflow".to_string())?;
            let skip = i64::try_from(total_skip).map_err(|_| "XTC frame skip overflow")?;
            let pos = r.seek(SeekFrom::Current(skip))
                .map_err(|e| format!("XTC seek failed: {e}"))?;
            if pos > file_len {
                return Err(format!("truncated XTC frame {frame_idx} in {}", path.display()));
            }
        }
        if frame_idx.is_multiple_of(stride) {
            kept += 1;
        }
        frame_idx += 1;
    }
    Ok(kept)
}

/// Stream frames from a GROMACS `.xtc` file in bounded chunks of `chunk_size` frames,
/// keeping every `stride`-th frame (up to `max_frames` total kept frames) and skipping
/// the first `skip_kept` kept frames without decompressing them.
pub fn for_each_xtc_chunk<F>(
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
    let chunk_cap = chunk_size.max(1);
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut r = BufReader::new(f);
    let mut chunk = Vec::with_capacity(chunk_cap);
    let mut frame_idx = 0usize;
    let mut kept_total = 0usize;
    let mut emitted_total = 0usize;

    loop {
        if max_frames.is_some_and(|m| kept_total >= m) {
            break;
        }
        let Some(magic) = read_i32_be_opt(&mut r)? else {
            break;
        };
        if magic != XTC_MAGIC_1995 && magic != XTC_MAGIC_2023 {
            return Err(format!(
                "invalid XTC magic {magic} at frame {frame_idx} in {}",
                path.display()
            ));
        }
        let natoms_i = read_i32_be(&mut r)?;
        if natoms_i < 0 {
            return Err(format!("negative XTC atom count {natoms_i}"));
        }
        let natoms = natoms_i as usize;
        let step_i = read_i32_be(&mut r)?;
        let step = if step_i >= 0 { step_i as u64 } else { 0 };
        let time_ps = read_f32_be(&mut r)? as f64;

        let mut b = [0.0f64; 9];
        for slot in &mut b {
            *slot = read_f32_be(&mut r)? as f64;
        }
        let cell = Cell {
            diagonal: [b[0], b[4], b[8]],
            tilt: [b[3], b[6], b[7]],
        };

        let lsize = read_i32_be(&mut r)?;
        if lsize != natoms_i {
            return Err(format!(
                "XTC coordinate size {lsize} mismatches natoms {natoms_i}"
            ));
        }

        let is_strided = frame_idx.is_multiple_of(stride);
        let decode_this = is_strided && kept_total >= skip_kept;
        if is_strided {
            kept_total += 1;
        }
        if natoms <= 9 {
            if decode_this {
                let mut positions = Vec::with_capacity(natoms);
                for _ in 0..natoms {
                    let x = read_f32_be(&mut r)? as f64;
                    let y = read_f32_be(&mut r)? as f64;
                    let z = read_f32_be(&mut r)? as f64;
                    positions.push([x, y, z]);
                }
                chunk.push(TrajFrame {
                    topology_version: 0,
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
            } else {
                let skip_bytes = (natoms as i64) * 12;
                r.seek(SeekFrom::Current(skip_bytes))
                    .map_err(|e| format!("XTC seek failed: {e}"))?;
            }
            frame_idx += 1;
            continue;
        }

        let precision = read_f32_be(&mut r)?;
        if !precision.is_finite() || precision <= 0.0 {
            return Err(format!("invalid XTC precision {precision}"));
        }
        // Match GROMACS `xdr3dfcoord` single-precision inverse multiply (`(float)i * (1.0f / prec)`)
        let inv_prec = 1.0f32 / precision;

        let minint = [read_i32_be(&mut r)?, read_i32_be(&mut r)?, read_i32_be(&mut r)?];
        let maxint = [read_i32_be(&mut r)?, read_i32_be(&mut r)?, read_i32_be(&mut r)?];
        let smallidx_i = read_i32_be(&mut r)?;
        if smallidx_i < 0 || (smallidx_i as usize) >= MAGICINTS.len() {
            return Err(format!("invalid XTC smallidx {smallidx_i}"));
        }
        let mut smallidx = smallidx_i as usize;

        let nbytes: u64 = if magic == XTC_MAGIC_2023 {
            read_u64_be(&mut r)?
        } else {
            read_u32_be(&mut r)? as u64
        };
        let pad = (4 - (nbytes % 4)) % 4;

        let total_skip = nbytes
            .checked_add(pad)
            .ok_or_else(|| "XTC frame size overflow".to_string())?;
        let max_sane_nbytes = (natoms as u64).saturating_mul(16).saturating_add(4096);
        if nbytes > max_sane_nbytes {
            return Err(format!(
                "corrupt XTC frame byte length {nbytes} exceeds bound {max_sane_nbytes} for {natoms} atoms"
            ));
        }

        if !decode_this {
            let skip = i64::try_from(total_skip).map_err(|_| "XTC frame skip overflow")?;
            r.seek(SeekFrom::Current(skip))
                .map_err(|e| format!("XTC seek failed: {e}"))?;
            frame_idx += 1;
            continue;
        }

        let nbytes_usize = usize::try_from(nbytes).map_err(|_| "XTC frame too large")?;
        let mut payload = vec![0u8; nbytes_usize];
        r.read_exact(&mut payload)
            .map_err(|e| format!("truncated XTC bitstream at frame {frame_idx}: {e}"))?;
        if pad > 0 {
            let mut pad_buf = [0u8; 4];
            r.read_exact(&mut pad_buf[..(pad as usize)])
                .map_err(|e| format!("truncated XTC XDR padding at frame {frame_idx}: {e}"))?;
        }

        let positions = decode_compressed_coords(
            &payload,
            natoms,
            inv_prec,
            minint,
            maxint,
            &mut smallidx,
        )?;
        chunk.push(TrajFrame {
            topology_version: 0,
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
        frame_idx += 1;
    }

    if !chunk.is_empty() {
        on_chunk(&chunk)?;
    }
    Ok(emitted_total)
}

fn decode_compressed_coords(
    payload: &[u8],
    natoms: usize,
    inv_prec: f32,
    minint: [i32; 3],
    maxint: [i32; 3],
    smallidx: &mut usize,
) -> Result<Vec<Vec3>, String> {
    let mut sizeint = [0u32; 3];
    for d in 0..3 {
        let diff = (maxint[d] as i64) - (minint[d] as i64) + 1;
        if diff <= 0 || diff > u32::MAX as i64 {
            return Err("invalid XTC minint/maxint range".into());
        }
        sizeint[d] = diff as u32;
    }

    let large_box = (sizeint[0] | sizeint[1] | sizeint[2]) > 0x00FF_FFFF;
    let (bitsize, bitsizeint) = if large_box {
        (
            0u32,
            [
                sizeof_int(sizeint[0]),
                sizeof_int(sizeint[1]),
                sizeof_int(sizeint[2]),
            ],
        )
    } else {
        (sizeof_ints(sizeint), [0u32; 3])
    };

    let mut idx = (*smallidx).clamp(FIRSTIDX, MAGICINTS.len() - 1);
    let mut smaller = if idx > FIRSTIDX {
        (MAGICINTS[idx - 1] / 2) as i32
    } else {
        0
    };
    let mut smallnum = (MAGICINTS[idx] / 2) as i32;
    let mut sizesmall = [MAGICINTS[idx]; 3];

    let mut br = BitReader::new(payload);
    let mut positions = Vec::with_capacity(natoms);
    let mut run = 0usize;

    while positions.len() < natoms {
        let mut thiscoord = if large_box {
            [
                br.receive_bits(bitsizeint[0])? as i32,
                br.receive_bits(bitsizeint[1])? as i32,
                br.receive_bits(bitsizeint[2])? as i32,
            ]
        } else {
            br.receive_ints(bitsize, sizeint)?
        };
        for d in 0..3 {
            thiscoord[d] = thiscoord[d].wrapping_add(minint[d]);
        }

        let mut prevcoord = thiscoord;
        let flag = br.receive_bits(1)?;
        let mut is_smaller = 0i32;
        if flag == 1 {
            let raw = br.receive_bits(5)?;
            is_smaller = (raw % 3) as i32;
            run = (raw - (raw % 3)) as usize;
            is_smaller -= 1;
        }

        if run > 0 {
            let n_follow = run / 3;
            for k in 0..n_follow {
                if positions.len() >= natoms {
                    return Err("XTC compressed run exceeded atom count".into());
                }
                let mut tmpcoord = br.receive_ints(idx as u32, sizesmall)?;
                for d in 0..3 {
                    tmpcoord[d] = tmpcoord[d].wrapping_add(prevcoord[d].wrapping_sub(smallnum));
                }
                if k == 0 {
                    // Preserve GROMACS water/bonded pair interchange order so prevcoord holds anchor.
                    std::mem::swap(&mut tmpcoord, &mut prevcoord);
                    positions.push([
                        (prevcoord[0] as f32 * inv_prec) as f64,
                        (prevcoord[1] as f32 * inv_prec) as f64,
                        (prevcoord[2] as f32 * inv_prec) as f64,
                    ]);
                } else {
                    prevcoord = tmpcoord;
                }
                if positions.len() >= natoms {
                    return Err("XTC compressed run exceeded atom count".into());
                }
                positions.push([
                    (tmpcoord[0] as f32 * inv_prec) as f64,
                    (tmpcoord[1] as f32 * inv_prec) as f64,
                    (tmpcoord[2] as f32 * inv_prec) as f64,
                ]);
            }
        } else {
            positions.push([
                (thiscoord[0] as f32 * inv_prec) as f64,
                (thiscoord[1] as f32 * inv_prec) as f64,
                (thiscoord[2] as f32 * inv_prec) as f64,
            ]);
        }

        let next_idx = (idx as i32 + is_smaller).clamp(FIRSTIDX as i32, (MAGICINTS.len() - 1) as i32)
            as usize;
        if next_idx != idx {
            idx = next_idx;
            if is_smaller < 0 {
                smallnum = smaller;
                smaller = if idx > FIRSTIDX {
                    (MAGICINTS[idx - 1] / 2) as i32
                } else {
                    0
                };
            } else if is_smaller > 0 {
                smaller = smallnum;
                smallnum = (MAGICINTS[idx] / 2) as i32;
            }
            sizesmall = [MAGICINTS[idx]; 3];
        }
    }

    *smallidx = idx;
    Ok(positions)
}

struct BitWriter {
    buf: Vec<u8>,
    cur: u32,
    bits: u32,
}

impl BitWriter {
    #[allow(dead_code)]
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    #[allow(dead_code)]
    fn finish(mut self) -> Vec<u8> {
        self.flush_bits();
        self.buf
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.cur = 0;
        self.bits = 0;
    }

    #[inline]
    fn send_bits(&mut self, mut nbits: u32, val: u32) {
        while nbits >= 8 {
            nbits -= 8;
            let byte = (val >> nbits) & 0xFF;
            self.cur = (self.cur << 8) | byte;
            self.buf.push(((self.cur >> self.bits) & 0xFF) as u8);
        }
        if nbits > 0 {
            let mask = (1u32 << nbits) - 1;
            self.cur = (self.cur << nbits) | (val & mask);
            self.bits += nbits;
            if self.bits >= 8 {
                self.bits -= 8;
                self.buf.push(((self.cur >> self.bits) & 0xFF) as u8);
            }
        }
    }

    #[inline]
    fn send_ints(&mut self, mut nbits: u32, sizes: [u32; 3], nums: [i32; 3]) {
        let mut val: u128 = ((nums[0] as u128) * (sizes[1] as u128) + (nums[1] as u128))
            * (sizes[2] as u128)
            + (nums[2] as u128);
        while nbits >= 8 {
            self.send_bits(8, (val & 0xFF) as u32);
            val >>= 8;
            nbits -= 8;
        }
        if nbits > 0 {
            self.send_bits(nbits, (val & ((1u128 << nbits) - 1)) as u32);
        }
    }

    fn flush_bits(&mut self) {
        if self.bits > 0 {
            self.buf.push(((self.cur << (8 - self.bits)) & 0xFF) as u8);
            self.bits = 0;
        }
    }
}

/// Pure-Rust GROMACS `.xtc` (XDR / 1995 compressed 3DFCOORD) trajectory writer.
/// Uses reusable scratch buffers and single whole-frame serialization to prevent partial frames.
pub struct XtcWriter {
    w: BufWriter<File>,
    precision: f32,
    qcoords: Vec<[i32; 3]>,
    bw: BitWriter,
    frame_buf: Vec<u8>,
}

impl XtcWriter {
    /// Creates an `.xtc` writer using the standard GROMACS default precision (`1000.0`, 0.001 nm).
    pub fn create(path: &Path) -> Result<Self, String> {
        Self::create_with_precision(path, 1000.0)
    }

    /// Creates an `.xtc` writer with a custom precision factor (e.g. `1000.0` for 0.001 nm).
    pub fn create_with_precision(path: &Path, precision: f32) -> Result<Self, String> {
        if !precision.is_finite() || precision <= 0.0 {
            return Err(format!("invalid XTC precision {precision}"));
        }
        let f = File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        Ok(Self {
            w: BufWriter::with_capacity(256 * 1024, f),
            precision,
            qcoords: Vec::new(),
            bw: BitWriter {
                buf: Vec::new(),
                cur: 0,
                bits: 0,
            },
            frame_buf: Vec::new(),
        })
    }

    /// Opens an existing `.xtc` file for appending frames (or creates it if missing/empty).
    pub fn open_append(path: &Path) -> Result<Self, String> {
        Self::open_append_with_precision(path, 1000.0)
    }

    /// Opens an existing `.xtc` file for appending frames with custom precision (or creates it if missing/empty).
    pub fn open_append_with_precision(path: &Path, precision: f32) -> Result<Self, String> {
        if !precision.is_finite() || precision <= 0.0 {
            return Err(format!("invalid XTC precision {precision}"));
        }
        if path.exists() {
            let meta = std::fs::metadata(path)
                .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
            if meta.len() > 0 {
                let mut rf = File::open(path)
                    .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
                let mut hdr = [0u8; 4];
                rf.read_exact(&mut hdr)
                    .map_err(|e| format!("cannot read XTC header {}: {e}", path.display()))?;
                let magic = i32::from_be_bytes(hdr);
                if magic != XTC_MAGIC_1995 && magic != XTC_MAGIC_2023 {
                    return Err(format!(
                        "cannot append to {}: invalid XTC magic {magic}",
                        path.display()
                    ));
                }
                let f = OpenOptions::new()
                    .append(true)
                    .open(path)
                    .map_err(|e| format!("cannot append {}: {e}", path.display()))?;
                return Ok(Self {
                    w: BufWriter::with_capacity(256 * 1024, f),
                    precision,
                    qcoords: Vec::new(),
                    bw: BitWriter {
                        buf: Vec::new(),
                        cur: 0,
                        bits: 0,
                    },
                    frame_buf: Vec::new(),
                });
            }
        }
        Self::create_with_precision(path, precision)
    }

    pub fn write_frame(&mut self, frame: &TrajFrame) -> Result<(), String> {
        let natoms = frame.positions.len();
        let natoms_i =
            i32::try_from(natoms).map_err(|_| "XTC atom count exceeds i32::MAX".to_string())?;
        let step_i = (frame.step.min(i32::MAX as u64)) as i32;

        self.frame_buf.clear();
        self.frame_buf.extend_from_slice(&XTC_MAGIC_1995.to_be_bytes());
        self.frame_buf.extend_from_slice(&natoms_i.to_be_bytes());
        self.frame_buf.extend_from_slice(&step_i.to_be_bytes());
        self.frame_buf
            .extend_from_slice(&(frame.time_ps as f32).to_be_bytes());

        // Row-major GROMACS box vectors: v1=(ax,0,0), v2=(bx,by,0), v3=(cx,cy,cz)
        let box_mat = [
            frame.cell.diagonal[0] as f32,
            0.0f32,
            0.0f32,
            frame.cell.tilt[0] as f32,
            frame.cell.diagonal[1] as f32,
            0.0f32,
            frame.cell.tilt[1] as f32,
            frame.cell.tilt[2] as f32,
            frame.cell.diagonal[2] as f32,
        ];
        for v in box_mat {
            self.frame_buf.extend_from_slice(&v.to_be_bytes());
        }

        // Coordinate size header (lsize == natoms)
        self.frame_buf.extend_from_slice(&natoms_i.to_be_bytes());

        if natoms <= 9 {
            for p in &frame.positions {
                for &coord in p {
                    self.frame_buf
                        .extend_from_slice(&(coord as f32).to_be_bytes());
                }
            }
            return self.w.write_all(&self.frame_buf).map_err(|e| e.to_string());
        }

        let prec_f64 = self.precision as f64;
        self.qcoords.clear();
        self.qcoords.reserve(natoms.saturating_sub(self.qcoords.capacity()));
        let mut minint = [i32::MAX; 3];
        let mut maxint = [i32::MIN; 3];
        for p in &frame.positions {
            let mut c = [0i32; 3];
            for d in 0..3 {
                let scaled = (p[d] * prec_f64).round();
                if !scaled.is_finite()
                    || scaled < (i32::MIN as f64 / 2.0)
                    || scaled > (i32::MAX as f64 / 2.0)
                {
                    return Err(format!(
                        "XTC coordinate out of range at axis {d}: {}",
                        p[d]
                    ));
                }
                let iv = scaled as i32;
                c[d] = iv;
                if iv < minint[d] {
                    minint[d] = iv;
                }
                if iv > maxint[d] {
                    maxint[d] = iv;
                }
            }
            self.qcoords.push(c);
        }

        let mut sizeint = [0u32; 3];
        for d in 0..3 {
            let span = (maxint[d] as i64) - (minint[d] as i64) + 1;
            if span <= 0 || span > u32::MAX as i64 {
                return Err("XTC coordinate span overflow".into());
            }
            sizeint[d] = span as u32;
        }

        let large_box = (sizeint[0] | sizeint[1] | sizeint[2]) > 0x00FF_FFFF;
        let (bitsize, bitsizeint) = if large_box {
            (
                0u32,
                [
                    sizeof_int(sizeint[0]),
                    sizeof_int(sizeint[1]),
                    sizeof_int(sizeint[2]),
                ],
            )
        } else {
            (sizeof_ints(sizeint), [0u32; 3])
        };

        // Pick a balanced initial smallidx (~256 integer span = 0.256 nm at prec=1000)
        let init_smallidx = 24usize.clamp(FIRSTIDX, MAGICINTS.len() - 1);
        encode_compressed_coords_into(
            &self.qcoords,
            minint,
            sizeint,
            large_box,
            bitsize,
            bitsizeint,
            init_smallidx,
            &mut self.bw,
        );
        let nbytes = u32::try_from(self.bw.buf.len())
            .map_err(|_| "XTC compressed frame exceeds u32::MAX bytes".to_string())?;
        let pad = ((4 - (nbytes % 4)) % 4) as usize;

        self.frame_buf
            .extend_from_slice(&self.precision.to_be_bytes());
        for v in minint {
            self.frame_buf.extend_from_slice(&v.to_be_bytes());
        }
        for v in maxint {
            self.frame_buf.extend_from_slice(&v.to_be_bytes());
        }
        self.frame_buf
            .extend_from_slice(&(init_smallidx as i32).to_be_bytes());
        self.frame_buf.extend_from_slice(&nbytes.to_be_bytes());
        self.frame_buf.extend_from_slice(&self.bw.buf);
        if pad > 0 {
            let zeros = [0u8; 4];
            self.frame_buf.extend_from_slice(&zeros[..pad]);
        }
        self.w.write_all(&self.frame_buf).map_err(|e| e.to_string())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        self.w.flush().map_err(|e| e.to_string())
    }
}

impl Drop for XtcWriter {
    fn drop(&mut self) {
        let _ = self.w.flush();
    }
}

fn delta_fits(a: [i32; 3], b: [i32; 3], limit: i32) -> bool {
    let lim = limit as i64;
    for d in 0..3 {
        let diff = (a[d] as i64) - (b[d] as i64);
        if diff.abs() >= lim {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn encode_compressed_coords_into(
    coords: &[[i32; 3]],
    minint: [i32; 3],
    sizeint: [u32; 3],
    large_box: bool,
    bitsize: u32,
    bitsizeint: [u32; 3],
    init_smallidx: usize,
    bw: &mut BitWriter,
) {
    let natoms = coords.len();
    bw.reset();
    let mut idx = init_smallidx.clamp(FIRSTIDX, MAGICINTS.len() - 1);
    let mut smallnum = (MAGICINTS[idx] / 2) as i32;
    let mut smaller = if idx > FIRSTIDX {
        (MAGICINTS[idx - 1] / 2) as i32
    } else {
        0
    };
    let mut sizesmall = [MAGICINTS[idx]; 3];
    let mut prev_run = 0usize;

    let mut i = 0usize;
    while i < natoms {
        let mut n_follow = 0usize;
        let mut deltas = [[0i32; 3]; 8];
        let mut all_smaller = true;

        if i + 1 < natoms && delta_fits(coords[i], coords[i + 1], smallnum) {
            // k = 0: anchor is coords[i+1], first delta is coords[i] - coords[i+1]
            deltas[0] = [
                coords[i][0] - coords[i + 1][0],
                coords[i][1] - coords[i + 1][1],
                coords[i][2] - coords[i + 1][2],
            ];
            if !delta_fits(coords[i], coords[i + 1], smaller) {
                all_smaller = false;
            }
            n_follow = 1;
            let mut prev_c = coords[i];
            while n_follow < 8 && (i + 1 + n_follow) < natoms {
                let nxt = coords[i + 1 + n_follow];
                if delta_fits(nxt, prev_c, smallnum) {
                    deltas[n_follow] = [
                        nxt[0] - prev_c[0],
                        nxt[1] - prev_c[1],
                        nxt[2] - prev_c[2],
                    ];
                    if !delta_fits(nxt, prev_c, smaller) {
                        all_smaller = false;
                    }
                    prev_c = nxt;
                    n_follow += 1;
                } else {
                    break;
                }
            }
        }

        let run = n_follow * 3;
        let anchor = if n_follow > 0 {
            coords[i + 1]
        } else {
            coords[i]
        };
        let rel = [
            anchor[0] - minint[0],
            anchor[1] - minint[1],
            anchor[2] - minint[2],
        ];
        if large_box {
            bw.send_bits(bitsizeint[0], rel[0] as u32);
            bw.send_bits(bitsizeint[1], rel[1] as u32);
            bw.send_bits(bitsizeint[2], rel[2] as u32);
        } else {
            bw.send_ints(bitsize, sizeint, rel);
        }

        let is_smaller: i32 = if n_follow > 0 && all_smaller && idx > FIRSTIDX {
            -1
        } else if n_follow == 0
            && i + 1 < natoms
            && idx + 1 < MAGICINTS.len()
            && !delta_fits(coords[i], coords[i + 1], smallnum)
        {
            1
        } else {
            0
        };

        if run != prev_run || is_smaller != 0 {
            bw.send_bits(1, 1);
            let raw = (run as u32) + ((is_smaller + 1) as u32);
            bw.send_bits(5, raw);
            prev_run = run;
        } else {
            bw.send_bits(1, 0);
        }

        for delta in deltas.iter().take(n_follow) {
            let shifted = [
                delta[0] + smallnum,
                delta[1] + smallnum,
                delta[2] + smallnum,
            ];
            bw.send_ints(idx as u32, sizesmall, shifted);
        }

        let next_idx =
            (idx as i32 + is_smaller).clamp(FIRSTIDX as i32, (MAGICINTS.len() - 1) as i32) as usize;
        if next_idx != idx {
            idx = next_idx;
            if is_smaller < 0 {
                smallnum = smaller;
                smaller = if idx > FIRSTIDX {
                    (MAGICINTS[idx - 1] / 2) as i32
                } else {
                    0
                };
            } else if is_smaller > 0 {
                smaller = smallnum;
                smallnum = (MAGICINTS[idx] / 2) as i32;
            }
            sizesmall = [MAGICINTS[idx]; 3];
        }

        i += n_follow + 1;
    }

    bw.flush_bits();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_be_i32(buf: &mut Vec<u8>, v: i32) {
        buf.extend_from_slice(&v.to_be_bytes());
    }

    fn write_be_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_be_bytes());
    }

    fn build_uncompressed_xtc_frame(
        magic: i32,
        step: i32,
        time: f32,
        box_mat: [f32; 9],
        coords: &[[f32; 3]],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        write_be_i32(&mut out, magic);
        write_be_i32(&mut out, coords.len() as i32);
        write_be_i32(&mut out, step);
        write_be_f32(&mut out, time);
        for &b in &box_mat {
            write_be_f32(&mut out, b);
        }
        write_be_i32(&mut out, coords.len() as i32);
        for c in coords {
            write_be_f32(&mut out, c[0]);
            write_be_f32(&mut out, c[1]);
            write_be_f32(&mut out, c[2]);
        }
        out
    }

    #[test]
    fn xtc_uncompressed_small_frames_and_stride_work() {
        let path = std::env::temp_dir().join("dynamol_test_small.xtc");
        let box0 = [4.0f32, 0.0, 0.0, 0.5, 4.2, 0.0, 0.2, 0.3, 6.0];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&build_uncompressed_xtc_frame(
            XTC_MAGIC_1995,
            0,
            0.0,
            box0,
            &[[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]],
        ));
        bytes.extend_from_slice(&build_uncompressed_xtc_frame(
            XTC_MAGIC_2023,
            10,
            0.02,
            box0,
            &[[0.4, 0.5, 0.6], [1.4, 1.5, 1.6]],
        ));
        bytes.extend_from_slice(&build_uncompressed_xtc_frame(
            XTC_MAGIC_1995,
            20,
            0.04,
            box0,
            &[[0.7, 0.8, 0.9], [1.7, 1.8, 1.9]],
        ));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&bytes).unwrap();
        }

        let all = read_xtc(&path).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[1].step, 10);
        assert!((all[1].time_ps - 0.02).abs() < 1e-6);
        assert!((all[0].cell.diagonal[0] - 4.0).abs() < 1e-6);
        assert!((all[0].cell.tilt[0] - 0.5).abs() < 1e-6);
        assert!((all[0].cell.tilt[1] - 0.2).abs() < 1e-6);
        assert!((all[0].cell.tilt[2] - 0.3).abs() < 1e-6);
        assert!((all[2].positions[1][2] - 1.9).abs() < 1e-6);

        let strided = read_xtc_strided(&path, 2, Some(2)).unwrap();
        assert_eq!(strided.len(), 2);
        assert_eq!(strided[0].step, 0);
        assert_eq!(strided[1].step, 20);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn xtc_rejects_invalid_magic_cleanly() {
        let path = std::env::temp_dir().join("dynamol_test_bad_magic.xtc");
        std::fs::write(&path, b"BADX").unwrap();
        let err = read_xtc(&path).unwrap_err();
        assert!(err.contains("invalid XTC magic"), "unexpected err: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn xtc_writer_roundtrip_triclinic_and_large_atom_count() {
        let path = std::env::temp_dir().join("dynamol_test_writer_roundtrip.xtc");
        let cell = Cell {
            diagonal: [6.0, 5.5, 4.8],
            tilt: [1.5, 0.9, 1.1],
        };
        let mut pos0 = Vec::with_capacity(64);
        let mut pos1 = Vec::with_capacity(64);
        for k in 0..64 {
            let kf = k as f64;
            // Mix clustered bonded atoms (small deltas) and distant jumps (large deltas)
            let x = if k % 7 == 0 {
                (kf * 0.73) % 5.5
            } else {
                1.0 + 0.09 * ((k % 7) as f64)
            };
            let y = 2.0 + 0.07 * ((k % 11) as f64) + (k / 11) as f64 * 0.65;
            let z = 0.5 + 0.06 * kf;
            pos0.push([x, y, z]);
            pos1.push([x + 0.123, y - 0.045, z + 0.089]);
        }
        let frames_in = vec![
            TrajFrame {
                topology_version: 0,
                step: 0,
                time_ps: 0.0,
                cell,
                positions: pos0.clone(),
            },
            TrajFrame {
                topology_version: 0,
                step: 100,
                time_ps: 0.2,
                cell,
                positions: pos1.clone(),
            },
        ];
        {
            let mut w = XtcWriter::create(&path).unwrap();
            for f in &frames_in {
                w.write_frame(f).unwrap();
            }
            w.flush().unwrap();
        }
        let decoded = read_xtc(&path).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].step, 0);
        assert_eq!(decoded[1].step, 100);
        assert!((decoded[1].time_ps - 0.2).abs() < 1e-6);
        for d in 0..3 {
            assert!((decoded[0].cell.diagonal[d] - cell.diagonal[d]).abs() < 1e-5);
            assert!((decoded[0].cell.tilt[d] - cell.tilt[d]).abs() < 1e-5);
        }
        for (a, b) in decoded[0].positions.iter().zip(pos0.iter()) {
            for d in 0..3 {
                assert!(
                    (a[d] - b[d]).abs() <= 0.0011,
                    "frame0 diff too large: {} vs {}",
                    a[d],
                    b[d]
                );
            }
        }
        for (a, b) in decoded[1].positions.iter().zip(pos1.iter()) {
            for d in 0..3 {
                assert!(
                    (a[d] - b[d]).abs() <= 0.0011,
                    "frame1 diff too large: {} vs {}",
                    a[d],
                    b[d]
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn xtc_compressed_2023_persistent_run_and_padding_roundtrip() {
        let natoms = 10usize;
        let minint = [100, 200, 300];
        let maxint = [500, 600, 700];
        let sizeint = [401u32, 401u32, 401u32];
        let bitsize = sizeof_ints(sizeint);
        let smallidx = 15usize; // MAGICINTS[15] = 32, smallnum = 16
        let sizesmall = [MAGICINTS[smallidx]; 3];
        let smallnum = (MAGICINTS[smallidx] / 2) as i32;

        // Encode 10 atoms using:
        // - 1 isolated atom (flag=0, run=0)
        // - 1 run=3 block (k=0 swap -> atoms 1,2)
        // - 1 flag=0 block reusing persistent run=3 (atoms 3,4)
        // - 1 run=0 (flag=1, raw=1) single atom (atom 5)
        // - 1 run=9 block (k=0 swap + 2 follow -> atoms 6,7,8,9)
        let mut bw = BitWriter::new();
        // Atom 0: [120, 220, 320], flag=0
        bw.send_ints(bitsize, sizeint, [20, 20, 20]);
        bw.send_bits(1, 0);
        // Anchor for atoms (1,2): sent is atom2=[140,240,340], delta is atom1-atom2=[-2,1,-3]
        bw.send_ints(bitsize, sizeint, [40, 40, 40]);
        bw.send_bits(1, 1);
        bw.send_bits(5, 4); // raw=4 => run=3, is_smaller=0
        bw.send_ints(
            smallidx as u32,
            sizesmall,
            [smallnum - 2, smallnum + 1, smallnum - 3],
        );
        // Reuse persistent run=3 via flag=0 for atoms (3,4)
        bw.send_ints(bitsize, sizeint, [80, 80, 80]);
        bw.send_bits(1, 0);
        bw.send_ints(
            smallidx as u32,
            sizesmall,
            [smallnum + 3, smallnum - 4, smallnum + 2],
        );
        // Atom 5: flag=1, raw=1 => run=0
        bw.send_ints(bitsize, sizeint, [90, 90, 90]);
        bw.send_bits(1, 1);
        bw.send_bits(5, 1);
        // Atoms 6..9: run=9 (k=0..3..6 => emits prev(6)=[201,302,399], tmp(7)=[200,300,400], 8=[202,300,398], 9=[200,301,397])
        bw.send_ints(bitsize, sizeint, [100, 100, 100]);
        bw.send_bits(1, 1);
        bw.send_bits(5, 10); // raw=10 => run=9, is_smaller=0
        bw.send_ints(
            smallidx as u32,
            sizesmall,
            [smallnum + 1, smallnum + 2, smallnum - 1],
        );
        bw.send_ints(
            smallidx as u32,
            sizesmall,
            [smallnum + 1, smallnum - 2, smallnum - 1],
        );
        bw.send_ints(
            smallidx as u32,
            sizesmall,
            [smallnum - 2, smallnum + 1, smallnum - 1],
        );
        let payload = bw.finish();

        let mut frame = Vec::new();
        write_be_i32(&mut frame, XTC_MAGIC_2023);
        write_be_i32(&mut frame, natoms as i32);
        write_be_i32(&mut frame, 42);
        write_be_f32(&mut frame, 1.5);
        for &b in &[5.0f32, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0] {
            write_be_f32(&mut frame, b);
        }
        write_be_i32(&mut frame, natoms as i32);
        write_be_f32(&mut frame, 1000.0);
        for &v in &minint {
            write_be_i32(&mut frame, v);
        }
        for &v in &maxint {
            write_be_i32(&mut frame, v);
        }
        write_be_i32(&mut frame, smallidx as i32);
        frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        frame.extend_from_slice(&payload);
        let pad = (4 - (payload.len() % 4)) % 4;
        frame.extend(std::iter::repeat_n(0u8, pad));

        let path = std::env::temp_dir().join("dynamol_test_compressed_2023.xtc");
        std::fs::write(&path, &frame).unwrap();
        let frames = read_xtc(&path).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].step, 42);
        let p = &frames[0].positions;
        assert_eq!(p.len(), 10);
        let expected_int: [[i32; 3]; 10] = [
            [120, 220, 320],
            [138, 241, 337],
            [140, 240, 340],
            [183, 276, 382],
            [180, 280, 380],
            [190, 290, 390],
            [201, 302, 399],
            [200, 300, 400],
            [202, 300, 398],
            [200, 301, 397],
        ];
        let inv_f32 = 1.0f32 / 1000.0f32;
        for (actual, exp) in p.iter().zip(&expected_int) {
            for a in 0..3 {
                let gmx_xdr_val = ((exp[a] as f32) * inv_f32) as f64;
                assert!(
                    (actual[a] - gmx_xdr_val).abs() < 1e-12
                        && (actual[a] - (exp[a] as f64) * 0.001).abs() < 1e-6,
                    "got {:?}, expected {:?}",
                    actual,
                    exp
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
