#[cfg(windows)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;

    unsafe extern "system" {
        fn CreateFileMappingW(
            hFile: *mut c_void,
            lpAttributes: *mut c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }

    pub struct MmapRegion {
        pub ptr: *mut u8,
        #[allow(dead_code)]
        pub len: usize,
        map_handle: *mut c_void,
        _file: File,
    }

    impl MmapRegion {
        pub fn map_rw(file: File, len: usize) -> Result<Self, String> {
            let raw = file.as_raw_handle();
            let hi = ((len as u64) >> 32) as u32;
            let lo = (len as u64 & 0xFFFF_FFFF) as u32;
            let mh = unsafe {
                CreateFileMappingW(
                    raw,
                    std::ptr::null_mut(),
                    PAGE_READWRITE,
                    hi,
                    lo,
                    std::ptr::null(),
                )
            };
            if mh.is_null() {
                return Err("CreateFileMappingW failed for ML/MM shared memory".into());
            }
            let ptr = unsafe { MapViewOfFile(mh, FILE_MAP_ALL_ACCESS, 0, 0, len) };
            if ptr.is_null() {
                unsafe { CloseHandle(mh) };
                return Err("MapViewOfFile failed for ML/MM shared memory".into());
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                len,
                map_handle: mh,
                _file: file,
            })
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                UnmapViewOfFile(self.ptr as *const c_void);
                CloseHandle(self.map_handle);
            }
        }
    }
}

#[cfg(unix)]
mod os_mmap {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    pub struct MmapRegion {
        pub ptr: *mut u8,
        pub len: usize,
        _file: File,
    }

    impl MmapRegion {
        pub fn map_rw(file: File, len: usize) -> Result<Self, String> {
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr.is_null() || (ptr as isize) == -1 {
                return Err("mmap failed for ML/MM shared memory".into());
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                len,
                _file: file,
            })
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

/// Zero-copy shared-memory IPC external force provider communicating with `MLMMForceServer`.
/// Supports SHM ABI v1 (mechanical embedding) and v2 (dynamic electrostatic embedding with
/// MM environment coordinates/charges and reaction force writeback).
pub struct ShmExternalForce {
    name: String,
    abi_version: u32,
    subset: Vec<usize>,
    pos_off: usize,
    frc_off: usize,
    v2_off: usize,
    max_env: usize,
    env_cutoff: Option<f64>,
    env_idx_off: usize,
    env_pos_off: usize,
    env_q_off: usize,
    env_frc_off: usize,
    v3_off: usize,
    pme_phi_off: usize,
    pme_efield_off: usize,
    ml_q_off: Option<usize>,
    timeout_ms: u64,
    region: os_mmap::MmapRegion,
    req_seq: AtomicU32,
    last_ml_charges: Mutex<Option<Vec<f64>>>,
    call_lock: Mutex<()>,
}

unsafe impl Send for ShmExternalForce {}
unsafe impl Sync for ShmExternalForce {}

impl ShmExternalForce {
    pub fn layout_offsets(n_subset: usize) -> (usize, usize, usize) {
        let idx_off = 152usize;
        let idx_bytes = (n_subset * 4 + 7) & !7;
        let pos_off = idx_off + idx_bytes;
        let frc_off = pos_off + 24 * n_subset;
        let total = frc_off + 24 * n_subset;
        (pos_off, frc_off, total)
    }

    /// Return SHM ABI v2 byte offsets:
    /// `(pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, total_v2)`.
    #[allow(clippy::type_complexity)]
    pub fn layout_offsets_v2(
        n_subset: usize,
        max_env: usize,
    ) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        let (pos_off, frc_off, v2_off) = Self::layout_offsets(n_subset);
        // v2 header at v2_off: max_env (u32), n_env (u32), env_cutoff_nm (f64) => 16 bytes
        let env_idx_off = v2_off + 16;
        let env_idx_bytes = (max_env * 4 + 7) & !7;
        let env_pos_off = env_idx_off + env_idx_bytes;
        let env_q_off = env_pos_off + 24 * max_env;
        let env_frc_off = env_q_off + 8 * max_env;
        let total_v2 = env_frc_off + 24 * max_env;
        (
            pos_off,
            frc_off,
            v2_off,
            env_idx_off,
            env_pos_off,
            env_q_off,
            env_frc_off,
            total_v2,
        )
    }

    /// Return SHM ABI v3 byte offsets:
    /// `(pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, v3_off, pme_phi_off, pme_efield_off, total_v3)`.
    #[allow(clippy::type_complexity)]
    pub fn layout_offsets_v3(
        n_subset: usize,
        max_env: usize,
    ) -> (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) {
        let (pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, total_v2) =
            Self::layout_offsets_v2(n_subset, max_env);
        let v3_off = total_v2;
        // v3 header at v3_off: has_pme (u32), reserved (u32) => 8 bytes
        let pme_phi_off = v3_off + 8;
        let pme_efield_off = pme_phi_off + 8 * n_subset;
        let total_v3 = pme_efield_off + 24 * n_subset;
        (
            pos_off,
            frc_off,
            v2_off,
            env_idx_off,
            env_pos_off,
            env_q_off,
            env_frc_off,
            v3_off,
            pme_phi_off,
            pme_efield_off,
            total_v3,
        )
    }

    pub fn open(shm_path: &Path, subset: Vec<usize>, timeout_ms: u64) -> Result<Self, String> {
        let n = subset.len();
        if n == 0 {
            return Err("ShmExternalForce requires non-empty subset".into());
        }
        let (pos_off, frc_off, total_v1) = Self::layout_offsets(n);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(shm_path)
            .map_err(|e| format!("open ML/MM shm '{}' failed: {e}", shm_path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        let file_len = meta.len() as usize;
        if file_len < total_v1 {
            return Err(format!(
                "ML/MM shm '{}' too small ({file_len} < {total_v1} bytes for {n} atoms)",
                shm_path.display()
            ));
        }
        let region = os_mmap::MmapRegion::map_rw(file, file_len)?;
        let magic = unsafe { *(region.ptr as *const u64) };
        let abi = unsafe { *(region.ptr.add(8) as *const u32) };
        let shm_n = unsafe { *(region.ptr.add(12) as *const u32) } as usize;
        if magic != SHM_MLMM_MAGIC {
            return Err(format!("ML/MM shm magic mismatch: 0x{magic:016x}"));
        }
        if abi != EXTERNAL_FORCE_ABI_VERSION
            && abi != EXTERNAL_FORCE_SHM_ABI_V2
            && abi != EXTERNAL_FORCE_SHM_ABI_V3
        {
            return Err(format!(
                "ML/MM shm ABI mismatch: got {abi}, expected {EXTERNAL_FORCE_ABI_VERSION}, {EXTERNAL_FORCE_SHM_ABI_V2}, or {EXTERNAL_FORCE_SHM_ABI_V3}"
            ));
        }
        if shm_n != n {
            return Err(format!(
                "ML/MM shm n_subset mismatch: shm has {shm_n}, CLI subset has {n}"
            ));
        }

        let (v2_off, max_env, env_cutoff, env_idx_off, env_pos_off, env_q_off, env_frc_off, v3_off, pme_phi_off, pme_efield_off, ml_q_off) =
            if abi >= EXTERNAL_FORCE_SHM_ABI_V2 {
                if file_len < total_v1 + 16 {
                    return Err(format!(
                        "ML/MM shm v{abi} '{}' truncated before v2 header ({file_len} < {})",
                        shm_path.display(),
                        total_v1 + 16
                    ));
                }
                let max_env = unsafe { *(region.ptr.add(total_v1) as *const u32) } as usize;
                let rc = unsafe { *(region.ptr.add(total_v1 + 8) as *const f64) };
                if !rc.is_finite() || rc < 0.0 {
                    return Err(format!("ML/MM shm v{abi} invalid env_cutoff_nm: {rc}"));
                }
                let (_, _, v2_off, e_idx, e_pos, e_q, e_frc, total_v2) =
                    Self::layout_offsets_v2(n, max_env);
                if file_len < total_v2 {
                    return Err(format!(
                        "ML/MM shm v{abi} '{}' too small ({file_len} < {total_v2} bytes for n_subset={n}, max_env={max_env})",
                        shm_path.display()
                    ));
                }
                if abi == EXTERNAL_FORCE_SHM_ABI_V3 {
                    let (_, _, _, _, _, _, _, v3_off, pme_phi_off, pme_efield_off, total_v3) =
                        Self::layout_offsets_v3(n, max_env);
                    if file_len < total_v3 {
                        return Err(format!(
                            "ML/MM shm v3 '{}' too small ({file_len} < {total_v3} bytes for n_subset={n}, max_env={max_env})",
                            shm_path.display()
                        ));
                    }
                    let ml_q_off = if file_len >= total_v3 + 8 * n {
                        Some(total_v3)
                    } else {
                        None
                    };
                    (v2_off, max_env, Some(rc), e_idx, e_pos, e_q, e_frc, v3_off, pme_phi_off, pme_efield_off, ml_q_off)
                } else {
                    (v2_off, max_env, Some(rc), e_idx, e_pos, e_q, e_frc, 0, 0, 0, None)
                }
            } else {
                (total_v1, 0, None, 0, 0, 0, 0, 0, 0, 0, None)
            };

        // Write global subset indices into the header table once
        let idx_ptr = unsafe { region.ptr.add(152) as *mut u32 };
        for (i, &gidx) in subset.iter().enumerate() {
            unsafe { *idx_ptr.add(i) = gidx as u32 };
        }
        Ok(Self {
            name: format!("shm:{}", shm_path.display()),
            abi_version: abi,
            subset,
            pos_off,
            frc_off,
            v2_off,
            max_env,
            env_cutoff,
            env_idx_off,
            env_pos_off,
            env_q_off,
            env_frc_off,
            v3_off,
            pme_phi_off,
            pme_efield_off,
            ml_q_off,
            timeout_ms: timeout_ms.max(100),
            region,
            req_seq: AtomicU32::new(0),
            last_ml_charges: Mutex::new(None),
            call_lock: Mutex::new(()),
        })
    }

    #[inline]
    fn state_atomic(&self) -> &AtomicU32 {
        unsafe { &*(self.region.ptr.add(16) as *const AtomicU32) }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_internal(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: Option<&[f64]>,
        pme_efield: Option<&[Vec3]>,
        out_forces: &mut [Vec3],
        out_env_forces: Option<&mut [Vec3]>,
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let _guard = self.call_lock.lock().map_err(|_| "ShmExternalForce mutex poisoned")?;
        let n = self.subset.len();
        if subset_positions.len() != n || out_forces.len() != n {
            return Err("ShmExternalForce subset length mismatch".into());
        }
        let n_env = env_indices.len();
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2 {
            if n_env > self.max_env {
                return Err(format!(
                    "ML/MM shm v2 environment atom count ({n_env}) exceeds max_env ({}); increase max_env on MLMMForceServer",
                    self.max_env
                ));
            }
            if env_positions.len() != n_env || env_charges.len() != n_env {
                return Err("ShmExternalForce v2 env slice length mismatch".into());
            }
            if let Some(ref ef) = out_env_forces
                && ef.len() != n_env
            {
                return Err("ShmExternalForce v2 out_env_forces length mismatch".into());
            }
        }
        let seq = self.req_seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let cell6 = [
            cell.diagonal[0],
            cell.diagonal[1],
            cell.diagonal[2],
            cell.tilt[0],
            cell.tilt[1],
            cell.tilt[2],
        ];
        unsafe {
            *(self.region.ptr.add(20) as *mut u32) = seq;
            let c_ptr = self.region.ptr.add(24) as *mut f64;
            for (k, &v) in cell6.iter().enumerate() {
                *c_ptr.add(k) = v;
            }
            let p_ptr = self.region.ptr.add(self.pos_off) as *mut f64;
            for (i, p) in subset_positions.iter().enumerate() {
                *p_ptr.add(3 * i) = p[0];
                *p_ptr.add(3 * i + 1) = p[1];
                *p_ptr.add(3 * i + 2) = p[2];
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2 {
                *(self.region.ptr.add(self.v2_off + 4) as *mut u32) = n_env as u32;
                let ei_ptr = self.region.ptr.add(self.env_idx_off) as *mut u32;
                let ep_ptr = self.region.ptr.add(self.env_pos_off) as *mut f64;
                let eq_ptr = self.region.ptr.add(self.env_q_off) as *mut f64;
                for j in 0..n_env {
                    *ei_ptr.add(j) = env_indices[j] as u32;
                    let pj = env_positions[j];
                    *ep_ptr.add(3 * j) = pj[0];
                    *ep_ptr.add(3 * j + 1) = pj[1];
                    *ep_ptr.add(3 * j + 2) = pj[2];
                    *eq_ptr.add(j) = env_charges[j];
                }
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3 {
                if let (Some(phi), Some(ef)) = (pme_phi, pme_efield)
                    && phi.len() == n
                    && ef.len() == n
                {
                    *(self.region.ptr.add(self.v3_off) as *mut u32) = 1;
                    let phi_ptr = self.region.ptr.add(self.pme_phi_off) as *mut f64;
                    let ef_ptr = self.region.ptr.add(self.pme_efield_off) as *mut f64;
                    for i in 0..n {
                        *phi_ptr.add(i) = phi[i];
                        *ef_ptr.add(3 * i) = ef[i][0];
                        *ef_ptr.add(3 * i + 1) = ef[i][1];
                        *ef_ptr.add(3 * i + 2) = ef[i][2];
                    }
                } else {
                    *(self.region.ptr.add(self.v3_off) as *mut u32) = 0;
                }
            }
        }
        let st_atom = self.state_atomic();
        st_atom.store(SHM_STATE_REQ_READY, Ordering::Release);

        let deadline = Instant::now() + Duration::from_millis(self.timeout_ms);
        let mut spins = 0u32;
        loop {
            let st = st_atom.load(Ordering::Acquire);
            if st == SHM_STATE_RESP_READY {
                let resp_seq = unsafe { *(self.region.ptr.add(20) as *const u32) };
                if resp_seq == seq {
                    break;
                }
                // Stale response from a previously timed-out call; ignore and wait
                st_atom.store(SHM_STATE_REQ_READY, Ordering::Release);
            }
            if st == SHM_STATE_ERROR {
                st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                return Err(format!("ML/MM server '{}' reported evaluation error", self.name));
            }
            if st == SHM_STATE_SHUTDOWN {
                return Err(format!("ML/MM server '{}' shut down unexpectedly", self.name));
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "ML/MM server '{}' timed out after {} ms",
                    self.name, self.timeout_ms
                ));
            }
            spins = spins.wrapping_add(1);
            if spins < 2000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }

        let energy = unsafe { *(self.region.ptr.add(72) as *const f64) };
        if !energy.is_finite() {
            st_atom.store(SHM_STATE_IDLE, Ordering::Release);
            return Err("ML/MM server returned non-finite energy".into());
        }
        unsafe {
            let v_ptr = self.region.ptr.add(80) as *const f64;
            for (a, row) in out_virial.iter_mut().enumerate() {
                for (b, slot) in row.iter_mut().enumerate() {
                    let v = *v_ptr.add(3 * a + b);
                    if !v.is_finite() {
                        st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                        return Err("ML/MM server returned non-finite virial".into());
                    }
                    *slot = v;
                }
            }
            let f_ptr = self.region.ptr.add(self.frc_off) as *const f64;
            for (i, fvec) in out_forces.iter_mut().enumerate().take(n) {
                for (a, slot) in fvec.iter_mut().enumerate() {
                    let f = *f_ptr.add(3 * i + a);
                    if !f.is_finite() {
                        st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                        return Err(format!(
                            "ML/MM server returned non-finite force on subset atom {i}"
                        ));
                    }
                    *slot = f;
                }
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2
                && let Some(out_ef) = out_env_forces
            {
                let ef_ptr = self.region.ptr.add(self.env_frc_off) as *const f64;
                for (j, fvec) in out_ef.iter_mut().enumerate().take(n_env) {
                    for (a, slot) in fvec.iter_mut().enumerate() {
                        let f = *ef_ptr.add(3 * j + a);
                        if !f.is_finite() {
                            st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                            return Err(format!(
                                "ML/MM server returned non-finite reaction force on env atom {j}"
                            ));
                        }
                        *slot = f;
                    }
                }
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3
                && let Some(q_off) = self.ml_q_off
            {
                let has_ml_q = *(self.region.ptr.add(self.v3_off + 4) as *const u32);
                if has_ml_q != 0 {
                    let mq_ptr = self.region.ptr.add(q_off) as *const f64;
                    let mut qs = Vec::with_capacity(n);
                    for i in 0..n {
                        let qi = *mq_ptr.add(i);
                        if !qi.is_finite() {
                            st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                            return Err(format!(
                                "ML/MM server '{}' returned non-finite ML charge on subset atom {i}",
                                self.name
                            ));
                        }
                        qs.push(qi);
                    }
                    if let Ok(mut guard) = self.last_ml_charges.lock() {
                        *guard = Some(qs);
                    }
                } else if let Ok(mut guard) = self.last_ml_charges.lock() {
                    *guard = None;
                }
            }
        }
        st_atom.store(SHM_STATE_IDLE, Ordering::Release);
        Ok(energy)
    }
}

impl Drop for ShmExternalForce {
    fn drop(&mut self) {
        self.state_atomic().store(SHM_STATE_SHUTDOWN, Ordering::Release);
    }
}

impl ExternalForceProvider for ShmExternalForce {
    fn name(&self) -> &str {
        &self.name
    }

    fn subset_atoms(&self) -> &[usize] {
        &self.subset
    }

    fn env_cutoff_nm(&self) -> Option<f64> {
        self.env_cutoff
    }

    fn pme_enabled(&self) -> bool {
        self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3
    }

    fn pme_ml_charges(&self, out_ml_charges: &mut [f64]) -> bool {
        if let Ok(guard) = self.last_ml_charges.lock()
            && let Some(ref qs) = *guard
            && qs.len() == out_ml_charges.len()
        {
            out_ml_charges.copy_from_slice(qs);
            return true;
        }
        false
    }

    fn evaluate(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        out_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        self.evaluate_internal(
            cell,
            subset_positions,
            &[],
            &[],
            &[],
            None,
            None,
            out_forces,
            None,
            out_virial,
        )
    }

    fn evaluate_with_env(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2 {
            self.evaluate_internal(
                cell,
                subset_positions,
                env_indices,
                env_positions,
                env_charges,
                None,
                None,
                out_forces,
                Some(out_env_forces),
                out_virial,
            )
        } else {
            for f in out_env_forces.iter_mut() {
                *f = [0.0; 3];
            }
            self.evaluate(cell, subset_positions, out_forces, out_virial)
        }
    }

    fn evaluate_with_env_pme(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3 {
            self.evaluate_internal(
                cell,
                subset_positions,
                env_indices,
                env_positions,
                env_charges,
                Some(pme_phi),
                Some(pme_efield),
                out_forces,
                Some(out_env_forces),
                out_virial,
            )
        } else {
            self.evaluate_with_env(
                cell,
                subset_positions,
                env_indices,
                env_positions,
                env_charges,
                out_forces,
                out_env_forces,
                out_virial,
            )
        }
    }
}
