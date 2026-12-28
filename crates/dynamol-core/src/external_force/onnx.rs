// ============================================================================
// In-Process ONNX Runtime C-API Force Bridge (Zero Hardcoded Paths)
// ============================================================================

#[derive(Clone, Debug)]
pub struct OnnxForceConfig {
    pub atomic_numbers: Vec<i64>,
    pub length_unit: String,
    pub energy_unit: String,
    pub env_cutoff_nm: Option<f64>,
    pub pme_enabled: bool,
    pub ort_lib: Option<String>,
    pub intra_op_threads: i32,
}

impl Default for OnnxForceConfig {
    fn default() -> Self {
        Self {
            atomic_numbers: Vec::new(),
            length_unit: "nm".to_string(),
            energy_unit: "kj_mol".to_string(),
            env_cutoff_nm: None,
            pme_enabled: false,
            ort_lib: None,
            intra_op_threads: 1,
        }
    }
}

impl OnnxForceConfig {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let mut cfg = Self::default();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(cfg);
        }
        fn extract_str(src: &str, key: &str) -> Option<String> {
            let pat = format!("\"{key}\"");
            let pos = src.find(&pat)?;
            let after_colon = src[pos + pat.len()..].split_once(':')?.1.trim_start();
            let rest = after_colon.strip_prefix('"')?;
            let mut out = String::new();
            let mut chars = rest.chars();
            while let Some(c) = chars.next() {
                if c == '"' {
                    return Some(out);
                } else if c == '\\' {
                    match chars.next()? {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\x08'),
                        'f' => out.push('\x0c'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
                } else {
                    out.push(c);
                }
            }
            None
        }
        fn extract_bool(src: &str, key: &str) -> Option<bool> {
            let pat = format!("\"{key}\"");
            let pos = src.find(&pat)?;
            let after_colon = src[pos + pat.len()..].split_once(':')?.1.trim_start();
            if after_colon.starts_with("true") {
                Some(true)
            } else if after_colon.starts_with("false") {
                Some(false)
            } else {
                None
            }
        }
        fn extract_num(src: &str, key: &str) -> Option<f64> {
            let pat = format!("\"{key}\"");
            let pos = src.find(&pat)?;
            let after_colon = src[pos + pat.len()..].split_once(':')?.1.trim_start();
            let end = after_colon
                .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E')
                .unwrap_or(after_colon.len());
            if end == 0 {
                return None;
            }
            after_colon[..end].parse::<f64>().ok()
        }
        if let Some(s) = extract_str(trimmed, "length_unit") {
            cfg.length_unit = s.to_ascii_lowercase();
        }
        if let Some(s) = extract_str(trimmed, "energy_unit") {
            cfg.energy_unit = s.to_ascii_lowercase();
        }
        if let Some(s) = extract_str(trimmed, "ort_lib") {
            cfg.ort_lib = Some(s);
        }
        if let Some(v) = extract_num(trimmed, "env_cutoff_nm") {
            cfg.env_cutoff_nm = Some(v);
        }
        if let Some(b) = extract_bool(trimmed, "pme_enabled") {
            cfg.pme_enabled = b;
        }
        if let Some(t) = extract_num(trimmed, "intra_op_threads") {
            cfg.intra_op_threads = (t.round() as i32).max(1);
        }
        if let Some(pos) = trimmed.find("\"atomic_numbers\"")
            && let Some(lb) = trimmed[pos..].find('[')
            && let Some(rb) = trimmed[pos + lb + 1..].find(']')
        {
            let slice = &trimmed[pos + lb + 1..pos + lb + 1 + rb];
            for tok in slice.split(',') {
                let ts = tok.trim();
                if !ts.is_empty() {
                    let z = ts
                        .parse::<i64>()
                        .map_err(|_| format!("invalid atomic number '{ts}' in ONNX config"))?;
                    cfg.atomic_numbers.push(z);
                }
            }
        }
        Ok(cfg)
    }
}

/// Locate the ONNX Runtime C shared library using explicit override, environment variables
/// (`DYNAMOL_ONNXRUNTIME_LIB`, `ORT_DYLIB_PATH`, `CONDA_PREFIX`, `VIRTUAL_ENV`, `PATH`), or OS
/// loader search order without any hardcoded machine paths.
pub fn find_onnxruntime_library(explicit: Option<&Path>) -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    const LIB_NAME: &str = "onnxruntime.dll";
    #[cfg(target_os = "macos")]
    const LIB_NAME: &str = "libonnxruntime.dylib";
    #[cfg(all(unix, not(target_os = "macos")))]
    const LIB_NAME: &str = "libonnxruntime.so";

    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        if p.is_dir() {
            candidates.push(p.join(LIB_NAME));
        }
    }
    for var in ["DYNAMOL_ONNXRUNTIME_LIB", "ORT_DYLIB_PATH"] {
        if let Ok(val) = std::env::var(var) {
            let p = std::path::PathBuf::from(val);
            if p.is_file() {
                return Some(p);
            }
            if p.is_dir() {
                candidates.push(p.join(LIB_NAME));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(LIB_NAME));
    }
    for env_prefix in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(prefix) = std::env::var(env_prefix) {
            let base = std::path::PathBuf::from(prefix);
            candidates.push(base.join("Lib").join("site-packages").join("onnxruntime").join("capi").join(LIB_NAME));
            candidates.push(base.join("Library").join("bin").join(LIB_NAME));
            candidates.push(base.join("lib").join(LIB_NAME));
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            candidates.push(entry.join(LIB_NAME));
            candidates.push(entry.join("Lib").join("site-packages").join("onnxruntime").join("capi").join(LIB_NAME));
        }
    }
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    let bare = std::path::PathBuf::from(LIB_NAME);
    if unsafe { os_dl::open(&bare) }
        .map(|h| unsafe { os_dl::close(h) })
        .is_ok()
    {
        return Some(bare);
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OrtElemKind {
    Float32,
    Float64,
    Int32,
    Int64,
}

impl OrtElemKind {
    fn from_ort_code(code: i32) -> Result<Self, String> {
        match code {
            1 => Ok(Self::Float32),
            11 => Ok(Self::Float64),
            6 => Ok(Self::Int32),
            7 => Ok(Self::Int64),
            other => Err(format!("unsupported ONNX tensor element type {other}")),
        }
    }
    fn ort_code(self) -> i32 {
        match self {
            Self::Float32 => 1,
            Self::Float64 => 11,
            Self::Int32 => 6,
            Self::Int64 => 7,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OnnxInputRole {
    Positions,
    AtomicNumbers,
    Cell,
    EnvPositions,
    EnvCharges,
    PmePhi,
    PmeEfield,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OnnxOutputRole {
    Energy,
    Forces,
    Virial,
    EnvForces,
    MlCharges,
}

#[derive(Clone, Debug)]
struct OnnxIoSlot<R: Copy> {
    cname: CString,
    role: R,
    elem: OrtElemKind,
    rank: usize,
}

/// In-process ONNX Runtime C-ABI ExternalForceProvider.
///
/// Loads `onnxruntime` dynamically at runtime (via `ORT_DYLIB_PATH`, `DYNAMOL_ONNXRUNTIME_LIB`,
/// `CONDA_PREFIX`/`VIRTUAL_ENV`, `PATH`, or standard dynamic linker search) with zero compile-time
/// or machine-hardcoded dependency, eliminating Python IPC overhead on every MD step.
pub struct OnnxCAbiExternalForce {
    name: String,
    subset: Vec<usize>,
    atomic_numbers: Vec<i64>,
    len_scale_model_per_nm: f64,
    energy_scale_kj_per_model: f64,
    force_scale_kj_nm_per_model: f64,
    env_cutoff: Option<f64>,
    pme_enabled: bool,
    lib_handle: usize,
    api_base: *const *const c_void,
    ort_env: usize,
    ort_session: usize,
    ort_mem_info: usize,
    inputs: Vec<OnnxIoSlot<OnnxInputRole>>,
    outputs: Vec<OnnxIoSlot<OnnxOutputRole>>,
    last_ml_charges: Mutex<(bool, Vec<f64>)>,
    call_lock: Mutex<()>,
}

unsafe impl Send for OnnxCAbiExternalForce {}
unsafe impl Sync for OnnxCAbiExternalForce {}

impl OnnxCAbiExternalForce {
    const ORT_API_VERSION: u32 = 14;

    #[inline]
    unsafe fn fn_ptr<T: Copy>(&self, idx: usize) -> T {
        let ptr = unsafe { *self.api_base.add(idx) };
        unsafe { std::mem::transmute_copy(&ptr) }
    }

    unsafe fn check_status_raw(api: *const *const c_void, status: *mut c_void) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let get_msg: unsafe extern "C" fn(*const c_void) -> *const c_char =
            unsafe { std::mem::transmute_copy(&*api.add(2)) };
        let rel_status: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(93)) };
        let msg_ptr = unsafe { get_msg(status) };
        let msg = if msg_ptr.is_null() {
            "unknown ONNX Runtime error".to_string()
        } else {
            unsafe { std::ffi::CStr::from_ptr(msg_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        unsafe { rel_status(status) };
        Err(msg)
    }

    pub fn load(
        model_path: &Path,
        subset: Vec<usize>,
        config_utf8: Option<&str>,
    ) -> Result<Self, String> {
        if subset.is_empty() {
            return Err("OnnxCAbiExternalForce requires non-empty subset".into());
        }
        if !model_path.is_file() {
            return Err(format!("ONNX model file '{}' does not exist", model_path.display()));
        }
        let cfg = match config_utf8 {
            Some(raw) => {
                let maybe_path = Path::new(raw.trim());
                if maybe_path.is_file() {
                    let file_txt = std::fs::read_to_string(maybe_path)
                        .map_err(|e| format!("failed to read ONNX config '{}': {e}", maybe_path.display()))?;
                    OnnxForceConfig::from_json_str(&file_txt)?
                } else {
                    OnnxForceConfig::from_json_str(raw)?
                }
            }
            None => OnnxForceConfig::default(),
        };
        let explicit_lib = cfg.ort_lib.as_deref().map(Path::new);
        let ort_lib_path = find_onnxruntime_library(explicit_lib).ok_or_else(|| {
            "onnxruntime shared library not found; set ORT_DYLIB_PATH or DYNAMOL_ONNXRUNTIME_LIB, or ensure onnxruntime is on PATH"
                .to_string()
        })?;
        let handle = unsafe { os_dl::open(&ort_lib_path)? };

        let cleanup_lib = || unsafe { os_dl::close(handle) };
        let sym_base = CString::new("OrtGetApiBase")
            .map_err(|e| format!("invalid OrtGetApiBase symbol string: {e}"))?;
        let p_base = unsafe { os_dl::symbol(handle, &sym_base) };
        if p_base.is_null() {
            cleanup_lib();
            return Err(format!(
                "library '{}' does not export OrtGetApiBase",
                ort_lib_path.display()
            ));
        }

        #[repr(C)]
        struct OrtApiBaseRaw {
            get_api: unsafe extern "C" fn(u32) -> *const *const c_void,
            _get_ver: unsafe extern "C" fn() -> *const c_char,
        }
        let get_base: unsafe extern "C" fn() -> *const OrtApiBaseRaw =
            unsafe { std::mem::transmute(p_base) };
        let base_ptr = unsafe { get_base() };
        if base_ptr.is_null() {
            cleanup_lib();
            return Err("OrtGetApiBase returned NULL".into());
        }
        let api = unsafe { ((*base_ptr).get_api)(Self::ORT_API_VERSION) };
        if api.is_null() {
            cleanup_lib();
            return Err(format!(
                "OrtApi v{} unavailable in '{}'",
                Self::ORT_API_VERSION,
                ort_lib_path.display()
            ));
        }

        let create_env: unsafe extern "C" fn(i32, *const c_char, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(3)) };
        let create_sess: unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(7)) };
        let create_opts: unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(10)) };
        let set_opt_level: unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(23)) };
        let set_threads: unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(24)) };
        let sess_in_cnt: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(30)) };
        let sess_out_cnt: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(31)) };
        let sess_in_type: unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(33)) };
        let sess_out_type: unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(34)) };
        let sess_in_name: unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(36)) };
        let sess_out_name: unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(37)) };
        let cast_tensor_info: unsafe extern "C" fn(*const c_void, *mut *const c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(55)) };
        let get_elem_type: unsafe extern "C" fn(*const c_void, *mut i32) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(60)) };
        let get_dims_count: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(61)) };
        let create_cpu_mem: unsafe extern "C" fn(i32, i32, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(69)) };
        let alloc_free: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(76)) };
        let get_alloc: unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(78)) };
        let rel_env: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(92)) };
        let rel_mem: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(94)) };
        let rel_sess: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(95)) };
        let rel_type: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(98)) };
        let rel_opts: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(100)) };

        let logid = CString::new("DynaMolORT")
            .map_err(|e| format!("invalid DynaMolORT log id string: {e}"))?;
        let mut ort_env: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, create_env(3, logid.as_ptr(), &mut ort_env)) } {
            cleanup_lib();
            return Err(format!("ORT CreateEnv failed: {e}"));
        }
        let mut sess_opts: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, create_opts(&mut sess_opts)) } {
            unsafe { rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT CreateSessionOptions failed: {e}"));
        }
        let _ = unsafe { Self::check_status_raw(api, set_opt_level(sess_opts, 99)) };
        let _ = unsafe { Self::check_status_raw(api, set_threads(sess_opts, cfg.intra_op_threads)) };

        let mut ort_sess: *mut c_void = std::ptr::null_mut();
        #[cfg(windows)]
        let sess_res = {
            use std::os::windows::ffi::OsStrExt;
            let mut wide: Vec<u16> = model_path.as_os_str().encode_wide().collect();
            wide.push(0);
            unsafe { Self::check_status_raw(api, create_sess(ort_env, wide.as_ptr() as *const c_void, sess_opts, &mut ort_sess)) }
        };
        #[cfg(unix)]
        let sess_res = {
            use std::os::unix::ffi::OsStrExt;
            let cpath = CString::new(model_path.as_os_str().as_bytes())
                .map_err(|_| "model path contains interior NUL".to_string())?;
            unsafe { Self::check_status_raw(api, create_sess(ort_env, cpath.as_ptr() as *const c_void, sess_opts, &mut ort_sess)) }
        };
        unsafe { rel_opts(sess_opts) };
        if let Err(e) = sess_res {
            unsafe { rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT CreateSession('{}') failed: {e}", model_path.display()));
        }

        let mut mem_info: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, create_cpu_mem(1, 0, &mut mem_info)) } {
            unsafe { rel_sess(ort_sess); rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT CreateCpuMemoryInfo failed: {e}"));
        }

        let mut allocator: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, get_alloc(&mut allocator)) } {
            unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT GetAllocatorWithDefaultOptions failed: {e}"));
        }

        let mut n_in = 0usize;
        let mut n_out = 0usize;
        let _ = unsafe { Self::check_status_raw(api, sess_in_cnt(ort_sess, &mut n_in)) };
        let _ = unsafe { Self::check_status_raw(api, sess_out_cnt(ort_sess, &mut n_out)) };

        let mut inputs = Vec::with_capacity(n_in);
        let mut has_env_inputs = false;
        let mut has_pme_inputs = false;
        let mut has_atomic_numbers_input = false;
        for idx in 0..n_in {
            let mut raw_name: *mut c_char = std::ptr::null_mut();
            let st_n = unsafe { sess_in_name(ort_sess, idx, allocator, &mut raw_name) };
            let name_str = if st_n.is_null() && !raw_name.is_null() {
                let s = unsafe { std::ffi::CStr::from_ptr(raw_name) }.to_string_lossy().into_owned();
                let _ = unsafe { Self::check_status_raw(api, alloc_free(allocator, raw_name as *mut c_void)) };
                s
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT input {idx} name"));
            };
            let mut type_info: *mut c_void = std::ptr::null_mut();
            let st_t = unsafe { Self::check_status_raw(api, sess_in_type(ort_sess, idx, &mut type_info)) };
            if st_t.is_err() || type_info.is_null() {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT input '{name_str}' type info"));
            }
            let mut tinfo: *const c_void = std::ptr::null();
            let _ = unsafe { Self::check_status_raw(api, cast_tensor_info(type_info, &mut tinfo)) };
            let mut etype = 1i32;
            let mut ndims = 2usize;
            if !tinfo.is_null() {
                let _ = unsafe { Self::check_status_raw(api, get_elem_type(tinfo, &mut etype)) };
                let _ = unsafe { Self::check_status_raw(api, get_dims_count(tinfo, &mut ndims)) };
            }
            unsafe { rel_type(type_info) };
            let elem = match OrtElemKind::from_ort_code(etype) {
                Ok(k) => k,
                Err(e) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err(format!("input '{name_str}': {e}"));
                }
            };
            let lower = name_str.to_ascii_lowercase();
            let role = if matches!(lower.as_str(), "pos" | "positions" | "coords" | "coordinates") {
                OnnxInputRole::Positions
            } else if matches!(lower.as_str(), "atomic_numbers" | "numbers" | "z" | "species" | "elems") {
                has_atomic_numbers_input = true;
                OnnxInputRole::AtomicNumbers
            } else if matches!(lower.as_str(), "cell" | "box" | "lattice") {
                OnnxInputRole::Cell
            } else if matches!(lower.as_str(), "env_pos" | "mm_pos" | "env_positions") {
                has_env_inputs = true;
                OnnxInputRole::EnvPositions
            } else if matches!(lower.as_str(), "env_charges" | "mm_charges") {
                has_env_inputs = true;
                OnnxInputRole::EnvCharges
            } else if matches!(lower.as_str(), "pme_phi" | "phi_mm") {
                has_pme_inputs = true;
                OnnxInputRole::PmePhi
            } else if matches!(lower.as_str(), "pme_efield" | "e_mm" | "efield_mm") {
                has_pme_inputs = true;
                OnnxInputRole::PmeEfield
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unrecognized ONNX MLIP input '{name_str}'"));
            };
            let cname = match CString::new(name_str) {
                Ok(c) => c,
                Err(_) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err("NUL in ORT input name".to_string());
                }
            };
            inputs.push(OnnxIoSlot {
                cname,
                role,
                elem,
                rank: ndims,
            });
        }

        let mut outputs = Vec::with_capacity(n_out);
        for idx in 0..n_out {
            let mut raw_name: *mut c_char = std::ptr::null_mut();
            let st_n = unsafe { sess_out_name(ort_sess, idx, allocator, &mut raw_name) };
            let name_str = if st_n.is_null() && !raw_name.is_null() {
                let s = unsafe { std::ffi::CStr::from_ptr(raw_name) }.to_string_lossy().into_owned();
                let _ = unsafe { Self::check_status_raw(api, alloc_free(allocator, raw_name as *mut c_void)) };
                s
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT output {idx} name"));
            };
            let mut type_info: *mut c_void = std::ptr::null_mut();
            let st_t = unsafe { Self::check_status_raw(api, sess_out_type(ort_sess, idx, &mut type_info)) };
            if st_t.is_err() || type_info.is_null() {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT output '{name_str}' type info"));
            }
            let mut tinfo: *const c_void = std::ptr::null();
            let st_c = unsafe { Self::check_status_raw(api, cast_tensor_info(type_info, &mut tinfo)) };
            let mut etype = 1i32;
            let mut ndims = 2usize;
            if st_c.is_ok() && !tinfo.is_null() {
                if let Err(e) = unsafe { Self::check_status_raw(api, get_elem_type(tinfo, &mut etype)) } {
                    unsafe { rel_type(type_info); rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err(format!("failed to query ORT output '{name_str}' elem type: {e}"));
                }
                let _ = unsafe { Self::check_status_raw(api, get_dims_count(tinfo, &mut ndims)) };
            } else {
                unsafe { rel_type(type_info); rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("ORT output '{name_str}' is not a tensor"));
            }
            unsafe { rel_type(type_info) };
            let elem = match OrtElemKind::from_ort_code(etype) {
                Ok(k) => k,
                Err(e) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err(format!("output '{name_str}': {e}"));
                }
            };
            let lower = name_str.to_ascii_lowercase();
            let role = if matches!(lower.as_str(), "energy" | "potential_energy" | "e") {
                OnnxOutputRole::Energy
            } else if matches!(lower.as_str(), "forces" | "force" | "f") {
                OnnxOutputRole::Forces
            } else if matches!(lower.as_str(), "virial" | "stress") {
                OnnxOutputRole::Virial
            } else if matches!(lower.as_str(), "env_forces" | "mm_forces") {
                OnnxOutputRole::EnvForces
            } else if matches!(lower.as_str(), "ml_charges" | "charges" | "q_ml") {
                OnnxOutputRole::MlCharges
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unrecognized ONNX MLIP output '{name_str}'"));
            };
            let cname = match CString::new(name_str) {
                Ok(c) => c,
                Err(_) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err("NUL in ORT output name".to_string());
                }
            };
            outputs.push(OnnxIoSlot {
                cname,
                role,
                elem,
                rank: ndims,
            });
        }

        let len_scale_model_per_nm = match cfg.length_unit.as_str() {
            "nm" | "nanometer" => 1.0,
            "a" | "ang" | "angstrom" | "angstroms" => 10.0,
            other => {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unsupported ONNX length_unit '{other}'"));
            }
        };
        let energy_scale_kj_per_model = match cfg.energy_unit.as_str() {
            "kj_mol" | "kj/mol" => 1.0,
            "ev" => 96.48533212331002,
            "kcal_mol" | "kcal/mol" => 4.184,
            "hartree" | "ha" => 2625.4996394798254,
            other => {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unsupported ONNX energy_unit '{other}'"));
            }
        };
        let force_scale_kj_nm_per_model = energy_scale_kj_per_model * len_scale_model_per_nm;
        let atomic_numbers = if cfg.atomic_numbers.is_empty() {
            if has_atomic_numbers_input {
                eprintln!(
                    "WARNING: ONNX MLIP '{}' declares an atomic_numbers input, but none were supplied in config or inferred from topology; defaulting all {} subset atoms to Z=1 (H).",
                    model_path.display(),
                    subset.len()
                );
            }
            vec![1i64; subset.len()]
        } else if cfg.atomic_numbers.len() == subset.len() {
            cfg.atomic_numbers
        } else {
            unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
            cleanup_lib();
            return Err(format!(
                "ONNX atomic_numbers length ({}) != subset length ({})",
                cfg.atomic_numbers.len(),
                subset.len()
            ));
        };
        let env_cutoff = cfg.env_cutoff_nm.or(if has_env_inputs { Some(1.2) } else { None });
        let pme_enabled = cfg.pme_enabled || has_pme_inputs;
        let n = subset.len();

        Ok(Self {
            name: model_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "onnx_cabi".into()),
            subset,
            atomic_numbers,
            len_scale_model_per_nm,
            energy_scale_kj_per_model,
            force_scale_kj_nm_per_model,
            env_cutoff,
            pme_enabled,
            lib_handle: handle as usize,
            api_base: api,
            ort_env: ort_env as usize,
            ort_session: ort_sess as usize,
            ort_mem_info: mem_info as usize,
            inputs,
            outputs,
            last_ml_charges: Mutex::new((false, vec![0.0; n])),
            call_lock: Mutex::new(()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_core(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        mut out_env_forces: Option<&mut [Vec3]>,
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let n = self.subset.len();
        let n_env = env_positions.len();
        let _guard = self.call_lock.lock().map_err(|_| "OnnxCAbiExternalForce mutex poisoned")?;

        enum Backing {
            F32(Vec<f32>),
            F64(Vec<f64>),
            I32(Vec<i32>),
            I64(Vec<i64>),
        }
        let mut backings: Vec<(Backing, Vec<i64>, OrtElemKind)> = Vec::with_capacity(self.inputs.len());
        let lscale = self.len_scale_model_per_nm;
        let escale = self.energy_scale_kj_per_model;
        let fscale = self.force_scale_kj_nm_per_model;

        for slot in &self.inputs {
            match slot.role {
                OnnxInputRole::Positions => {
                    let shape = if slot.rank == 3 {
                        vec![1, n as i64, 3]
                    } else {
                        vec![n as i64, 3]
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for p in subset_positions {
                                v.push((p[0] * lscale) as f32);
                                v.push((p[1] * lscale) as f32);
                                v.push((p[2] * lscale) as f32);
                            }
                            Backing::F32(v)
                        }
                        OrtElemKind::Float64 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for p in subset_positions {
                                v.push(p[0] * lscale);
                                v.push(p[1] * lscale);
                                v.push(p[2] * lscale);
                            }
                            Backing::F64(v)
                        }
                        _ => return Err("ONNX pos input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::AtomicNumbers => {
                    let shape = if slot.rank >= 2 {
                        vec![1, n as i64]
                    } else {
                        vec![n as i64]
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Int32 => Backing::I32(self.atomic_numbers.iter().map(|&z| z as i32).collect()),
                        OrtElemKind::Int64 => Backing::I64(self.atomic_numbers.clone()),
                        _ => return Err("ONNX atomic_numbers input must be int32 or int64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::Cell => {
                    let (vals, shape): (Vec<f64>, Vec<i64>) = if slot.rank == 1 {
                        (
                            vec![
                                cell.diagonal[0] * lscale,
                                cell.diagonal[1] * lscale,
                                cell.diagonal[2] * lscale,
                                cell.tilt[0] * lscale,
                                cell.tilt[1] * lscale,
                                cell.tilt[2] * lscale,
                            ],
                            vec![6],
                        )
                    } else {
                        let sh = if slot.rank >= 3 { vec![1, 3, 3] } else { vec![3, 3] };
                        (
                            vec![
                                cell.diagonal[0] * lscale, 0.0, 0.0,
                                cell.tilt[0] * lscale, cell.diagonal[1] * lscale, 0.0,
                                cell.tilt[1] * lscale, cell.tilt[2] * lscale, cell.diagonal[2] * lscale,
                            ],
                            sh,
                        )
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => Backing::F32(vals.into_iter().map(|x| x as f32).collect()),
                        OrtElemKind::Float64 => Backing::F64(vals),
                        _ => return Err("ONNX cell input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::EnvPositions => {
                    let shape = if slot.rank == 3 {
                        vec![1, n_env as i64, 3]
                    } else {
                        vec![n_env as i64, 3]
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => {
                            let mut v = Vec::with_capacity(3 * n_env);
                            for p in env_positions {
                                v.push((p[0] * lscale) as f32);
                                v.push((p[1] * lscale) as f32);
                                v.push((p[2] * lscale) as f32);
                            }
                            Backing::F32(v)
                        }
                        OrtElemKind::Float64 => {
                            let mut v = Vec::with_capacity(3 * n_env);
                            for p in env_positions {
                                v.push(p[0] * lscale);
                                v.push(p[1] * lscale);
                                v.push(p[2] * lscale);
                            }
                            Backing::F64(v)
                        }
                        _ => return Err("ONNX env_pos input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::EnvCharges => {
                    let shape = if slot.rank >= 2 { vec![1, n_env as i64] } else { vec![n_env as i64] };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => Backing::F32(env_charges.iter().map(|&q| q as f32).collect()),
                        OrtElemKind::Float64 => Backing::F64(env_charges.to_vec()),
                        _ => return Err("ONNX env_charges input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::PmePhi => {
                    let shape = if slot.rank >= 2 { vec![1, n as i64] } else { vec![n as i64] };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => Backing::F32(pme_phi.iter().map(|&x| (x / escale) as f32).collect()),
                        OrtElemKind::Float64 => Backing::F64(pme_phi.iter().map(|&x| x / escale).collect()),
                        _ => return Err("ONNX pme_phi input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::PmeEfield => {
                    let shape = if slot.rank == 3 { vec![1, n as i64, 3] } else { vec![n as i64, 3] };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for ef in pme_efield {
                                v.push((ef[0] / fscale) as f32);
                                v.push((ef[1] / fscale) as f32);
                                v.push((ef[2] / fscale) as f32);
                            }
                            Backing::F32(v)
                        }
                        OrtElemKind::Float64 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for ef in pme_efield {
                                v.push(ef[0] / fscale);
                                v.push(ef[1] / fscale);
                                v.push(ef[2] / fscale);
                            }
                            Backing::F64(v)
                        }
                        _ => return Err("ONNX pme_efield input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
            }
        }

        let create_tensor: unsafe extern "C" fn(*const c_void, *mut c_void, usize, *const i64, usize, i32, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(49) };
        let run_fn: unsafe extern "C" fn(*mut c_void, *const c_void, *const *const c_char, *const *const c_void, usize, *const *const c_char, usize, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(9) };
        let get_mut_data: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(51) };
        let get_type_shape: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(65) };
        let get_elem_type: unsafe extern "C" fn(*const c_void, *mut i32) -> *mut c_void =
            unsafe { self.fn_ptr(60) };
        let get_elem_count: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { self.fn_ptr(64) };
        let rel_value: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(96) };
        let rel_ts: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(99) };

        let mut in_vals: Vec<*mut c_void> = Vec::with_capacity(backings.len());
        let dummy_zero = 0.0f64;
        for (bk, shape, kind) in &mut backings {
            let (ptr, bytes): (*mut c_void, usize) = match bk {
                Backing::F32(v) => (
                    if v.is_empty() { (&raw const dummy_zero) as *mut c_void } else { v.as_mut_ptr().cast() },
                    v.len() * std::mem::size_of::<f32>(),
                ),
                Backing::F64(v) => (
                    if v.is_empty() { (&raw const dummy_zero) as *mut c_void } else { v.as_mut_ptr().cast() },
                    v.len() * std::mem::size_of::<f64>(),
                ),
                Backing::I32(v) => (v.as_mut_ptr().cast(), v.len() * std::mem::size_of::<i32>()),
                Backing::I64(v) => (v.as_mut_ptr().cast(), v.len() * std::mem::size_of::<i64>()),
            };
            let mut val: *mut c_void = std::ptr::null_mut();
            let res = unsafe {
                Self::check_status_raw(
                    self.api_base,
                    create_tensor(
                        self.ort_mem_info as *const c_void,
                        ptr,
                        bytes,
                        shape.as_ptr(),
                        shape.len(),
                        kind.ort_code(),
                        &mut val,
                    ),
                )
            };
            if let Err(e) = res {
                for ov in in_vals {
                    unsafe { rel_value(ov) };
                }
                return Err(format!("ORT CreateTensor failed: {e}"));
            }
            in_vals.push(val);
        }

        let in_names: Vec<*const c_char> = self.inputs.iter().map(|s| s.cname.as_ptr()).collect();
        let in_ptrs: Vec<*const c_void> = in_vals.iter().map(|&p| p as *const c_void).collect();
        let out_names: Vec<*const c_char> = self.outputs.iter().map(|s| s.cname.as_ptr()).collect();
        let mut out_vals: Vec<*mut c_void> = vec![std::ptr::null_mut(); self.outputs.len()];

        let run_res = unsafe {
            Self::check_status_raw(
                self.api_base,
                run_fn(
                    self.ort_session as *mut c_void,
                    std::ptr::null(),
                    in_names.as_ptr(),
                    in_ptrs.as_ptr(),
                    in_ptrs.len(),
                    out_names.as_ptr(),
                    out_names.len(),
                    out_vals.as_mut_ptr(),
                ),
            )
        };
        for v in in_vals {
            unsafe { rel_value(v) };
        }
        if let Err(e) = run_res {
            for v in out_vals {
                if !v.is_null() {
                    unsafe { rel_value(v) };
                }
            }
            return Err(format!("ORT Run failed: {e}"));
        }

        let read_floats = |val: *mut c_void, expected: usize, slot_name: &str| -> Result<Vec<f64>, String> {
            let mut ts: *mut c_void = std::ptr::null_mut();
            unsafe { Self::check_status_raw(self.api_base, get_type_shape(val, &mut ts))? };
            if ts.is_null() {
                return Err(format!("ORT output '{slot_name}' returned NULL tensor type/shape"));
            }
            let mut etype = 1i32;
            let mut actual_count = 0usize;
            let et_res = unsafe { Self::check_status_raw(self.api_base, get_elem_type(ts, &mut etype)) };
            let cnt_res = unsafe { Self::check_status_raw(self.api_base, get_elem_count(ts, &mut actual_count)) };
            unsafe { rel_ts(ts) };
            et_res.map_err(|e| format!("ORT output '{slot_name}' elem type query failed: {e}"))?;
            cnt_res.map_err(|e| format!("ORT output '{slot_name}' elem count query failed: {e}"))?;
            if expected == 0 {
                return Ok(Vec::new());
            }
            if actual_count != expected {
                return Err(format!(
                    "ORT output '{slot_name}' element count mismatch: got {actual_count}, expected {expected}"
                ));
            }
            let mut raw_ptr: *mut c_void = std::ptr::null_mut();
            unsafe { Self::check_status_raw(self.api_base, get_mut_data(val, &mut raw_ptr))? };
            if raw_ptr.is_null() {
                return Err(format!("ORT output '{slot_name}' tensor data pointer is NULL"));
            }
            match OrtElemKind::from_ort_code(etype)? {
                OrtElemKind::Float32 => {
                    let s = unsafe { std::slice::from_raw_parts(raw_ptr as *const f32, expected) };
                    Ok(s.iter().map(|&x| x as f64).collect())
                }
                OrtElemKind::Float64 => {
                    let s = unsafe { std::slice::from_raw_parts(raw_ptr as *const f64, expected) };
                    Ok(s.to_vec())
                }
                _ => Err(format!("ONNX MLIP output '{slot_name}' must be float32 or float64")),
            }
        };

        let mut energy = None;
        *out_virial = [[0.0; 3]; 3];
        if let Ok(mut guard) = self.last_ml_charges.lock() {
            guard.0 = false;
        }
        let mut parse_err = None;
        for (slot, &val) in self.outputs.iter().zip(&out_vals) {
            if val.is_null() {
                continue;
            }
            let slot_name = slot.cname.to_string_lossy();
            match slot.role {
                OnnxOutputRole::Energy => match read_floats(val, 1, &slot_name) {
                    Ok(v) => energy = Some(v[0] * escale),
                    Err(e) => { parse_err = Some(e); break; }
                },
                OnnxOutputRole::Forces => match read_floats(val, 3 * n, &slot_name) {
                    Ok(v) => {
                        for i in 0..n {
                            for a in 0..3 {
                                let f = v[3 * i + a] * fscale;
                                if !f.is_finite() {
                                    parse_err = Some(format!("non-finite ONNX force on atom {i}"));
                                    break;
                                }
                                out_forces[i][a] = f;
                            }
                            if parse_err.is_some() {
                                break;
                            }
                        }
                        if parse_err.is_some() {
                            break;
                        }
                    }
                    Err(e) => { parse_err = Some(e); break; }
                },
                OnnxOutputRole::Virial => match read_floats(val, 9, &slot_name) {
                    Ok(v) => {
                        for a in 0..3 {
                            for b in 0..3 {
                                let w = v[3 * a + b] * escale;
                                if !w.is_finite() {
                                    parse_err = Some(format!("non-finite ONNX virial component [{a},{b}]"));
                                    break;
                                }
                                out_virial[a][b] = w;
                            }
                            if parse_err.is_some() {
                                break;
                            }
                        }
                        if parse_err.is_some() {
                            break;
                        }
                    }
                    Err(e) => { parse_err = Some(e); break; }
                },
                OnnxOutputRole::EnvForces => {
                    if let Some(ref mut env_out) = out_env_forces.as_deref_mut() {
                        match read_floats(val, 3 * n_env, &slot_name) {
                            Ok(v) => {
                                for i in 0..n_env {
                                    for a in 0..3 {
                                        let f = v[3 * i + a] * fscale;
                                        if !f.is_finite() {
                                            parse_err = Some(format!("non-finite ONNX env_force on env atom {i}"));
                                            break;
                                        }
                                        env_out[i][a] = f;
                                    }
                                    if parse_err.is_some() {
                                        break;
                                    }
                                }
                                if parse_err.is_some() {
                                    break;
                                }
                            }
                            Err(e) => { parse_err = Some(e); break; }
                        }
                    }
                }
                OnnxOutputRole::MlCharges => match read_floats(val, n, &slot_name) {
                    Ok(v) => {
                        if let Some((idx, _)) = v.iter().enumerate().find(|(_, q)| !q.is_finite()) {
                            parse_err = Some(format!("non-finite ONNX ml_charge on subset atom {idx}"));
                            break;
                        }
                        if let Ok(mut guard) = self.last_ml_charges.lock() {
                            guard.0 = true;
                            guard.1.copy_from_slice(&v);
                        }
                    }
                    Err(e) => { parse_err = Some(e); break; }
                },
            }
        }
        for v in out_vals {
            if !v.is_null() {
                unsafe { rel_value(v) };
            }
        }
        if let Some(e) = parse_err {
            return Err(e);
        }
        let e = energy.ok_or_else(|| "ONNX model produced no energy output".to_string())?;
        if !e.is_finite() {
            return Err("ONNX model returned non-finite energy".into());
        }
        Ok(e)
    }
}

impl Drop for OnnxCAbiExternalForce {
    fn drop(&mut self) {
        let rel_mem: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(94) };
        let rel_sess: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(95) };
        let rel_env: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(92) };
        if self.ort_mem_info != 0 {
            unsafe { rel_mem(self.ort_mem_info as *mut c_void) };
        }
        if self.ort_session != 0 {
            unsafe { rel_sess(self.ort_session as *mut c_void) };
        }
        if self.ort_env != 0 {
            unsafe { rel_env(self.ort_env as *mut c_void) };
        }
        unsafe { os_dl::close(self.lib_handle as *mut c_void) };
    }
}

impl ExternalForceProvider for OnnxCAbiExternalForce {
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
        self.pme_enabled
    }

    fn pme_ml_charges(&self, out_ml_charges: &mut [f64]) -> bool {
        if let Ok(guard) = self.last_ml_charges.lock()
            && guard.0
            && out_ml_charges.len() == guard.1.len()
        {
            out_ml_charges.copy_from_slice(&guard.1);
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
        self.eval_core(
            cell,
            subset_positions,
            &[],
            &[],
            &[],
            &[],
            out_forces,
            None,
            out_virial,
        )
    }

    fn evaluate_with_env(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        _env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        for f in out_env_forces.iter_mut() {
            *f = [0.0; 3];
        }
        self.eval_core(
            cell,
            subset_positions,
            env_positions,
            env_charges,
            &[],
            &[],
            out_forces,
            Some(out_env_forces),
            out_virial,
        )
    }

    fn evaluate_with_env_pme(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        _env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        for f in out_env_forces.iter_mut() {
            *f = [0.0; 3];
        }
        self.eval_core(
            cell,
            subset_positions,
            env_positions,
            env_charges,
            pme_phi,
            pme_efield,
            out_forces,
            Some(out_env_forces),
            out_virial,
        )
    }
}

// ============================================================================
// Zero-Copy File-Backed Shared-Memory MLIP Bridge (Python MLMMForceServer)
// ============================================================================

pub const SHM_MLMM_MAGIC: u64 = 0x4459_4E41_4D4C_4D4D; // "DYNAMLMM"
const SHM_STATE_IDLE: u32 = 0;
const SHM_STATE_REQ_READY: u32 = 1;
const SHM_STATE_RESP_READY: u32 = 2;
const SHM_STATE_ERROR: u32 = 3;
const SHM_STATE_SHUTDOWN: u32 = 4;

