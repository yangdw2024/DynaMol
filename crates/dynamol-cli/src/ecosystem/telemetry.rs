use super::{AMU_PER_NM3_TO_KG_M3, TELEMETRY_SCHEMA};
use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

// ── Live Incremental `telemetry.jsonl` Streamer (`dynamol.telemetry.v1`) ─────

pub struct TelemetryJsonlWriter {
    writer: BufWriter<File>,
    stage: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct TelemetryFrame<'a> {
    pub stage_override: Option<&'a str>,
    pub step: u64,
    pub time_ps: f64,
    pub pot_kj: f64,
    pub kin_kj: Option<f64>,
    pub tot_kj: Option<f64>,
    pub temp_k: Option<f64>,
    pub pressure_bar: Option<f64>,
    pub box_diag_nm: [f64; 3],
    pub total_mass_amu: f64,
    pub atoms: usize,
    pub ns_per_day: Option<f64>,
    pub vram_mib: Option<f64>,
    pub evap_count: Option<u64>,
    pub fmax_kj_mol_nm: Option<f64>,
    pub finished: bool,
    pub converged: Option<bool>,
}

impl TelemetryJsonlWriter {
    pub fn open(path: &Path, append: bool, stage: Option<String>) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create telemetry dir {}: {e}", parent.display()))?;
        }
        let file = if append {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| format!("open telemetry {}: {e}", path.display()))?
        } else {
            File::create(path).map_err(|e| format!("create telemetry {}: {e}", path.display()))?
        };
        Ok(Self {
            writer: BufWriter::new(file),
            stage,
        })
    }

    pub fn emit(&mut self, fr: TelemetryFrame<'_>) -> Result<(), String> {
        let vol = (fr.box_diag_nm[0] * fr.box_diag_nm[1] * fr.box_diag_nm[2]).max(0.0);
        let density_kg_m3 = if vol > 1e-12 && fr.total_mass_amu > 0.0 {
            Some((fr.total_mass_amu / vol) * AMU_PER_NM3_TO_KG_M3)
        } else {
            None
        };
        let mut obj = serde_json::Map::with_capacity(20);
        obj.insert("schema".into(), json!(TELEMETRY_SCHEMA));
        obj.insert("engine".into(), json!("dynamol"));
        if let Some(st) = fr.stage_override.or(self.stage.as_deref()) {
            obj.insert("stage".into(), json!(st));
        }
        obj.insert("step".into(), json!(fr.step));
        obj.insert("time_ps".into(), json!(fr.time_ps));
        obj.insert("pot_kj".into(), json!(fr.pot_kj));
        if let Some(k) = fr.kin_kj {
            obj.insert("kin_kj".into(), json!(k));
        }
        if let Some(t) = fr.tot_kj {
            obj.insert("tot_kj".into(), json!(t));
        }
        if let Some(tk) = fr.temp_k {
            obj.insert("temp_k".into(), json!(tk));
        }
        if let Some(p) = fr.pressure_bar {
            obj.insert("pressure_bar".into(), json!(p));
        }
        if vol > 0.0 {
            obj.insert("volume_nm3".into(), json!(vol));
            obj.insert("box_nm".into(), json!(fr.box_diag_nm));
        }
        if let Some(d) = density_kg_m3 {
            obj.insert("density_kg_m3".into(), json!(d));
        }
        obj.insert("atoms".into(), json!(fr.atoms));
        if let Some(nsd) = fr.ns_per_day {
            obj.insert("ns_per_day".into(), json!(nsd));
        }
        if let Some(vm) = fr.vram_mib {
            obj.insert("vram_mib".into(), json!(vm));
        }
        if let Some(ev) = fr.evap_count {
            obj.insert("evap_count".into(), json!(ev));
        }
        if let Some(fm) = fr.fmax_kj_mol_nm {
            obj.insert("fmax".into(), json!(fm));
        }
        obj.insert("finished".into(), json!(fr.finished));
        if let Some(c) = fr.converged {
            obj.insert("converged".into(), json!(c));
        }
        let line = serde_json::to_string(&Value::Object(obj)).map_err(|e| e.to_string())?;
        writeln!(self.writer, "{line}").map_err(|e| format!("write telemetry.jsonl: {e}"))?;
        self.writer
            .flush()
            .map_err(|e| format!("flush telemetry.jsonl: {e}"))?;
        Ok(())
    }
}
