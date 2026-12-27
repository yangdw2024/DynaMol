//! Reader for the parameterized, single-state GROMACS topology subset used by M2.
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};

#[derive(Clone, Debug)]
pub struct TopReadOptions {
    /// Predefined C-preprocessor macros (e.g. `POSRES -> "1"`, `gb_1 -> "0.1000 1.57e+07"`).
    pub defines: BTreeMap<String, String>,
    /// Additional force-field library directories searched when `#include` is not in the local directory.
    pub include_dirs: Vec<PathBuf>,
    /// Whether to automatically search `DYNAMOL_INCLUDE_PATH` and `GMXLIB` environment directories.
    pub search_env_gmxlib: bool,
    /// When `true`, reject any resolved `#include` outside the entry `.top` directory.
    pub strict_root_jail: bool,
}

impl Default for TopReadOptions {
    fn default() -> Self {
        Self {
            defines: BTreeMap::new(),
            include_dirs: Vec::new(),
            search_env_gmxlib: true,
            strict_root_jail: false,
        }
    }
}

#[derive(Clone, Debug)]
struct CondFrame {
    directive: String,
    line: usize,
    parent_active: bool,
    branch_active: bool,
    seen_else: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Source {
    pub file: String,
    pub line: usize,
}

#[derive(Debug, Serialize)]
pub struct Defaults {
    pub nbfunc: u32,
    pub comb_rule: u32,
    pub gen_pairs: bool,
    pub fudge_lj: f64,
    pub fudge_qq: f64,
    pub source: Source,
}

#[derive(Clone, Debug, Serialize)]
pub struct AtomType {
    /// Index in the input type table, starting from zero.
    pub index: usize,
    pub bond_type: Option<String>,
    pub atomic_number: Option<u32>,
    pub mass: f64,
    pub charge: f64,
    pub particle_type: String,
    pub sigma: f64,
    pub epsilon: f64,
    pub c6: f64,
    pub c12: f64,
    pub source: Source,
}

#[derive(Clone, Debug, Serialize)]
pub struct NonbondParam {
    pub types: [String; 2],
    pub function: u32,
    pub c6: f64,
    pub c12: f64,
    pub sigma: f64,
    pub epsilon: f64,
    pub source: Source,
}

#[derive(Clone, Debug, Serialize)]
pub struct PairType {
    pub types: [String; 2],
    pub function: u32,
    pub c6: f64,
    pub c12: f64,
    pub sigma: f64,
    pub epsilon: f64,
    pub source: Source,
}

#[derive(Clone, Debug, Serialize)]
pub struct BondType {
    pub types: [String; 2],
    pub function: u32,
    pub params: Vec<f64>,
    pub source: Source,
}

#[derive(Clone, Debug, Serialize)]
pub struct AngleType {
    pub types: [String; 3],
    pub function: u32,
    pub params: Vec<f64>,
    pub source: Source,
}

#[derive(Clone, Debug, Serialize)]
pub struct DihedralType {
    pub types: [String; 4],
    pub function: u32,
    pub params: Vec<f64>,
    pub source: Source,
}

#[derive(Clone, Debug, Serialize)]
pub struct CmapType {
    pub types: [String; 5],
    pub function: u32,
    pub n_phi: usize,
    pub n_psi: usize,
    pub grid: Vec<f64>,
    pub source: Source,
}

#[derive(Debug, Serialize)]
pub struct Atom {
    pub nr: usize,
    pub atom_type: String,
    pub resnr: usize,
    pub residue: String,
    pub name: String,
    pub cgnr: usize,
    pub charge: f64,
    pub mass: f64,
    pub source: Source,
}

#[derive(Debug, Serialize)]
pub struct Term {
    pub kind: String,
    /// One-based local atom numbers in input order.
    pub atoms: Vec<usize>,
    pub function: Option<u32>,
    /// Values in original topology units. An empty pair uses generated parameters.
    pub params: Vec<f64>,
    pub source: Source,
}

#[derive(Debug, Serialize)]
pub struct Molecule {
    pub name: String,
    pub nrexcl: usize,
    pub atoms: Vec<Atom>,
    pub terms: Vec<Term>,
    pub source: Source,
}

#[derive(Debug, Serialize)]
pub struct Block {
    pub name: String,
    pub count: usize,
    pub source: Source,
}

#[derive(Debug, Serialize)]
pub struct Topology {
    pub system: String,
    pub defaults: Defaults,
    pub atom_types: BTreeMap<String, AtomType>,
    pub nonbond_params: Vec<NonbondParam>,
    pub pair_types: Vec<PairType>,
    pub bond_types: Vec<BondType>,
    pub angle_types: Vec<AngleType>,
    pub dihedral_types: Vec<DihedralType>,
    pub cmap_types: Vec<CmapType>,
    pub templates: BTreeMap<String, Molecule>,
    pub blocks: Vec<Block>,
    /// Root-relative (slash-separated) file names and SHA-256 of the actual input bytes.
    pub files: BTreeMap<String, String>,
}

fn integer<T: FromStr>(s: &str, field: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("invalid {field}: {s}"))
}

fn number(s: &str, field: &str) -> Result<f64, String> {
    let value: f64 = integer(s, field)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("non-finite {field}: {s}"))
    }
}

fn nonnegative(s: &str, field: &str) -> Result<f64, String> {
    let v = number(s, field)?;
    if v < 0.0 {
        return Err(format!("negative {field}: {s}"));
    }
    Ok(v)
}

pub fn lj_from_raw(comb_rule: u32, v: f64, w: f64) -> (f64, f64, f64, f64) {
    if comb_rule == 1 {
        let (c6, c12) = (v, w);
        let (sigma, epsilon) = if c6 > 0.0 && c12 > 0.0 {
            let sig = (c12 / c6).powf(1.0 / 6.0);
            let eps = (c6 * c6) / (4.0 * c12);
            (sig, eps)
        } else {
            (0.0, 0.0)
        };
        (sigma, epsilon, c6, c12)
    } else {
        let (sigma, epsilon) = (v, w);
        let c6 = 4.0 * epsilon * sigma.powi(6);
        let c12 = 4.0 * epsilon * sigma.powi(12);
        (sigma, epsilon, c6, c12)
    }
}

impl Defaults {
    fn read(fields: &[&str], source: Source) -> Result<Self, String> {
        let (nb, comb, gen_pairs_s, lj_s, qq_s) = match fields {
            [nb, comb] => (*nb, *comb, "no", "1.0", "1.0"),
            [nb, comb, gp] => (*nb, *comb, *gp, "1.0", "1.0"),
            [nb, comb, gp, lj] => (*nb, *comb, *gp, *lj, "1.0"),
            [nb, comb, gp, lj, qq] => (*nb, *comb, *gp, *lj, *qq),
            _ => return Err("expected nbfunc comb-rule [gen-pairs [fudgeLJ [fudgeQQ]]]".into()),
        };
        let nbfunc = integer(nb, "nbfunc")?;
        let comb_rule = integer(comb, "comb-rule")?;
        if nbfunc != 1 || !matches!(comb_rule, 1..=3) {
            return Err(format!(
                "unsupported nbfunc {nb} or comb-rule {comb} (supported: nbfunc=1, comb-rule=1|2|3)"
            ));
        }
        let gen_pairs = match gen_pairs_s.to_ascii_lowercase().as_str() {
            "yes" => true,
            "no" => false,
            _ => return Err(format!("invalid gen-pairs value {gen_pairs_s}")),
        };
        Ok(Self {
            nbfunc,
            comb_rule,
            gen_pairs,
            fudge_lj: nonnegative(lj_s, "fudgeLJ")?,
            fudge_qq: nonnegative(qq_s, "fudgeQQ")?,
            source,
        })
    }
}

impl AtomType {
    fn read(fields: &[&str], comb_rule: u32, index: usize, source: Source) -> Result<Self, String> {
        let [_name, optional @ .., mass, charge, ptype, v_raw, w_raw] = fields else {
            return Err("incomplete atom type".into());
        };
        let (bond_type, atomic_number) = match optional {
            [] => (None, None),
            [v] if v.parse::<i64>().is_ok() => (None, Some(integer(v, "atomic number")?)),
            [bond] => (Some((*bond).to_owned()), None),
            [bond, v] => (Some((*bond).to_owned()), Some(integer(v, "atomic number")?)),
            _ => return Err("unsupported atom type field count".into()),
        };
        if !matches!(*ptype, "A" | "D" | "V") {
            return Err(format!("unsupported particle type {ptype}"));
        }
        let v = nonnegative(v_raw, if comb_rule == 1 { "c6" } else { "sigma" })?;
        let w = nonnegative(w_raw, if comb_rule == 1 { "c12" } else { "epsilon" })?;
        let (sigma, epsilon, c6, c12) = lj_from_raw(comb_rule, v, w);
        if ![sigma, epsilon, c6, c12].iter().all(|x| x.is_finite()) {
            return Err("non-finite LJ coefficients in atom type".into());
        }
        // A negative sigma has a distinct GROMACS meaning. This subset only
        // supports conventional nonnegative sigma/c6/c12 and rejects that encoding.
        Ok(Self {
            index,
            bond_type,
            atomic_number,
            mass: nonnegative(mass, "mass")?,
            charge: number(charge, "charge")?,
            particle_type: (*ptype).into(),
            sigma,
            epsilon,
            c6,
            c12,
            source,
        })
    }
}

impl Atom {
    fn read(
        fields: &[&str],
        types: &BTreeMap<String, AtomType>,
        source: Source,
    ) -> Result<Self, String> {
        let [nr, atom_type, resnr, residue, name, cgnr, optional @ ..] = fields else {
            return Err("incomplete atom definition".into());
        };
        let ty = types
            .get(*atom_type)
            .ok_or_else(|| format!("unknown atom type {atom_type}"))?;
        let (charge, mass) = match optional {
            [] => (ty.charge, ty.mass),
            [q] => (number(q, "charge")?, ty.mass),
            [q, m] => (number(q, "charge")?, nonnegative(m, "mass")?),
            _ => return Err("unsupported B-state or extra atom parameters".into()),
        };
        Ok(Self {
            nr: integer(nr, "atom number")?,
            atom_type: (*atom_type).into(),
            resnr: integer(resnr, "residue number")?,
            residue: (*residue).into(),
            name: (*name).into(),
            cgnr: integer(cgnr, "charge group")?,
            charge,
            mass,
            source,
        })
    }
}

fn indices(fields: &[&str], atom_count: usize) -> Result<Vec<usize>, String> {
    let mut atoms = Vec::with_capacity(fields.len());
    for f in fields {
        let n = integer(f, "local atom number")?;
        if n == 0 || n > atom_count {
            return Err(format!("local atom {n} outside 1..={atom_count}"));
        }
        if atoms.contains(&n) {
            return Err(format!("repeated local atom {n}"));
        }
        atoms.push(n);
    }
    Ok(atoms)
}

impl Term {
    fn read(
        kind: &str,
        fields: &[&str],
        natoms: usize,
        gen_pairs: bool,
        source: Source,
    ) -> Result<Self, String> {
        if kind == "exclusions" {
            if fields.len() < 2 {
                return Err("expected origin and at least one excluded atom".into());
            }
            return Ok(Self {
                kind: kind.into(),
                atoms: indices(fields, natoms)?,
                function: None,
                params: Vec::new(),
                source,
            });
        }
        let arity = match kind {
            "bonds" | "pairs" | "constraints" => 2,
            "angles" | "virtual_sites2" => 3,
            "dihedrals" | "virtual_sites3" => 4,
            "virtual_sites4" | "cmap" => 5,
            "settles" | "position_restraints" => 1,
            _ => return Err(format!("unsupported term {kind}")),
        };
        let (refs, tail) = fields
            .split_at_checked(arity)
            .ok_or_else(|| format!("missing atoms in {kind}"))?;
        let (f, values) = tail
            .split_first()
            .ok_or_else(|| format!("missing function in {kind}"))?;
        let function: u32 = integer(f, "function")?;
        let valid = match kind {
            "dihedrals" => matches!(function, 1 | 2 | 3 | 4 | 9),
            "angles" => matches!(function, 1 | 5),
            "virtual_sites2" => matches!(function, 1 | 2),
            "virtual_sites3" => matches!(function, 1 | 2 | 4),
            "virtual_sites4" => function == 2,
            _ => function == 1,
        };
        if !valid {
            return Err(format!("unsupported {kind} function {function}"));
        }
        let required = match (kind, function) {
            ("constraints", 1) | ("virtual_sites2", 1 | 2) => 1,
            ("angles", 5) => 4,
            ("virtual_sites3", 1 | 2) => 2,
            ("virtual_sites3", 4) | ("virtual_sites4", 2) | ("position_restraints", 1) => 3,
            ("bonds" | "pairs" | "angles" | "settles", _) => 2,
            ("dihedrals", 2) => 2,
            ("dihedrals", 3) => 6,
            ("dihedrals", _) => 3,
            ("cmap", 1) => 0,
            _ => unreachable!(),
        };
        if values.len() != required
            && !(values.is_empty() && matches!(kind, "bonds" | "angles" | "dihedrals" | "pairs"))
        {
            return Err(format!(
                "{kind}/{function} requires {required} explicit parameters (gen-pairs={gen_pairs})"
            ));
        }
        let mut params = Vec::new();
        for (i, value) in values.iter().enumerate() {
            let param = if kind == "dihedrals" && matches!(function, 1 | 4 | 9) && i == 2 {
                f64::from(integer::<u32>(value, "dihedral multiplicity")?)
            } else if kind == "pairs"
                || kind == "settles"
                || kind == "constraints"
                || kind == "position_restraints"
                || (kind == "angles" && function == 5 && i == 2)
            {
                nonnegative(value, "interaction parameter")?
            } else {
                number(value, "interaction parameter")?
            };
            params.push(param);
        }
        let atoms = indices(refs, natoms)?;
        if kind == "constraints" && params[0] <= 0.0 {
            return Err(format!(
                "invalid constraint length b0={} (must be positive)",
                params[0]
            ));
        }
        if kind == "angles" && function == 5 && params[2] == 0.0 && params[3] != 0.0 {
            return Err("invalid Urey-Bradley r13=0 with nonzero k_ub".into());
        }
        if kind == "virtual_sites3" && function == 2 && params[1] <= 0.0 {
            return Err(format!(
                "invalid virtual_sites3/2 distance d={} (must be positive)",
                params[1]
            ));
        }
        if kind == "settles" {
            if atoms[0] + 2 > natoms {
                return Err(format!(
                    "settles starting at local atom {} requires atoms {} and {} within 1..={natoms}",
                    atoms[0],
                    atoms[0] + 1,
                    atoms[0] + 2
                ));
            }
            if params[0] <= 0.0 || params[1] <= 0.0 || params[1] >= 2.0 * params[0] {
                return Err(format!(
                    "invalid settles distances dOH={} dHH={} (must satisfy 0 < dHH < 2*dOH)",
                    params[0], params[1]
                ));
            }
        }
        Ok(Self {
            kind: kind.into(),
            atoms,
            function: Some(function),
            params,
            source,
        })
    }
}

#[derive(Default)]
struct Parser {
    section: String,
    defaults: Option<Defaults>,
    atom_types: BTreeMap<String, AtomType>,
    nonbond_params: Vec<NonbondParam>,
    pair_types: Vec<PairType>,
    bond_types: Vec<BondType>,
    angle_types: Vec<AngleType>,
    dihedral_types: Vec<DihedralType>,
    cmap_types: Vec<CmapType>,
    pending_cmap: Option<(usize, CmapType)>,
    templates: BTreeMap<String, Molecule>,
    current_molecule: Option<String>,
    system: Option<String>,
    blocks: Vec<Block>,
    files: BTreeMap<String, String>,
    section_source: Option<Source>,
    section_has_data: bool,
    atom_count: usize,
    options: TopReadOptions,
    defines: BTreeMap<String, String>,
}

impl Parser {
    fn check_section(&self) -> Result<(), String> {
        if self.pending_cmap.is_some() {
            return Err("incomplete [ cmaptypes ] grid before next section".into());
        }
        if !self.section_has_data
            && matches!(
                self.section.as_str(),
                "defaults" | "system" | "moleculetype" | "atoms" | "molecules"
            )
        {
            let src = self
                .section_source
                .as_ref()
                .expect("section header recorded");
            return Err(format!(
                "{}:{}: empty [{}]",
                src.file, src.line, self.section
            ));
        }
        Ok(())
    }

    fn header(&mut self, text: &str, source: Source) -> Result<(), String> {
        self.check_section()?;
        let new = text
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or("invalid section header")?
            .trim()
            .to_ascii_lowercase();
        match new.as_str() {
            "defaults" if self.defaults.is_none() && self.section.is_empty() => {}
            "atomtypes"
            | "nonbond_params"
            | "pairtypes"
            | "bondtypes"
            | "angletypes"
            | "dihedraltypes"
            | "cmaptypes"
                if self.defaults.is_some() && self.system.is_none() =>
            {
                self.current_molecule = None;
            }
            "moleculetype" if !self.atom_types.is_empty() && self.system.is_none() => {
                self.current_molecule = None;
            }
            "atoms"
            | "bonds"
            | "angles"
            | "dihedrals"
            | "pairs"
            | "exclusions"
            | "settles"
            | "constraints"
            | "position_restraints"
            | "virtual_sites2"
            | "virtual_sites3"
            | "virtual_sites4"
            | "cmap"
                if self.current_molecule.is_some() => {}
            "system" if !self.templates.is_empty() && self.system.is_none() => {
                self.current_molecule = None;
            }
            "molecules" if self.system.is_some() => {}
            _ => return Err(format!("unsupported or misplaced section [{new}]")),
        }
        self.section = new;
        self.section_has_data = false;
        self.section_source = Some(source);
        Ok(())
    }

    fn row(&mut self, text: &str, source: Source) -> Result<(), String> {
        if text.starts_with('[') {
            return self.header(text, source);
        }
        let f: Vec<_> = text.split_whitespace().collect();
        match self.section.as_str() {
            "defaults" if self.defaults.is_none() => {
                self.defaults = Some(Defaults::read(&f, source)?);
            }
            "atomtypes" => {
                let comb_rule = self
                    .defaults
                    .as_ref()
                    .expect("defaults precede atomtypes")
                    .comb_rule;
                let ty = AtomType::read(&f, comb_rule, self.atom_types.len(), source)?;
                match self.atom_types.entry(f[0].to_owned()) {
                    Entry::Vacant(v) => {
                        v.insert(ty);
                    }
                    Entry::Occupied(_) => return Err(format!("duplicate atom type {}", f[0])),
                }
            }
            "nonbond_params" => {
                let [t1, t2, func_s, v_s, w_s] = f.as_slice() else {
                    return Err("expected i j func V W in [ nonbond_params ]".into());
                };
                let function: u32 = integer(func_s, "nonbond_params function")?;
                if function != 1 {
                    return Err(format!("unsupported nonbond_params function {function}"));
                }
                let comb_rule = self.defaults.as_ref().expect("defaults").comb_rule;
                let v = nonnegative(v_s, if comb_rule == 1 { "c6" } else { "sigma" })?;
                let w = nonnegative(w_s, if comb_rule == 1 { "c12" } else { "epsilon" })?;
                let (sigma, epsilon, c6, c12) = lj_from_raw(comb_rule, v, w);
                self.nonbond_params.push(NonbondParam {
                    types: [(*t1).into(), (*t2).into()],
                    function,
                    c6,
                    c12,
                    sigma,
                    epsilon,
                    source,
                });
            }
            "pairtypes" => {
                let [t1, t2, func_s, v_s, w_s] = f.as_slice() else {
                    return Err("expected i j func V W in [ pairtypes ]".into());
                };
                let function: u32 = integer(func_s, "pairtypes function")?;
                if function != 1 {
                    return Err(format!("unsupported pairtypes function {function}"));
                }
                let comb_rule = self.defaults.as_ref().expect("defaults").comb_rule;
                let v = nonnegative(v_s, if comb_rule == 1 { "c6" } else { "sigma" })?;
                let w = nonnegative(w_s, if comb_rule == 1 { "c12" } else { "epsilon" })?;
                let (sigma, epsilon, c6, c12) = lj_from_raw(comb_rule, v, w);
                self.pair_types.push(PairType {
                    types: [(*t1).into(), (*t2).into()],
                    function,
                    c6,
                    c12,
                    sigma,
                    epsilon,
                    source,
                });
            }
            "bondtypes" => {
                let (refs, tail) = f
                    .split_at_checked(2)
                    .ok_or("expected i j func b0 kb in [ bondtypes ]")?;
                let (func_s, values) = tail.split_first().ok_or("missing function in [ bondtypes ]")?;
                let function: u32 = integer(func_s, "bondtypes function")?;
                if function != 1 || values.len() != 2 {
                    return Err(format!("bondtypes/{function} requires 2 parameters"));
                }
                let params = vec![
                    number(values[0], "bondtypes b0")?,
                    number(values[1], "bondtypes kb")?,
                ];
                self.bond_types.push(BondType {
                    types: [refs[0].into(), refs[1].into()],
                    function,
                    params,
                    source,
                });
            }
            "angletypes" => {
                let (refs, tail) = f
                    .split_at_checked(3)
                    .ok_or("expected i j k func params in [ angletypes ]")?;
                let (func_s, values) = tail.split_first().ok_or("missing function in [ angletypes ]")?;
                let function: u32 = integer(func_s, "angletypes function")?;
                let req = match function {
                    1 => 2,
                    5 => 4,
                    _ => return Err(format!("unsupported angletypes function {function}")),
                };
                if values.len() != req {
                    return Err(format!("angletypes/{function} requires {req} parameters"));
                }
                let mut params = Vec::with_capacity(req);
                for (idx, val) in values.iter().enumerate() {
                    let p = if function == 5 && idx == 2 {
                        nonnegative(val, "angletypes r13")?
                    } else {
                        number(val, "angletypes parameter")?
                    };
                    params.push(p);
                }
                if function == 5 && params[2] == 0.0 && params[3] != 0.0 {
                    return Err("invalid angletypes Urey-Bradley r13=0 with nonzero k_ub".into());
                }
                self.angle_types.push(AngleType {
                    types: [refs[0].into(), refs[1].into(), refs[2].into()],
                    function,
                    params,
                    source,
                });
            }
            "dihedraltypes" => {
                let (refs, tail) = f
                    .split_at_checked(4)
                    .ok_or("expected i j k l func params in [ dihedraltypes ]")?;
                let (func_s, values) = tail
                    .split_first()
                    .ok_or("missing function in [ dihedraltypes ]")?;
                let function: u32 = integer(func_s, "dihedraltypes function")?;
                let req = match function {
                    1 | 4 | 9 => 3,
                    2 => 2,
                    3 => 6,
                    _ => return Err(format!("unsupported dihedraltypes function {function}")),
                };
                if values.len() != req {
                    return Err(format!("dihedraltypes/{function} requires {req} parameters"));
                }
                let mut params = Vec::with_capacity(req);
                for (idx, val) in values.iter().enumerate() {
                    let p = if matches!(function, 1 | 4 | 9) && idx == 2 {
                        f64::from(integer::<u32>(val, "dihedral multiplicity")?)
                    } else {
                        number(val, "dihedraltypes parameter")?
                    };
                    params.push(p);
                }
                self.dihedral_types.push(DihedralType {
                    types: [refs[0].into(), refs[1].into(), refs[2].into(), refs[3].into()],
                    function,
                    params,
                    source,
                });
            }
            "cmaptypes" => {
                if let Some((expected, mut ct)) = self.pending_cmap.take() {
                    for val in &f {
                        ct.grid.push(number(val, "cmaptypes grid energy")?);
                    }
                    if ct.grid.len() > expected {
                        return Err(format!(
                            "cmaptypes grid has {} values, expected {expected}",
                            ct.grid.len()
                        ));
                    } else if ct.grid.len() == expected {
                        self.cmap_types.push(ct);
                    } else {
                        self.pending_cmap = Some((expected, ct));
                    }
                } else {
                    let (refs, tail) = f
                        .split_at_checked(5)
                        .ok_or("expected i j k l m func nphi npsi in [ cmaptypes ]")?;
                    for t in refs {
                        let known = self.atom_types.contains_key(*t)
                            || self.atom_types.values().any(|at| at.bond_type.as_deref() == Some(*t));
                        if *t != "X" && !known {
                            return Err(format!("unknown atom type {t} in [ cmaptypes ]"));
                        }
                    }
                    if tail.len() < 3 {
                        return Err("missing func nphi npsi in [ cmaptypes ]".into());
                    }
                    let function: u32 = integer(tail[0], "cmaptypes function")?;
                    if function != 1 {
                        return Err(format!("unsupported cmaptypes function {function}"));
                    }
                    let n_phi: usize = integer(tail[1], "cmaptypes nphi")?;
                    let n_psi: usize = integer(tail[2], "cmaptypes npsi")?;
                    if n_phi < 4 || n_psi < 4 {
                        return Err("cmaptypes grid dimensions must be >= 4".into());
                    }
                    let expected = n_phi * n_psi;
                    let mut grid = Vec::with_capacity(expected);
                    for val in &tail[3..] {
                        grid.push(number(val, "cmaptypes grid energy")?);
                    }
                    let ct = CmapType {
                        types: [
                            refs[0].into(),
                            refs[1].into(),
                            refs[2].into(),
                            refs[3].into(),
                            refs[4].into(),
                        ],
                        function,
                        n_phi,
                        n_psi,
                        grid,
                        source,
                    };
                    if ct.grid.len() > expected {
                        return Err(format!(
                            "cmaptypes grid has {} values, expected {expected}",
                            ct.grid.len()
                        ));
                    } else if ct.grid.len() == expected {
                        self.cmap_types.push(ct);
                    } else {
                        self.pending_cmap = Some((expected, ct));
                    }
                }
            }
            "moleculetype" if !self.section_has_data => {
                let [name, nrexcl] = f.as_slice() else {
                    return Err("expected name and nrexcl".into());
                };
                match self.templates.entry((*name).to_string()) {
                    Entry::Vacant(v) => {
                        v.insert(Molecule {
                            name: (*name).into(),
                            nrexcl: integer(nrexcl, "nrexcl")?,
                            atoms: Vec::new(),
                            terms: Vec::new(),
                            source,
                        });
                    }
                    Entry::Occupied(_) => return Err(format!("duplicate molecule type {name}")),
                }
                self.current_molecule = Some((*name).into());
            }
            "atoms"
            | "bonds"
            | "angles"
            | "dihedrals"
            | "pairs"
            | "exclusions"
            | "settles"
            | "constraints"
            | "position_restraints"
            | "virtual_sites2"
            | "virtual_sites3"
            | "virtual_sites4"
            | "cmap" => {
                let name = self
                    .current_molecule
                    .as_ref()
                    .ok_or("expected molecule type definition")?;
                let molecule = self
                    .templates
                    .get_mut(name)
                    .expect("current molecule exists");
                if self.section == "atoms" {
                    let atom = Atom::read(&f, &self.atom_types, source)?;
                    if atom.nr != molecule.atoms.len() + 1 || !molecule.terms.is_empty() {
                        return Err(format!(
                            "atoms must be consecutive from one and precede interactions in {name}"
                        ));
                    }
                    molecule.atoms.push(atom);
                } else {
                    let gen_pairs = self
                        .defaults
                        .as_ref()
                        .expect("defaults precede molecules")
                        .gen_pairs;
                    molecule.terms.push(Term::read(
                        &self.section,
                        &f,
                        molecule.atoms.len(),
                        gen_pairs,
                        source,
                    )?);
                }
            }
            "system" if self.system.is_none() => self.system = Some(text.into()),
            "molecules" => {
                let [name, n] = f.as_slice() else {
                    return Err("expected molecule type and count".into());
                };
                let mol = self
                    .templates
                    .get(*name)
                    .ok_or_else(|| format!("unknown molecule type {name}"))?;
                let count: usize = integer(n, "molecule count")?;
                let size = mol
                    .atoms
                    .len()
                    .checked_mul(count)
                    .ok_or("atom count overflow")?;
                self.atom_count = self
                    .atom_count
                    .checked_add(size)
                    .ok_or("total atom count overflow")?;
                if count != 0 {
                    for atom in &mol.atoms {
                        let is_vsite = mol.terms.iter().any(|t| {
                            matches!(
                                t.kind.as_str(),
                                "virtual_sites2" | "virtual_sites3" | "virtual_sites4"
                            ) && t.atoms.first() == Some(&atom.nr)
                        });
                        if atom.mass < 0.0 || (atom.mass == 0.0 && !is_vsite) {
                            return Err(format!(
                                "nonpositive mass of instantiated {name} atom {} ({}:{})",
                                atom.nr, atom.source.file, atom.source.line
                            ));
                        }
                        if is_vsite && atom.mass != 0.0 {
                            return Err(format!(
                                "virtual_sites target of instantiated {name} atom {} must have zero mass ({}:{})",
                                atom.nr, atom.source.file, atom.source.line
                            ));
                        }
                    }
                }
                self.blocks.push(Block {
                    name: (*name).into(),
                    count,
                    source,
                });
            }
            other => return Err(format!("unexpected data in [{}]", other)),
        }
        self.section_has_data = true;
        Ok(())
    }

    fn expand_macros(&self, raw: &str) -> String {
        if self.defines.is_empty() {
            return raw.to_string();
        }
        let mut current = raw.to_string();
        for _ in 0..8 {
            let mut changed = false;
            let mut out_tokens = Vec::new();
            for tok in current.split_whitespace() {
                if let Some(val) = self.defines.get(tok) {
                    changed = true;
                    if !val.is_empty() {
                        out_tokens.push(val.as_str());
                    }
                } else {
                    out_tokens.push(tok);
                }
            }
            if !changed {
                return current;
            }
            current = out_tokens.join(" ");
        }
        current
    }

    fn resolve_include_target(
        &self,
        root: &Path,
        current_file: &Path,
        rel_include: &Path,
    ) -> Result<(PathBuf, String), String> {
        let parent = current_file.parent().ok_or("missing include directory")?;
        let local_candidate = parent.join(rel_include);
        let mut extra_dirs = self.options.include_dirs.clone();
        if self.options.search_env_gmxlib {
            for var in ["DYNAMOL_INCLUDE_PATH", "GMXLIB"] {
                if let Some(val) = std::env::var_os(var) {
                    for dir in std::env::split_paths(&val) {
                        if !dir.as_os_str().is_empty() {
                            extra_dirs.push(dir);
                        }
                    }
                }
            }
        }

        let mut found: Option<(PathBuf, Option<PathBuf>)> = None;
        if local_candidate.is_file() {
            found = Some((local_candidate.clone(), None));
        } else {
            for dir in &extra_dirs {
                let cand = dir.join(rel_include);
                if cand.is_file() {
                    found = Some((cand, Some(dir.clone())));
                    break;
                }
            }
        }

        let (target_path, matched_inc_dir) = found.unwrap_or((local_candidate, None));
        let canon = fs::canonicalize(&target_path)
            .map_err(|e| format!("{}: {e}", rel_include.display()))?;

        if let Ok(rel) = canon.strip_prefix(root) {
            let label = rel
                .to_str()
                .ok_or("input file name is not UTF-8")?
                .replace('\\', "/");
            return Ok((canon, label));
        }
        if self.options.strict_root_jail {
            return Err(format!("include outside the input root: {}", canon.display()));
        }
        if let Some(inc_root) = matched_inc_dir
            && let Ok(canon_inc) = fs::canonicalize(&inc_root)
            && let Ok(rel) = canon.strip_prefix(&canon_inc)
        {
            let label = rel
                .to_str()
                .ok_or("input file name is not UTF-8")?
                .replace('\\', "/");
            return Ok((canon, label));
        }
        let fallback_label = rel_include
            .to_str()
            .ok_or("input file name is not UTF-8")?
            .replace('\\', "/");
        Ok((canon, fallback_label))
    }

    fn file(
        &mut self,
        root: &Path,
        file: &Path,
        explicit_label: Option<String>,
        stack: &mut Vec<PathBuf>,
    ) -> Result<(), String> {
        let file = fs::canonicalize(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let label = if let Some(lbl) = explicit_label {
            lbl
        } else if let Ok(rel) = file.strip_prefix(root) {
            rel.to_str()
                .ok_or("input file name is not UTF-8")?
                .replace('\\', "/")
        } else if self.options.strict_root_jail {
            return Err(format!("include outside the input root: {}", file.display()));
        } else {
            file.file_name()
                .and_then(|n| n.to_str())
                .ok_or("input file name is not UTF-8")?
                .to_string()
        };
        if stack.contains(&file) {
            return Err(format!("include cycle at {label}"));
        }
        if stack.len() >= 64 {
            return Err(format!("maximum include depth exceeded at {label}"));
        }
        let bytes = fs::read(&file).map_err(|e| format!("{label}: {e}"))?;
        // GROMACS .top/.itp files on Windows frequently contain non-UTF-8 (e.g. GBK) bytes
        // inside `;` comments. Hash exact raw bytes and lossy-decode text so comments never fail.
        let text_owned = String::from_utf8_lossy(&bytes);
        let text: &str = text_owned.as_ref();
        self.files
            .insert(label.clone(), format!("{:x}", Sha256::digest(&bytes)));
        stack.push(file.clone());
        let mut cond_stack: Vec<CondFrame> = Vec::new();
        let mut cont_buf = String::new();
        let mut cont_line = 1usize;
        let mut continuing = false;
        let lines: Vec<&str> = text.trim_start_matches('\u{feff}').lines().collect();
        for (n, raw_line) in lines.iter().enumerate() {
            let stripped = raw_line.split_once(';').map_or(*raw_line, |(s, _)| s).trim();
            if continuing && stripped.is_empty() && n + 1 < lines.len() {
                continue;
            }
            let is_cont = stripped.ends_with('\\');
            let piece = if is_cont {
                stripped.strip_suffix('\\').unwrap_or(stripped).trim_end()
            } else {
                stripped
            };
            if cont_buf.is_empty() {
                cont_line = n + 1;
            } else if !piece.is_empty() {
                cont_buf.push(' ');
            }
            cont_buf.push_str(piece);
            if is_cont && n + 1 < lines.len() {
                continuing = true;
                continue;
            }
            continuing = false;
            let text = cont_buf.trim();
            if text.is_empty() {
                cont_buf.clear();
                continue;
            }
            let is_active = cond_stack
                .last()
                .is_none_or(|f| f.parent_active && f.branch_active);
            let source = Source {
                file: label.clone(),
                line: cont_line,
            };
            if let Some(command) = text.strip_prefix('#') {
                let (directive, arg) = command
                    .trim()
                    .split_once(char::is_whitespace)
                    .unwrap_or((command.trim(), ""));
                let arg = arg.trim();
                match directive {
                    "ifdef" => {
                        let name = arg.split_whitespace().next().unwrap_or("");
                        if name.is_empty() {
                            return Err(format!("{label}:{cont_line}: #ifdef requires a macro name"));
                        }
                        let cond = is_active && self.defines.contains_key(name);
                        cond_stack.push(CondFrame {
                            directive: format!("ifdef {name}"),
                            line: cont_line,
                            parent_active: is_active,
                            branch_active: cond,
                            seen_else: false,
                        });
                    }
                    "ifndef" => {
                        let name = arg.split_whitespace().next().unwrap_or("");
                        if name.is_empty() {
                            return Err(format!("{label}:{cont_line}: #ifndef requires a macro name"));
                        }
                        let cond = is_active && !self.defines.contains_key(name);
                        cond_stack.push(CondFrame {
                            directive: format!("ifndef {name}"),
                            line: cont_line,
                            parent_active: is_active,
                            branch_active: cond,
                            seen_else: false,
                        });
                    }
                    "else" => {
                        let Some(top_frame) = cond_stack.last_mut() else {
                            return Err(format!(
                                "{label}:{cont_line}: stray #else without matching #ifdef/#ifndef"
                            ));
                        };
                        if top_frame.seen_else {
                            return Err(format!("{label}:{cont_line}: duplicate #else in conditional block"));
                        }
                        top_frame.seen_else = true;
                        top_frame.branch_active = top_frame.parent_active && !top_frame.branch_active;
                    }
                    "endif" => {
                        if cond_stack.pop().is_none() {
                            return Err(format!(
                                "{label}:{cont_line}: stray #endif without matching #ifdef/#ifndef"
                            ));
                        }
                    }
                    "define" => {
                        if is_active {
                            let (name, val) = arg
                                .split_once(char::is_whitespace)
                                .map_or((arg, ""), |(k, v)| (k.trim(), v.trim()));
                            if name.is_empty() {
                                return Err(format!("{label}:{cont_line}: #define requires a macro name"));
                            }
                            self.defines.insert(name.to_string(), val.to_string());
                        }
                    }
                    "undef" => {
                        if is_active {
                            let name = arg.split_whitespace().next().unwrap_or("");
                            if name.is_empty() {
                                return Err(format!("{label}:{cont_line}: #undef requires a macro name"));
                            }
                            self.defines.remove(name);
                        }
                    }
                    "include" => {
                        if is_active {
                            let path_str = arg
                                .strip_prefix('"')
                                .and_then(|s| s.strip_suffix('"'))
                                .filter(|s| !s.is_empty() && !s.contains('"'))
                                .or_else(|| {
                                    arg.strip_prefix('<')
                                        .and_then(|s| s.strip_suffix('>'))
                                        .filter(|s| !s.is_empty() && !s.contains('>'))
                                })
                                .ok_or_else(|| {
                                    format!("{label}:{cont_line}: expected a quoted relative include path")
                                })?;
                            let include = Path::new(path_str);
                            if include.has_root()
                                || path_str.contains(':')
                                || include
                                    .components()
                                    .any(|p| matches!(p, std::path::Component::Prefix(_)))
                            {
                                return Err(format!("{label}:{cont_line}: include must be relative"));
                            }
                            let (resolved_path, inc_label) = self
                                .resolve_include_target(root, &file, include)
                                .map_err(|e| format!("{label}:{cont_line}: {e}"))?;
                            self.file(root, &resolved_path, Some(inc_label), stack)
                                .map_err(|e| format!("{label}:{cont_line}: {e}"))?;
                        }
                    }
                    _ => {
                        if is_active {
                            return Err(format!(
                                "{label}:{cont_line}: unsupported preprocessor directive #{directive}"
                            ));
                        }
                    }
                }
            } else if is_active {
                let expanded = if text.starts_with('[') {
                    text.to_string()
                } else {
                    self.expand_macros(text)
                };
                self.row(&expanded, source)
                    .map_err(|e| format!("{label}:{cont_line}: {e}"))?;
            }
            cont_buf.clear();
        }
        if let Some(unclosed) = cond_stack.last() {
            return Err(format!(
                "{label}:{}: unclosed #{}",
                unclosed.line, unclosed.directive
            ));
        }
        stack.pop();
        Ok(())
    }

    fn finish(mut self) -> Result<Topology, String> {
        self.check_section()?;
        let defaults = self.defaults.ok_or("missing [defaults]")?;
        let system = self.system.ok_or("missing [system]")?;
        for mol in self.templates.values() {
            if mol.atoms.is_empty() {
                return Err(format!(
                    "{}:{}: molecule {} has no atoms",
                    mol.source.file, mol.source.line, mol.name
                ));
            }
        }
        if self.blocks.is_empty() || self.atom_count == 0 {
            return Err("missing populated [molecules]".into());
        }

        let btype_of = |atype: &str| -> String {
            self.atom_types
                .get(atype)
                .and_then(|at| at.bond_type.as_ref())
                .cloned()
                .unwrap_or_else(|| atype.to_string())
        };
        let lookup_bond = |t0: &str, t1: &str, funct: u32| -> Option<Vec<f64>> {
            self.bond_types
                .iter()
                .rev()
                .find(|bt| {
                    bt.function == funct
                        && ((bt.types[0] == t0 && bt.types[1] == t1)
                            || (bt.types[0] == t1 && bt.types[1] == t0))
                })
                .map(|bt| bt.params.clone())
        };
        let lookup_angle = |t0: &str, t1: &str, t2: &str, funct: u32| -> Option<Vec<f64>> {
            self.angle_types
                .iter()
                .rev()
                .find(|at| {
                    at.function == funct
                        && at.types[1] == t1
                        && ((at.types[0] == t0 && at.types[2] == t2)
                            || (at.types[0] == t2 && at.types[2] == t0))
                })
                .map(|at| at.params.clone())
        };
        let lookup_dihedral = |t: [&str; 4], funct: u32| -> Vec<Vec<f64>> {
            let mut best_score: Option<(usize, usize)> = None;
            let mut best_pattern: Option<[String; 4]> = None;
            for dt in &self.dihedral_types {
                if dt.function != funct {
                    continue;
                }
                let fwd = (0..4).all(|k| dt.types[k] == t[k] || dt.types[k] == "X");
                let rev = (0..4).all(|k| dt.types[k] == t[3 - k] || dt.types[k] == "X");
                if !fwd && !rev {
                    continue;
                }
                let exact = (0..4).filter(|&k| dt.types[k] != "X").count();
                let mid_exact =
                    usize::from(dt.types[1] != "X") + usize::from(dt.types[2] != "X");
                let score = (exact, mid_exact);
                if best_score.is_none_or(|b| score >= b) {
                    best_score = Some(score);
                    best_pattern = Some(dt.types.clone());
                }
            }
            let Some(pat) = best_pattern else {
                return Vec::new();
            };
            let rev_pat = [
                pat[3].as_str(),
                pat[2].as_str(),
                pat[1].as_str(),
                pat[0].as_str(),
            ];
            let matches_pat = |dt_types: &[String; 4]| -> bool {
                dt_types == &pat
                    || (dt_types[0] == rev_pat[0]
                        && dt_types[1] == rev_pat[1]
                        && dt_types[2] == rev_pat[2]
                        && dt_types[3] == rev_pat[3])
            };
            if funct == 9 {
                let mut out: Vec<Vec<f64>> = Vec::new();
                for dt in &self.dihedral_types {
                    if dt.function == funct && matches_pat(&dt.types) {
                        out.push(dt.params.clone());
                    }
                }
                out
            } else {
                self.dihedral_types
                    .iter()
                    .rev()
                    .find(|dt| dt.function == funct && matches_pat(&dt.types))
                    .map(|dt| vec![dt.params.clone()])
                    .unwrap_or_default()
            }
        };

        for mol in self.templates.values_mut() {
            let mut resolved_terms = Vec::with_capacity(mol.terms.len());
            for term in std::mem::take(&mut mol.terms) {
                if !term.params.is_empty() {
                    resolved_terms.push(term);
                    continue;
                }
                let Some(funct) = term.function else {
                    resolved_terms.push(term);
                    continue;
                };
                match term.kind.as_str() {
                    "bonds" => {
                        let a0 = &mol.atoms[term.atoms[0] - 1].atom_type;
                        let a1 = &mol.atoms[term.atoms[1] - 1].atom_type;
                        let b0 = btype_of(a0);
                        let b1 = btype_of(a1);
                        let params = lookup_bond(&b0, &b1, funct)
                            .or_else(|| lookup_bond(a0, a1, funct))
                            .ok_or_else(|| {
                                format!(
                                    "{}:{}: no matching [ bondtypes ] for ({b0}, {b1}, funct={funct})",
                                    term.source.file, term.source.line
                                )
                            })?;
                        resolved_terms.push(Term { params, ..term });
                    }
                    "angles" => {
                        let a0 = &mol.atoms[term.atoms[0] - 1].atom_type;
                        let a1 = &mol.atoms[term.atoms[1] - 1].atom_type;
                        let a2 = &mol.atoms[term.atoms[2] - 1].atom_type;
                        let b0 = btype_of(a0);
                        let b1 = btype_of(a1);
                        let b2 = btype_of(a2);
                        let params = lookup_angle(&b0, &b1, &b2, funct)
                            .or_else(|| lookup_angle(a0, a1, a2, funct))
                            .ok_or_else(|| {
                                format!(
                                    "{}:{}: no matching [ angletypes ] for ({b0}, {b1}, {b2}, funct={funct})",
                                    term.source.file, term.source.line
                                )
                            })?;
                        resolved_terms.push(Term { params, ..term });
                    }
                    "dihedrals" => {
                        let a: [&str; 4] = std::array::from_fn(|k| {
                            mol.atoms[term.atoms[k] - 1].atom_type.as_str()
                        });
                        let b: [String; 4] = std::array::from_fn(|k| btype_of(a[k]));
                        let b_refs: [&str; 4] = std::array::from_fn(|k| b[k].as_str());
                        let mut matches = lookup_dihedral(b_refs, funct);
                        if matches.is_empty() {
                            matches = lookup_dihedral(a, funct);
                        }
                        if matches.is_empty() {
                            return Err(format!(
                                "{}:{}: no matching [ dihedraltypes ] for ({}, {}, {}, {}, funct={funct})",
                                term.source.file, term.source.line, b[0], b[1], b[2], b[3]
                            ));
                        }
                        for p in matches {
                            resolved_terms.push(Term {
                                kind: term.kind.clone(),
                                atoms: term.atoms.clone(),
                                function: term.function,
                                params: p,
                                source: term.source.clone(),
                            });
                        }
                    }
                    "pairs" => {
                        let a0 = &mol.atoms[term.atoms[0] - 1].atom_type;
                        let a1 = &mol.atoms[term.atoms[1] - 1].atom_type;
                        let has_pt = self.pair_types.iter().any(|pt| {
                            pt.function == funct
                                && ((pt.types[0] == *a0 && pt.types[1] == *a1)
                                    || (pt.types[0] == *a1 && pt.types[1] == *a0))
                        });
                        if !has_pt && !defaults.gen_pairs {
                            return Err(format!(
                                "{}:{}: unresolved [ pairs ] ({a0}, {a1}) with gen-pairs=no and no matching [ pairtypes ]",
                                term.source.file, term.source.line
                            ));
                        }
                        resolved_terms.push(term);
                    }
                    "cmap" => {
                        let a: [&str; 5] = std::array::from_fn(|k| {
                            mol.atoms[term.atoms[k] - 1].atom_type.as_str()
                        });
                        let b: [String; 5] = std::array::from_fn(|k| btype_of(a[k]));
                        let b_refs: [&str; 5] = std::array::from_fn(|k| b[k].as_str());
                        let match_cmap = |targets: [&str; 5]| {
                            self.cmap_types
                                .iter()
                                .enumerate()
                                .filter(|(_, ct)| ct.function == funct)
                                .filter_map(|(ci, ct)| {
                                    let mut wilds = 0usize;
                                    for (p, t) in ct.types.iter().zip(targets.iter()) {
                                        if p.as_str() == *t {
                                            continue;
                                        } else if p.as_str() == "X" {
                                            wilds += 1;
                                        } else {
                                            return None;
                                        }
                                    }
                                    Some((wilds, ci))
                                })
                                .min_by_key(|(w, _)| *w)
                                .map(|(_, ci)| ci)
                        };
                        let cmap_idx = match_cmap(b_refs)
                            .or_else(|| match_cmap(a))
                            .ok_or_else(|| {
                                format!(
                                    "{}:{}: no matching [ cmaptypes ] for ({}, {}, {}, {}, {}, funct={funct})",
                                    term.source.file, term.source.line, b[0], b[1], b[2], b[3], b[4]
                                )
                            })?;
                        resolved_terms.push(Term {
                            kind: term.kind.clone(),
                            atoms: term.atoms.clone(),
                            function: term.function,
                            params: vec![cmap_idx as f64],
                            source: term.source.clone(),
                        });
                    }
                    _ => resolved_terms.push(term),
                }
            }
            mol.terms = resolved_terms;
        }

        Ok(Topology {
            defaults,
            system,
            atom_types: self.atom_types,
            nonbond_params: self.nonbond_params,
            pair_types: self.pair_types,
            bond_types: self.bond_types,
            angle_types: self.angle_types,
            dihedral_types: self.dihedral_types,
            cmap_types: self.cmap_types,
            templates: self.templates,
            blocks: self.blocks,
            files: self.files,
        })
    }
}

pub fn read_top(path: &Path) -> Result<Topology, String> {
    read_top_with_options(path, &TopReadOptions::default())
}

pub fn read_top_with_options(path: &Path, options: &TopReadOptions) -> Result<Topology, String> {
    let entry = fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let root = entry.parent().ok_or("topology has no input directory")?;
    let mut parser = Parser {
        defines: options.defines.clone(),
        options: options.clone(),
        ..Parser::default()
    };
    parser.file(root, &entry, None, &mut Vec::new())?;
    parser
        .finish()
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const HEADER: &str =
        "[defaults]\n1 2 yes 0.5 1\n[atomtypes]\nX 6 12 0.25 A 0.3 0.1\nW 0 0 A 0.3 0.1\n";
    const MOL: &str =
        "[moleculetype]\nM 3\n[atoms]\n1 X 1 MOL A 1\n2 X 1 MOL B 1 -0.5 15\n[pairs]\n1 2 1\n";
    const END: &str = "[system]\nTest\n[molecules]\nM 2\nM 1\n";

    struct Inputs(PathBuf);
    impl Inputs {
        fn new(top: &str, itp: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "dynamol-top-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            fs::write(dir.join("x.top"), top).unwrap();
            fs::write(dir.join("mol.itp"), itp).unwrap();
            Self(dir)
        }
        fn parse(&self) -> Result<Topology, String> {
            read_top(&self.0.join("x.top"))
        }
    }
    impl Drop for Inputs {
        fn drop(&mut self) {
            for f in ["x.top", "mol.itp"] {
                fs::remove_file(self.0.join(f)).unwrap();
            }
            fs::remove_dir(&self.0).unwrap();
        }
    }

    #[test]
    fn preserve_sources_block_order_and_pair_parameters() {
        for (pair, expected) in [("1 2 1", vec![]), ("1 2 1 0.31 0.53", vec![0.31, 0.53])] {
            let mol = MOL.replace("1 2 1\n", &format!("{pair}\n"));
            let inputs = Inputs::new(&format!("{HEADER}#include \"mol.itp\"\n{END}"), &mol);
            let top = inputs.parse().unwrap();
            assert_eq!(
                top.files["mol.itp"],
                format!("{:x}", Sha256::digest(mol.as_bytes()))
            );
            assert_eq!(
                top.blocks.iter().map(|b| b.count).collect::<Vec<_>>(),
                [2, 1]
            );
            let m = &top.templates["M"];
            assert_eq!(m.terms[0].params, expected);
            assert_eq!(m.terms[0].source.file, "mol.itp");
            assert_eq!(m.terms[0].source.line, 7);
            assert_eq!(m.atoms[0].charge, 0.25);
            assert_eq!(m.atoms[0].mass, 12.0);
            assert_eq!(m.atoms[1].mass, 15.0);
            assert_eq!(top.atom_types["W"].mass, 0.0);
        }
    }

    #[test]
    fn refuse_unresolved_or_invalid_input_with_location() {
        let base = format!("{HEADER}#include \"mol.itp\"\n{END}");
        let cases = [
            (base.replace("yes", "no"), MOL.into(), "mol.itp:7"),
            (
                base.clone(),
                MOL.replace("1 2 1\n", "1 3 1\n"),
                "local atom 3",
            ),
            (
                base.clone(),
                MOL.replace("1 X ", "1 Y "),
                "unknown atom type Y",
            ),
            (base.clone(), MOL.replace("2 X 1", "3 X 1"), "consecutive"),
            (
                base.clone(),
                MOL.replace("1 2 1\n", "1 2 2\n"),
                "unsupported pairs function 2",
            ),
            (
                base.clone(),
                MOL.replace("-0.5", "NaN"),
                "non-finite charge",
            ),
            (base.clone(), "#include \"x.top\"".into(), "include cycle"),
            (
                base.clone(),
                "#ifdef POSITION_RESTRAINTS".into(),
                "unclosed #ifdef POSITION_RESTRAINTS",
            ),
            (
                base.clone(),
                "#pragma once".into(),
                "unsupported preprocessor directive",
            ),
            (
                base.clone(),
                MOL.replace("[pairs]", "[unsupported_section]"),
                "[unsupported_section]",
            ),
            (
                base.clone(),
                MOL.replace("1 X ", "1 W "),
                "nonpositive mass",
            ),
            (
                base.replace("M 2\n", "M 18446744073709551615\n"),
                MOL.into(),
                "overflow",
            ),
            (
                base.replace("M 2\n", "Q 2\n"),
                MOL.into(),
                "unknown molecule type Q",
            ),
        ];
        for (top, mol, msg) in cases {
            let e = Inputs::new(&top, &mol).parse().unwrap_err();
            assert!(e.contains(msg), "{e}: expected {msg}");
            assert!(e.contains("x.top:"), "{e}");
        }
    }

    #[test]
    fn parses_settles_and_rejects_invalid_geometry() {
        let header = "[defaults]\n1 2 yes 0.5 0.8333\n[atomtypes]\nOW 8 15.9994 0.0 A 0.315061 0.636386\nHW 1 1.008 0.0 A 0.0 0.0\n";
        let valid_sol = "[moleculetype]\nSOL 2\n[atoms]\n1 OW 1 SOL OW 1 -0.834 15.9994\n2 HW 1 SOL HW1 1 0.417 1.008\n3 HW 1 SOL HW2 1 0.417 1.008\n[settles]\n1 1 0.09572 0.15139\n[exclusions]\n1 2 3\n2 1 3\n3 1 2\n";
        let top = format!("{header}#include \"mol.itp\"\n[system]\nWater\n[molecules]\nSOL 2\n");
        let parsed = Inputs::new(&top, valid_sol).parse().unwrap();
        let sol = &parsed.templates["SOL"];
        let settles: Vec<_> = sol.terms.iter().filter(|t| t.kind == "settles").collect();
        assert_eq!(settles.len(), 1);
        assert_eq!(settles[0].function, Some(1));
        assert_eq!(settles[0].atoms, vec![1]);
        assert!((settles[0].params[0] - 0.09572).abs() < 1e-12);
        assert!((settles[0].params[1] - 0.15139).abs() < 1e-12);

        // Triangle inequality violation: dHH >= 2*dOH
        let bad_tri = valid_sol.replace("0.09572 0.15139", "0.09572 0.20000");
        let err = Inputs::new(&top, &bad_tri).parse().unwrap_err();
        assert!(err.contains("0 < dHH < 2*dOH"), "unexpected error: {err}");
    }

    #[test]
    fn parses_urey_bradley_angles_and_constraints_funct1() {
        let header = "[defaults]\n1 2 yes 0.5 0.8333\n[atomtypes]\nCA 6 12.011 0.0 A 0.355 0.29288\n";
        let mol = "[moleculetype]\nCHARMM 3\n[atoms]\n1 CA 1 RES C1 1 0.0 12.011\n2 CA 1 RES C2 1 0.0 12.011\n3 CA 1 RES C3 1 0.0 12.011\n[angles]\n1 2 3 5 120.0 334.72 0.241 29288.0\n[constraints]\n1 2 1 0.139\n";
        let top = format!("{header}#include \"mol.itp\"\n[system]\nUB\n[molecules]\nCHARMM 1\n");
        let parsed = Inputs::new(&top, mol).parse().unwrap();
        let ch = &parsed.templates["CHARMM"];
        let ang: Vec<_> = ch.terms.iter().filter(|t| t.kind == "angles").collect();
        assert_eq!(ang.len(), 1);
        assert_eq!(ang[0].function, Some(5));
        assert_eq!(ang[0].params.len(), 4);
        let con: Vec<_> = ch.terms.iter().filter(|t| t.kind == "constraints").collect();
        assert_eq!(con.len(), 1);
        assert_eq!(con[0].function, Some(1));
        assert!((con[0].params[0] - 0.139).abs() < 1e-12);

        let bad_con = mol.replace("1 2 1 0.139", "1 2 1 0.0");
        assert!(Inputs::new(&top, &bad_con).parse().unwrap_err().contains("positive"));
        let bad_con_fn = mol.replace("1 2 1 0.139", "1 2 2 0.139");
        assert!(Inputs::new(&top, &bad_con_fn).parse().unwrap_err().contains("unsupported constraints function 2"));
        let bad_ub = mol.replace("120.0 334.72 0.241 29288.0", "120.0 334.72");
        assert!(Inputs::new(&top, &bad_ub).parse().unwrap_err().contains("angles/5 requires 4"));
    }

    #[test]
    fn parses_virtual_sites3_and_massless_dummy_atomtype() {
        let header = "[defaults]\n1 2 yes 0.5 0.8333\n[atomtypes]\nOW 8 15.9994 0.0 A 0.31589 0.774908\nHW 1 1.008 0.0 A 0.0 0.0\nMW 0 0.0 0.0 D 0.0 0.0\n";
        let tip4p = "[moleculetype]\nSOL 2\n[atoms]\n1 OW 1 SOL OW 1 0.0 15.9994\n2 HW 1 SOL HW1 1 0.5564 1.008\n3 HW 1 SOL HW2 1 0.5564 1.008\n4 MW 1 SOL MW 1 -1.1128 0.0\n[settles]\n1 1 0.09572 0.15139\n[virtual_sites3]\n4 1 2 3 1 0.13194 0.13194\n[exclusions]\n1 2 3 4\n2 1 3 4\n3 1 2 4\n4 1 2 3\n";
        let top = format!("{header}#include \"mol.itp\"\n[system]\nTIP4P\n[molecules]\nSOL 2\n");
        let parsed = Inputs::new(&top, tip4p).parse().unwrap();
        let sol = &parsed.templates["SOL"];
        let vs: Vec<_> = sol.terms.iter().filter(|t| t.kind == "virtual_sites3").collect();
        assert_eq!(vs.len(), 1);
        assert_eq!(vs[0].function, Some(1));
        assert_eq!(vs[0].atoms, vec![4, 1, 2, 3]);
        assert_eq!(parsed.atom_types["MW"].particle_type, "D");
        assert_eq!(sol.atoms[3].mass, 0.0);
    }

    #[test]
    fn parses_virtual_sites2_virtual_sites4_and_position_restraints() {
        let header = "[defaults]\n1 2 yes 0.5 0.8333\n[atomtypes]\nCA 6 12.011 0.0 A 0.34 0.36\nCL 17 35.45 0.0 A 0.35 1.10\nVS 0 0.0 0.0 V 0.0 0.0\n";
        let mol = "[moleculetype]\nHAL 3\n[atoms]\n1 CA 1 HAL C1 1 0.0 12.011\n2 CA 1 HAL C2 1 0.0 12.011\n3 CA 1 HAL C3 1 0.0 12.011\n4 CL 1 HAL Cl1 1 -0.15 35.45\n5 VS 1 HAL SH1 1 0.15 0.0\n6 VS 1 HAL LP4 1 0.0 0.0\n[position_restraints]\n1 1 1000.0 1000.0 500.0\n[virtual_sites2]\n5 1 4 2 0.215\n[virtual_sites4]\n6 1 2 3 4 2 0.2 0.3 -0.07\n";
        let top = format!("{header}#include \"mol.itp\"\n[system]\nHAL\n[molecules]\nHAL 1\n");
        let parsed = Inputs::new(&top, mol).parse().unwrap();
        let hal = &parsed.templates["HAL"];
        assert!(hal.terms.iter().any(|t| t.kind == "position_restraints" && t.function == Some(1) && t.params == vec![1000.0, 1000.0, 500.0]));
        assert!(hal.terms.iter().any(|t| t.kind == "virtual_sites2" && t.function == Some(2) && t.atoms == vec![5, 1, 4]));
        assert!(hal.terms.iter().any(|t| t.kind == "virtual_sites4" && t.function == Some(2) && t.atoms == vec![6, 1, 2, 3, 4]));
    }

    #[test]
    fn parses_comb_rule1_and_forcefield_type_tables_with_wildcard_dihedrals() {
        let top_txt = "\
[ defaults ]
1 1 yes 0.5 0.8333
[ atomtypes ]
CA CA 12.011 0.0 A 2.42e-3 3.40e-6
CB CB 12.011 0.0 A 1.80e-3 2.10e-6
[ nonbond_params ]
CA CB 1 3.10e-3 4.50e-6
[ pairtypes ]
CA CB 1 1.50e-3 2.00e-6
[ bondtypes ]
CA CB 1 0.140 350000.0
[ angletypes ]
CA CB CA 1 120.0 500.0
CB CA CB 1 118.0 450.0
[ dihedraltypes ]
X CA CB X 9 180.0 10.0 2
CA CB CA CB 9 0.0 99.0 3
CA CB CA CB 9 180.0 11.0 1
";
        let mol = "\
[moleculetype]
MOL 3
[atoms]
1 CA 1 MOL C1 1 -0.1 12.011
2 CB 1 MOL C2 1  0.2 12.011
3 CA 1 MOL C3 1 -0.1 12.011
4 CB 1 MOL C4 1  0.0 12.011
[bonds]
1 2 1
2 3 1
3 4 1
[angles]
1 2 3 1
2 3 4 1
[dihedrals]
1 2 3 4 9
[pairs]
1 4 1
";
        let end = "[system]\nProbe\n[molecules]\nMOL 1\n";
        let parsed = Inputs::new(&format!("{top_txt}#include \"mol.itp\"\n{end}"), mol)
            .parse()
            .unwrap();
        assert_eq!(parsed.defaults.comb_rule, 1);
        assert!((parsed.atom_types["CA"].c6 - 2.42e-3).abs() < 1e-15);
        assert_eq!(parsed.nonbond_params.len(), 1);
        assert_eq!(parsed.pair_types.len(), 1);
        let m = &parsed.templates["MOL"];
        let bonds: Vec<_> = m.terms.iter().filter(|t| t.kind == "bonds").collect();
        assert_eq!(bonds.len(), 3);
        assert_eq!(bonds[0].params, vec![0.140, 350000.0]);
        let angles: Vec<_> = m.terms.iter().filter(|t| t.kind == "angles").collect();
        assert_eq!(angles[0].params, vec![120.0, 500.0]);
        assert_eq!(angles[1].params, vec![118.0, 450.0]);
        // Exact match CA-CB-CA-CB should beat X-CA-CB-X and expand both mult=3 and mult=1 terms
        let dihs: Vec<_> = m.terms.iter().filter(|t| t.kind == "dihedrals").collect();
        assert_eq!(dihs.len(), 2);
        assert_eq!(dihs[0].params, vec![0.0, 99.0, 3.0]);
        assert_eq!(dihs[1].params, vec![180.0, 11.0, 1.0]);
    }

    #[test]
    fn parses_preprocessor_ifdef_define_else_and_external_forcefield_dirs() {
        static SEQ: AtomicUsize = AtomicUsize::new(10_000);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_base = std::env::temp_dir().join(format!("dynamol-top-pp-{id}-{}", std::process::id()));
        let ff_dir = tmp_base.join("gmxlib").join("oplsaa.ff");
        let proj_dir = tmp_base.join("project");
        fs::create_dir_all(&ff_dir).unwrap();
        fs::create_dir_all(&proj_dir).unwrap();

        fs::write(
            ff_dir.join("forcefield.itp"),
            "[defaults]\n1 2 yes 0.5 0.5\n[atomtypes]\nCT 6 12.011 0.0 A 0.350 0.276\nHC 1 1.008 0.0 A 0.250 0.125\n#define BOND_CH 0.1090 284512.0\n",
        )
        .unwrap();

        fs::write(
            proj_dir.join("mol.itp"),
            "[moleculetype]\nETH 3\n[atoms]\n1 CT 1 ETH C1 1 -0.10 12.011\n2 HC 1 ETH H1 1  0.10  1.008\n[bonds]\n1 2 1 BOND_CH\n#ifdef POSRES\n[position_restraints]\n1 1 1000.0 1000.0 1000.0\n#else\n#ifdef UNUSED_BRANCH\n#include \"nonexistent.itp\"\n#endif\n#endif\n",
        )
        .unwrap();

        let top_file = proj_dir.join("system.top");
        fs::write(
            &top_file,
            "#include <oplsaa.ff/forcefield.itp>\n#include \"mol.itp\"\n[system]\nPreprocessorTest\n[molecules]\nETH 1\n",
        )
        .unwrap();

        // 1. Without -DPOSRES: external forcefield resolves & BOND_CH macro expands, no posres
        let mut opts = TopReadOptions {
            include_dirs: vec![tmp_base.join("gmxlib")],
            ..TopReadOptions::default()
        };
        let parsed_no_pr = read_top_with_options(&top_file, &opts).unwrap();
        assert_eq!(parsed_no_pr.templates["ETH"].terms.len(), 1);
        assert_eq!(parsed_no_pr.templates["ETH"].terms[0].params, vec![0.1090, 284512.0]);

        // 2. With -DPOSRES: position_restraints block becomes active
        opts.defines.insert("POSRES".into(), "1".into());
        let parsed_pr = read_top_with_options(&top_file, &opts).unwrap();
        assert_eq!(parsed_pr.templates["ETH"].terms.len(), 2);
        assert_eq!(parsed_pr.templates["ETH"].terms[1].kind, "position_restraints");

        let _ = fs::remove_dir_all(&tmp_base);
    }
}
