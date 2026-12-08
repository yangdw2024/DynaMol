//! Reader for the parameterized, single-state GROMACS topology subset used by M2.
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};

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

#[derive(Debug, Serialize)]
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

impl Defaults {
    fn read(fields: &[&str], source: Source) -> Result<Self, String> {
        let [nb, comb, gen_pairs, lj, qq] = fields else {
            return Err("expected nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ".into());
        };
        let nbfunc = integer(nb, "nbfunc")?;
        let comb_rule = integer(comb, "comb-rule")?;
        if nbfunc != 1 || (comb_rule != 2 && comb_rule != 3) {
            return Err(format!("unsupported nbfunc {nb} or comb-rule {comb} (supported: nbfunc=1, comb-rule=2|3)"));
        }
        let gen_pairs = match gen_pairs.to_ascii_lowercase().as_str() {
            "yes" => true,
            "no" => false,
            _ => return Err(format!("invalid gen-pairs value {gen_pairs}")),
        };
        Ok(Self {
            nbfunc,
            comb_rule,
            gen_pairs,
            fudge_lj: nonnegative(lj, "fudgeLJ")?,
            fudge_qq: nonnegative(qq, "fudgeQQ")?,
            source,
        })
    }
}

impl AtomType {
    fn read(fields: &[&str], index: usize, source: Source) -> Result<Self, String> {
        let [_name, optional @ .., mass, charge, ptype, sigma, epsilon] = fields else {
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
        // A negative sigma has a distinct GROMACS meaning. This subset only
        // supports conventional nonnegative sigma and rejects that encoding.
        Ok(Self {
            index,
            bond_type,
            atomic_number,
            mass: nonnegative(mass, "mass")?,
            charge: number(charge, "charge")?,
            particle_type: (*ptype).into(),
            sigma: nonnegative(sigma, "sigma")?,
            epsilon: nonnegative(epsilon, "epsilon")?,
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
            "virtual_sites4" => 5,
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
            _ => unreachable!(),
        };
        if values.len() != required && !(kind == "pairs" && values.is_empty() && gen_pairs) {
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
    templates: BTreeMap<String, Molecule>,
    current_molecule: Option<String>,
    system: Option<String>,
    blocks: Vec<Block>,
    files: BTreeMap<String, String>,
    section_source: Option<Source>,
    section_has_data: bool,
    atom_count: usize,
}

impl Parser {
    fn check_section(&self) -> Result<(), String> {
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
                if self.defaults.is_some()
                    && self.templates.is_empty()
                    && self.system.is_none() => {}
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
                let ty = AtomType::read(&f, self.atom_types.len(), source)?;
                match self.atom_types.entry(f[0].to_owned()) {
                    Entry::Vacant(v) => {
                        v.insert(ty);
                    }
                    Entry::Occupied(_) => return Err(format!("duplicate atom type {}", f[0])),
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
            | "virtual_sites4" => {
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

    fn file(&mut self, root: &Path, file: &Path, stack: &mut Vec<PathBuf>) -> Result<(), String> {
        let file = fs::canonicalize(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let rel = file
            .strip_prefix(root)
            .map_err(|_| format!("include outside the input root: {}", file.display()))?;
        let label = rel
            .to_str()
            .ok_or("input file name is not UTF-8")?
            .replace('\\', "/");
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
        for (n, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let text = line.split_once(';').map_or(line, |(s, _)| s).trim();
            if text.is_empty() {
                continue;
            }
            let source = Source {
                file: label.clone(),
                line: n + 1,
            };
            if let Some(command) = text.strip_prefix('#') {
                let (directive, arg) = command
                    .trim()
                    .split_once(char::is_whitespace)
                    .unwrap_or((command.trim(), ""));
                if directive != "include" {
                    return Err(format!(
                        "{label}:{}: unsupported preprocessor directive #{directive}",
                        n + 1
                    ));
                }
                let path = arg
                    .trim()
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .filter(|s| !s.is_empty() && !s.contains('"'))
                    .ok_or_else(|| {
                        format!("{label}:{}: expected a quoted relative include path", n + 1)
                    })?;
                let include = Path::new(path);
                if include.has_root()
                    || include
                        .components()
                        .any(|p| matches!(p, std::path::Component::Prefix(_)))
                {
                    return Err(format!("{label}:{}: include must be relative", n + 1));
                }
                self.file(
                    root,
                    &file
                        .parent()
                        .ok_or("missing include directory")?
                        .join(include),
                    stack,
                )
                .map_err(|e| format!("{label}:{}: {e}", n + 1))?;
            } else {
                self.row(text, source)
                    .map_err(|e| format!("{label}:{}: {e}", n + 1))?;
            }
        }
        stack.pop();
        Ok(())
    }

    fn finish(self) -> Result<Topology, String> {
        self.check_section()?;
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
        Ok(Topology {
            defaults: self.defaults.ok_or("missing [defaults]")?,
            system: self.system.ok_or("missing [system]")?,
            atom_types: self.atom_types,
            templates: self.templates,
            blocks: self.blocks,
            files: self.files,
        })
    }
}

pub fn read_top(path: &Path) -> Result<Topology, String> {
    let entry = fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let root = entry.parent().ok_or("topology has no input directory")?;
    let mut parser = Parser::default();
    parser.file(root, &entry, &mut Vec::new())?;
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
}
