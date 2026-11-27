//! Extract the actual pair contributions and arrival order at a specified atom.
use std::{env, path::Path};
fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [path, index] = args.as_slice() else {
        return Err("expected input and atom index".into());
    };
    let (cell, r, lj) = dynamol_cli::load(Path::new(path))?;
    let atom: usize = index.parse().map_err(|_| "invalid atom")?;
    if atom >= r.len() {
        return Err("atom out of bounds".into());
    }
    for j in 0..r.len() {
        if j == atom {
            continue;
        }
        let (a, b) = (j.min(atom), j.max(atom));
        let k = usize::from(b == atom);
        let pair = [r[a], r[b]];
        let cpu = dynamol_cpu::evaluate(cell, &pair, lj)?.forces[k];
        let oracle = dynamol_oracle::evaluate(cell, &pair, lj)?.forces[k];
        println!(
            "{j} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
            cpu[0], cpu[1], cpu[2], oracle[0], oracle[1], oracle[2]
        );
    }
    Ok(())
}
