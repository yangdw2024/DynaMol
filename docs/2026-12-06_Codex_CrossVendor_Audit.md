1. Audit result: FLAG — no M3B sign-off yet (source-only review; no tests run).
2. Critical 3dc defect: `evaluate_3dc` claims net-neutrality but never checks \(Q=\sum q_i\).
3. For \(Q\ne0\), \(M_z\) is origin-dependent; the correction energy and forces lose translational invariance.
4. Reject non-finite/non-neutral total charge with a defined tolerance before forming \(M_z\).
5. For verified \(Q=0\), 3dc energy, \(F_z=-4\pi F_\mathrm{ELEC}q_iM_z/V_\mathrm{ext}\), and virial signs are consistent.
6. The executable 9–3 wall uses the correct half-space prefactor \((2/3)\pi\rho\epsilon\sigma^3\) and force derivative.
7. Noncritical: its `C12/(45d^9)-C6/(6d^3)` comment is 2× too large; the implemented formula is correct.
8. Evaporation builds candidate arrays and segment counts before its single atomic commit, so ordinary errors preserve state.
9. `segment_index` correctly distinguishes the two CF blocks and updates/records their respective segments.
10. Harden config validation: a NaN charge limit bypasses neutrality, and `Some(0)` currently still removes one molecule.