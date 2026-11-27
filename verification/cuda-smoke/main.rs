unsafe extern "C" {
    fn run_add(a: *const f32, b: *const f32, out: *mut f32, n: i32) -> i32;
}

fn main() {
    let a: Vec<_> = (0..1031).map(|i| (i as f32 - 512.0) * 0.25).collect();
    let b: Vec<_> = (0..a.len()).map(|i| ((i * 13) % 193) as f32).collect();
    let mut out = vec![f32::NAN; a.len()];
    // Three live, disjoint arrays of the same specified length.
    let status = unsafe { run_add(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len() as i32) };
    assert_eq!(status, 0, "CUDA runtime status {status}");
    for (i, &value) in out.iter().enumerate() {
        assert_eq!(value, a[i] + b[i], "wrong device result at {i}");
    }
    println!("elements={} max_abs_error=0.0", a.len());
}
