//! The products of `faer` leave the vector registers empty. If the upper halves stay in use, all
//! ordinary loops that the thread runs later take up to three times as long, whatever they compute.

use std::arch::x86_64::{__cpuid_count, _mm256_zeroupper, _xgetbv};
use std::hint::black_box;

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::prelude::Solve;
use faer::{Accum, Mat, Par, Side};

/// Whether an upper half is in use, as the processor itself says. `None` if it cannot say.
fn in_use() -> Option<bool> {
    #[target_feature(enable = "xsave")]
    fn parts_in_use() -> u64 {
        // SAFETY: register 1 exists, the caller has asked the processor.
        unsafe { _xgetbv(1) }
    }
    let known = std::is_x86_feature_detected!("avx")
        && std::is_x86_feature_detected!("xsave")
        && __cpuid_count(0xd, 1).eax & 4 != 0;
    // SAFETY: `xsave` was verified above.
    known.then(|| unsafe { parts_in_use() } & 4 != 0)
}

#[target_feature(enable = "avx")]
fn empty_the_registers() {
    _mm256_zeroupper();
}

#[target_feature(enable = "avx")]
fn fill_a_register() {
    // SAFETY: the assembly names what it changes.
    unsafe { std::arch::asm!("vcmptruepd ymm9, ymm9, ymm9", out("xmm9") _) };
}

/// Whether this processor tells the difference, and the test can tell anything.
fn processor_tells() -> bool {
    if in_use().is_none() {
        return false;
    }
    // SAFETY: `in_use` knows an answer only on processors with `avx`.
    unsafe { fill_a_register() };
    let filled = in_use();
    // SAFETY: as above.
    unsafe { empty_the_registers() };
    (filled, in_use()) == (Some(true), Some(false))
}

fn check(name: &str, work: impl FnOnce()) {
    // SAFETY: `processor_tells` was asked before.
    unsafe { empty_the_registers() };
    work();
    assert_eq!(in_use(), Some(false), "{name}");
}

#[test]
fn products_and_decompositions_leave_the_vector_registers_empty() {
    if !processor_tells() {
        return;
    }
    for n in [3, 12, 40, 130] {
        let cell = |i: usize, j: usize| {
            ((i * 7 + j * 13) % 11) as f64 / 3.0 + if i == j { 4.0 * n as f64 } else { 0.0 }
        };
        let a = Mat::from_fn(n, n, cell);
        let v = Mat::from_fn(n, n, |i, j| cell(i.min(j), i.max(j)));
        let b = Mat::from_fn(n, 2, cell);
        let mut out = Mat::<f64>::zeros(n, n);
        check("product", || {
            matmul(&mut out, Accum::Replace, &a, &v, 1.0, Par::Seq);
        });
        check("half of a product", || {
            let (all, half) = (BlockStructure::Rectangular, BlockStructure::TriangularUpper);
            let t = a.transpose();
            triangular_matmul(&mut out, half, Accum::Add, t, all, &a, all, 1.0, Par::Seq);
        });
        check("Cholesky", || {
            black_box(v.llt(Side::Lower).unwrap().solve(&b));
        });
        check("LU", || {
            black_box(a.partial_piv_lu().solve(&b));
        });
        check("QR", || {
            black_box(a.qr().thin_R());
        });
        check("singular values", || {
            black_box(a.svd().unwrap());
        });
        check("eigenvalues of a symmetric matrix", || {
            black_box(v.self_adjoint_eigen(Side::Lower).unwrap());
        });
        check("eigenvalues", || {
            black_box(a.eigen().unwrap());
        });
    }
}

#[test]
fn products_of_several_threads_leave_the_registers_of_all_empty() {
    if !processor_tells() {
        return;
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build();
    let pool = pool.unwrap();
    // SAFETY: `processor_tells` was asked before.
    pool.broadcast(|_| unsafe { empty_the_registers() });
    let n = 600;
    let a = Mat::from_fn(n, n, |i, j| ((i * 7 + j * 13) % 11) as f64);
    let mut out = Mat::<f64>::zeros(n, n);
    pool.install(|| matmul(&mut out, Accum::Replace, &a, &a, 1.0, Par::rayon(4)));
    assert_eq!(pool.broadcast(|_| in_use()), vec![Some(false); 4]);
}
