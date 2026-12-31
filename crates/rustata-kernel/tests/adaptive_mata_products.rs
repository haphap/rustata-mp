//! Exercise the native session scheduler and ordinary finite Mata products.
#![cfg(not(target_arch = "wasm32"))]
use rustata_kernel::StataSession;
use rustata_mata::{MataHost, MataReal, MataValue, RealMatrix};
use std::sync::atomic::{AtomicUsize, Ordering};

fn result(session: &StataSession) -> &RealMatrix {
    let Some(MataValue::RealMatrix(c)) = session.mata_vm().global("C") else {
        panic!("expected real C")
    };
    c
}

#[test]
fn mp_limits_follow_the_session_ceiling_without_changing_it() {
    let mut s = StataSession::new(".");
    let max = s.set_processors(8).unwrap();
    for (cmd, session, effective, mode) in [
        ("clear all", max, max, "auto"),
        ("set mpthreads 1", max, 1, "1"),
        ("set mpthreads 3", max, max.min(3), "3"),
        ("set processors 1", 1, 1, "3"),
        ("set processors 8", max, max.min(3), "3"),
        ("set mpthreads AUTO", max, max, "auto"),
        ("mata: stata(\"set mpthreads 1\")", max, 1, "1"),
        ("clear all", max, 1, "1"),
    ] {
        s.run_script(cmd).unwrap();
        assert_eq!(s.processors(), session);
        assert_eq!(s.mp_threads(), effective);
        assert_eq!(s.product_rows().is_some(), effective > 1);
        s.run_script(&format!(
            "assert c(mpthreads) == {effective}\nassert c(mpthreads_setting) == \"{mode}\""
        ))
        .unwrap();
    }
    for bad in ["0", "-1", "1.5", "x", "", "auto 2", "1, permanently"] {
        let err = s.eval(&format!("set mpthreads {bad}")).unwrap_err();
        assert_eq!(err.rc(), 198);
        assert_eq!(s.mp_threads(), 1);
        assert_eq!(s.processors(), max);
    }
}

#[test]
fn dispatch_boundary_and_full_traversal() {
    let mut s = StataSession::new(".");
    s.set_processors(1).unwrap();
    assert!(s.product_rows().is_none());
    let cap = s.set_processors(4).unwrap();
    if cap == 1 {
        return;
    }
    let run = s.product_rows().unwrap();
    let mut out = vec![MataReal::ZERO; 128 * 128];
    let calls = AtomicUsize::new(0);
    let fill = |first: usize, dst: &mut [MataReal]| {
        calls.fetch_add(1, Ordering::Relaxed);
        for (i, row) in dst.chunks_exact_mut(128).enumerate() {
            row.fill(MataReal::new((first + i + 1) as f64));
        }
        first == 0
    };
    assert_eq!(run(cap, cap, 31, 128, &mut out, &fill), None);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(run(cap, cap, 32, 128, &mut out, &fill), Some(true));
    assert!(calls.load(Ordering::Relaxed) > 1);
    if cap > 2 {
        calls.store(0, Ordering::Relaxed);
        assert_eq!(run(cap, 2, 2048, 128, &mut out, &fill), Some(true));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
    for (i, z) in out.iter().enumerate() {
        assert_eq!(z.value(), Some((i / 128 + 1) as f64));
    }
}

#[test]
fn odd_tiles_and_thread_changes_preserve_bits() {
    let mut s = StataSession::new(".");
    s.run_script(
        r#"mata: A=(mod((1::137)*(1..149),113):-56):/37
mata: B=(mod((1::149)*(1..151),137):-68):/29
mata: real matrix mm(real matrix x,real matrix y) { return(x*y); }"#,
    )
    .unwrap();
    let mut reference = Vec::new();
    for p in [1, 4, 2, 1] {
        s.set_processors(p).unwrap();
        for cmd in ["mata: C=A*B", "mata: C=mm(A,B)"] {
            s.run_script(cmd).unwrap();
            let c = result(&s);
            assert_eq!((c.rows(), c.cols()), (137, 151));
            let bits: Vec<_> = c
                .as_slice()
                .iter()
                .map(|x| x.to_stata_double().to_bits())
                .collect();
            if reference.is_empty() {
                reference = bits;
            } else {
                assert!(
                    bits == reference,
                    "product changed at {p} threads for {cmd}"
                );
            }
        }
    }
}

#[test]
fn no_fused_multiply_add_or_reassociation() {
    let mut s = StataSession::new(".");
    s.set_processors(4).unwrap();
    // Keep the left operand dense so upstream's sparse shortcut cannot
    // bypass the parallel SIMD loop under test.
    s.run_script(
        r#"mata: A=J(129,768,1)
mata: B=J(768,133,0)
mata: B[1,.]=J(1,133,1)
mata: A[.,1]=J(129,1,-(2^54))
mata: A[.,2]=J(129,1,2^27+1)
mata: B[2,.]=J(1,133,2^27-1)
mata: C=A*B"#,
    )
    .unwrap();
    assert!(result(&s).as_slice().iter().all(|v| v.value() == Some(0.0)));
    s.run_script(
        r#"mata: A[.,512]=J(129,1,1e16)
mata: A[.,513]=J(129,1,-1e16)
mata: B[512,.]=J(1,133,1)
mata: B[513,.]=J(1,133,1)
mata: B[514,.]=J(1,133,1)
mata: C=A*B"#,
    )
    .unwrap();
    assert!(result(&s).as_slice().iter().all(|v| v.value() == Some(1.0)));
}

#[test]
fn overflow_in_first_tile_and_tagged_missing_fallback() {
    let mut s = StataSession::new(".");
    s.set_processors(4).unwrap();
    s.run_script(
        r#"mata: A=J(131,167,1)
mata: B=J(167,189,1)
mata: A[1,1]=1e200
mata: B[1,1]=1e200
mata: C=A*B"#,
    )
    .unwrap();
    let c = result(&s);
    assert!(c.has_missing());
    for (i, z) in c.as_slice().iter().enumerate() {
        if i == 0 {
            assert!(z.is_missing());
        } else if i < 189 || i % 189 == 0 {
            assert_eq!(z.value(), Some(1e200));
        } else {
            assert_eq!(z.value(), Some(167.0));
        }
    }
    s.run_script(
        r#"mata: A[3,4]=.a
mata: B[5,8]=.z
mata: C=A*B"#,
    )
    .unwrap();
    for (i, z) in result(&s).as_slice().iter().enumerate() {
        assert_eq!(z.is_missing(), i == 0 || i / 189 == 2 || i % 189 == 7);
    }
}
