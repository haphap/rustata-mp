//! Exercise transitions that a sequence of independent model tests cannot see.
#![cfg(not(target_arch = "wasm32"))]
use rustata_kernel::{MatrixCell, StataSession};

fn panel() -> StataSession {
    let mut s = StataSession::new(".");
    s.set_processors(4).unwrap();
    // The last group and the last SIMD vector are both partial.
    s.run_script(
        "set obs 32771
         gen long firm = int((_n-1)/20)+1
         gen byte z = mod(_n,29)-14
         gen byte x = z+mod(_n,11)
         gen int a = mod(_n,997)-400
         gen long b = mod(_n,2039)*10000
         gen float c = mod(_n,53)/7
         gen double d = mod(_n,17)
         gen byte g = mod(_n,3)
         gen double y = x+a/10+c+mod(_n,41)
         gen byte buy = mod(_n,7)<3
         xtset firm",
    )
    .unwrap();
    s
}

fn compare(commands: &[&str]) {
    let mut mp = panel();
    let mut reference = mp.clone();
    reference.eval("set mpthreads 1").unwrap();
    mp.eval("set mpthreads 3").unwrap();
    for &cmd in commands {
        for s in [&mut reference, &mut mp] {
            s.run_script(cmd)
                .unwrap_or_else(|err| panic!("{cmd}: {err:?}"));
        }
        assert_eq!(
            mp.e_sample().unwrap(),
            reference.e_sample().unwrap(),
            "{cmd}"
        );
        for name in ["b", "V"] {
            let left = reference.e_returns().get_matrix(name).unwrap();
            let right = mp.e_returns().get_matrix(name).unwrap();
            assert_eq!(left.col_stripes, right.col_stripes, "{cmd}");
            assert_eq!(left.row_stripes, right.row_stripes, "{cmd}");
            assert_eq!(left.values.len(), right.values.len());
            for (i, (a, b)) in left.values.iter().zip(&right.values).enumerate() {
                match (a, b) {
                    (MatrixCell::Finite(a), MatrixCell::Finite(b)) => {
                        assert_eq!(a.to_bits(), b.to_bits(), "{cmd}, {name}[{i}]");
                    }
                    _ => assert_eq!(a, b, "{cmd}, {name}[{i}]"),
                }
            }
        }
    }
}

#[test]
fn refresh_after_edits_and_switch_between_borrowed_and_owned_columns() {
    compare(&[
        "regress y a b c d x",
        "replace a = 27 in 1/11\nxtreg y x c d a b, fe",
        "replace x = x+1 in 5/17\nivregress 2sls y b a d c (x = z)",
        "xtreg y x a, fe vce(cluster firm)",
        "regress y c a x b d, vce(cluster firm)",
        "logit buy a c d x, nolog",
        "ivregress 2sls y a c (x = z)",
        "regress y x x a c",
    ]);
}

#[test]
fn switch_back_after_filtered_samples_factors_and_extended_missing() {
    compare(&[
        "regress y x a c",
        "xtreg y x a if a>0, fe",
        "ivregress 2sls y c a (x = z)",
        "xtreg y x i.g c, fe",
        "regress y a x c",
        "replace c = .a in 2\nivregress 2sls y a c (x = z)",
        "xtreg y c x a, fe",
        "replace c = 5.25 in 2\nxtreg y c x a, fe",
        "ivregress 2sls y c a (x = z) if z<10",
        "regress y d c x a",
    ]);
}

#[test]
fn serial_within_reloads_packed_columns_after_a_partial_batch() {
    let mut session = panel();
    session
        .run_script(
            "gen byte x2 = mod(_n,23)
         gen byte x3 = mod(_n,31)
         gen int x4 = mod(_n,37)
         gen float x5 = mod(_n,43)/7
         gen int x6 = mod(_n,47)
         gen byte x7 = mod(_n,53)
         gen byte x8 = mod(_n,59)
         gen byte x9 = mod(_n,61)
         gen byte x10 = mod(_n,67)
         gen byte w = mod(firm,3)+1",
        )
        .unwrap();
    let mut parallel = session.clone();
    session.set_processors(1).unwrap();
    for opt in ["", "[aw=w]", "if _n > 1", ""] {
        let cmd = format!("xtreg y a x x2 x3 x4 b x5 x6 x7 x8 x9 x10 x {opt}, fe");
        for s in [&mut session, &mut parallel] {
            s.eval(&cmd).unwrap();
        }
        assert_eq!(session.e_sample().unwrap(), parallel.e_sample().unwrap());
        for name in ["b", "V"] {
            let a = session.e_returns().get_matrix(name).unwrap();
            let b = parallel.e_returns().get_matrix(name).unwrap();
            assert_eq!(a.col_stripes, b.col_stripes);
            assert_eq!(a.row_stripes, b.row_stripes);
            assert_eq!(a.values.len(), b.values.len());
            for (x, y) in a.values.iter().zip(&b.values) {
                match (x, y) {
                    (MatrixCell::Finite(a), MatrixCell::Finite(b)) => {
                        assert_eq!(a.to_bits(), b.to_bits(), "{cmd} {name}")
                    }
                    _ => assert_eq!(x, y),
                }
            }
        }
    }
}

#[test]
fn standalone_binary_fits_refill_columns_and_match_upstream_after_edits() {
    compare(&[
        "gen int q = mod(_n,103)\ngen float r = mod(_n,79)/11\ngen byte t = mod(_n,61)\ngen byte w = 1 + mod(firm,3)\nlogit buy x a b c d q r t, nolog",
        "replace q = -10 in 71/100\nprobit buy r q t d c b a x [fw=w], nolog",
        "replace a = .a in 13/17\nlogit buy x a b c d q r t, vce(robust) nolog",
        "replace a = 21 in 13/17\nprobit buy t r q a b c d x if _n>1, vce(cluster firm) nolog",
        "logit buy x a b c d q r t x, nolog",
        "regress y t a c q r",
    ]);
}

fn compare_streamed(input: &str, commands: &[String]) {
    let mut mp = StataSession::new(".");
    mp.set_processors(2).unwrap();
    mp.run_script(input).unwrap();
    let mut original = mp.clone();
    original.set_mp_threads("1".parse().unwrap());
    for command in commands {
        for session in [&mut original, &mut mp] {
            session.run_script(command).unwrap();
        }
        assert_eq!(mp.e_sample().unwrap(), original.e_sample().unwrap());
        for name in ["b", "V"] {
            let a = original.e_returns().get_matrix(name).unwrap();
            let b = mp.e_returns().get_matrix(name).unwrap();
            assert_eq!(a.col_stripes, b.col_stripes);
            assert_eq!(a.row_stripes, b.row_stripes);
            assert_eq!(a.values.len(), b.values.len());
            for (i, (x, y)) in a.values.iter().zip(&b.values).enumerate() {
                match (x, y) {
                    (MatrixCell::Finite(x), MatrixCell::Finite(y)) => {
                        assert_eq!(x.to_bits(), y.to_bits(), "{command} {name}[{i}]")
                    }
                    _ => assert_eq!(x, y),
                }
            }
        }
    }
}

#[test]
fn streamed_ols_reuses_tiles_with_a_three_row_tail_and_refreshes_the_sample() {
    // Four complete 16K blocks and three extra rows. Two workers reuse
    // their own scratch on both sides of the two product-kernel cutoffs.
    let mut input = String::from("set obs 65539\ngen double y = mod(_n,107)/7\n");
    let mut cmds = Vec::new();
    let mut rhs = String::new();
    for i in 1..=40 {
        let storage = ["byte", "int", "long", "float", "double"][i % 5];
        let denom = if i % 5 == 3 || i % 5 == 4 { "/7" } else { "" };
        input.push_str(&format!(
            "gen {storage} p{i} = (mod(_n,{})-50){denom}\n",
            60 + i
        ));
        rhs.push_str(&format!(" p{i}"));
        if [4, 23, 24, 38, 39, 40].contains(&i) {
            cmds.push(format!("regress y{rhs}"));
        }
    }
    cmds.extend([
        "replace p1=21 in 65539\nregress y p1 p2 p3 p4 p5 p1".into(),
        "replace p3=.a in 2\nregress y p1 p2 p3 p4 p5".into(),
        "replace p3=1.25 in 2\nreplace y=p1+p2/10+p3/7+mod(_n,5)/100\nregress y p1 p2 p3 p4 p5"
            .into(),
    ]);
    compare_streamed(&input, &cmds);
}

#[test]
fn streamed_ols_keeps_sparse_and_constant_columns_in_their_original_order() {
    let mut input = String::from("set obs 32769\ngen double y = mod(_n,89)\ngen byte z = 0\n");
    let mut command = String::from("regress y z");
    for i in 1..=64 {
        input.push_str(&format!("gen byte p{i}=mod(_n,67)=={i}\n"));
        command.push_str(&format!(" p{i}"));
    }
    compare_streamed(&input, &[command]);
}

#[test]
fn double_ols_matches_the_reference_across_dynamic_chunks_and_storage_changes() {
    // Six complete blocks and a short tail, on both sides of the small SYRK cutoff.
    let mut input =
        String::from("set obs 98880\ngen int y = mod(_n, 113) - 57\ngen byte b = mod(_n, 37)\n");
    let mut commands = Vec::new();
    let mut rhs = String::new();
    for i in 1..=32 {
        input.push_str(&format!("gen double d{i} = (mod(_n, {}) - 50)/7\n", 61 + i));
        rhs.push_str(&format!(" d{i}"));
        if i == 10 || i == 32 {
            commands.push(format!("regress y{rhs}"));
        }
    }
    commands.extend([
        format!("regress y b{rhs} d3"),
        format!("replace d1 = 1e8 in 98880\nregress y{rhs}"),
        format!("replace d1 = .a in 4\nregress y{rhs}"),
        format!("replace d1 = 0.375 in 4\nregress y{rhs}"),
    ]);
    compare_streamed(&input, &commands);
}
