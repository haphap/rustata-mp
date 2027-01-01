//! Kernel integration tests.

use std::collections::BTreeMap;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::time::Duration;

use rustata_kernel::session::RestrictedExecutionPolicy;
use rustata_kernel::{
    INTERRUPTED_RC, MemoryFs, SHELL_DENIED_PREFIX, SHELL_DENIED_RC, ShellPolicy, StataScalar,
    StataSession, WorkspaceRootPolicy,
};

fn sc(session: &StataSession, name: &str) -> Option<f64> {
    match session.scalar(name)? {
        StataScalar::Float(v) => Some(*v),
        StataScalar::Missing(_) | StataScalar::String(_) => None,
    }
}

#[test]
fn aie114_shell_aliases_macros_cd_quietly_and_rc_semantics() {
    let dir = tempfile::tempdir().unwrap();
    let sub = dir.path().join("sub");
    fs::create_dir(&sub).unwrap();

    let mut session = StataSession::new(dir.path());
    let outcome = session
        .run_script(
            r#"
clear
set obs 3
gen x = _n
summarize x
scalar pre_mean = r(mean)

local msg "wave3_ok"
shell echo `msg' > out1.txt
sh echo [bracket_payload] > out2.txt
! echo bang_space > out3.txt
!echo bang_tight > out4.txt
xshell echo xshell_ok > out5.txt
!!echo bang2_tight > out6.txt
shell
quietly shell echo should_not_appear
shell echo visible_stdout
shell exit 7
scalar rc_after_nonzero = _rc
scalar post_mean = r(mean)

cd sub
! pwd > cwd.txt

gen byte g = 1
sort g
capture by g: shell true
scalar by_rc = _rc
capture shell true
"#,
        )
        .unwrap();

    assert_eq!(outcome.rc, 0);
    assert!(outcome.output.contains("visible_stdout"));
    assert!(!outcome.output.contains("should_not_appear"));
    assert_eq!(sc(&session, "rc_after_nonzero"), Some(0.0));
    assert_eq!(sc(&session, "pre_mean"), Some(2.0));
    assert_eq!(sc(&session, "post_mean"), Some(2.0));
    assert_eq!(sc(&session, "by_rc"), Some(190.0));

    assert_eq!(
        fs::read_to_string(dir.path().join("out1.txt"))
            .unwrap()
            .trim(),
        "wave3_ok"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("out2.txt"))
            .unwrap()
            .trim(),
        "[bracket_payload]"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("out3.txt"))
            .unwrap()
            .trim(),
        "bang_space"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("out4.txt"))
            .unwrap()
            .trim(),
        "bang_tight"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("out5.txt"))
            .unwrap()
            .trim(),
        "xshell_ok"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("out6.txt"))
            .unwrap()
            .trim(),
        "bang2_tight"
    );
    let child_cwd = fs::read_to_string(sub.join("cwd.txt")).unwrap();
    let canonical_sub = fs::canonicalize(&sub).unwrap();
    let canonical_child = fs::canonicalize(child_cwd.trim()).unwrap();
    assert_eq!(canonical_child, canonical_sub);
}

#[test]
fn aie114_shell_policy_denies_confined_restricted_memory_fs_and_explicit_deny() {
    let dir = tempfile::tempdir().unwrap();
    let marker = dir.path().join("should_not_exist.txt");

    // 1. Confined workspace refuses shell under ShellPolicy::Default (including bare `shell`).
    let mut confined = StataSession::new(dir.path());
    confined.set_workspace_policy(WorkspaceRootPolicy::confined(dir.path()).unwrap());
    for cmd in [
        "shell touch should_not_exist.txt",
        "sh touch should_not_exist.txt",
        "!touch should_not_exist.txt",
        "xshell touch should_not_exist.txt",
        "!!touch should_not_exist.txt",
        "shell",
    ] {
        let err = confined.eval(cmd).unwrap_err();
        assert_eq!(err.rc(), SHELL_DENIED_RC, "{cmd}");
        assert!(
            err.to_string().starts_with(SHELL_DENIED_PREFIX),
            "{cmd}: {err}"
        );
    }
    assert!(!marker.exists());

    // 2. Explicit ShellPolicy::Allowed permits shell in a confined session.
    confined.set_shell_policy(ShellPolicy::Allowed);
    confined.eval("shell echo opted_in > opted.txt").unwrap();
    assert_eq!(
        fs::read_to_string(dir.path().join("opted.txt"))
            .unwrap()
            .trim(),
        "opted_in"
    );

    // 3. Explicit ShellPolicy::Denied blocks even unrestricted sessions.
    let mut denied = StataSession::new(dir.path());
    denied.set_shell_policy(ShellPolicy::Denied);
    let err = denied.eval("!touch should_not_exist.txt").unwrap_err();
    assert_eq!(err.rc(), SHELL_DENIED_RC);
    assert!(err.to_string().starts_with(SHELL_DENIED_PREFIX));
    assert!(!marker.exists());

    // 4. RestrictedExecutionPolicy denies under default shell policy.
    let mut restricted = StataSession::new(dir.path());
    restricted.set_execution_policy(Some(RestrictedExecutionPolicy::new(
        dir.path().to_path_buf(),
        BTreeMap::new(),
    )));
    let err = restricted.eval("shell true").unwrap_err();
    assert_eq!(err.rc(), SHELL_DENIED_RC);
    assert!(err.to_string().starts_with(SHELL_DENIED_PREFIX));

    // 5. MemoryFs denies even if ShellPolicy::Allowed is set.
    let mut vfs = StataSession::with_memory_fs("vfs-shell", MemoryFs::new());
    vfs.set_shell_policy(ShellPolicy::Allowed);
    let err = vfs.eval("shell true").unwrap_err();
    assert_eq!(err.rc(), SHELL_DENIED_RC);
    assert!(err.to_string().starts_with(SHELL_DENIED_PREFIX));
}

#[cfg(unix)]
#[test]
fn aie114_shell_cancellation_kills_child_and_returns_interrupted() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let token = session.cancel_token().clone();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        token.cancel();
    });
    let err = session.eval("shell sleep 30").unwrap_err();
    handle.join().unwrap();
    assert_eq!(err.rc(), INTERRUPTED_RC);
}

#[cfg(unix)]
#[test]
fn aie114_rscript_ado_workflow_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let bin_dir = dir.path().join("bin");
    fs::create_dir(&bin_dir).unwrap();

    // Minimal mock Rscript executable writing a CSV that Stata subsequently imports.
    let mock_rscript = bin_dir.join("mock_rscript.sh");
    fs::write(
        &mock_rscript,
        "#!/bin/sh\nscript=\"$1\"\nshift\ncat \"$script\" > rscript_ran.txt\nprintf 'a,b\\n10,20\\n30,40\\n' > r_output.csv\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&mock_rscript).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&mock_rscript, perms).unwrap();

    // Minimal rscript.ado wrapper mirroring SSC rscript's `shell` dispatch pattern.
    let ado_path = dir.path().join("rscript.ado");
    fs::write(
        &ado_path,
        r#"program define rscript
    syntax using/ [, rpath(string)]
    local runner "`rpath'"
    shell "`runner'" "`using'"
end
"#,
    )
    .unwrap();

    let r_script = dir.path().join("analysis.R");
    fs::write(&r_script, "# mock R analysis\n").unwrap();

    let mut session = StataSession::new(dir.path());
    let script = format!(
        "adopath ++ \"{}\"\n\
         rscript using \"analysis.R\", rpath(\"{}\")\n\
         import delimited \"r_output.csv\", clear\n\
         summarize a\n\
         scalar r_mean_a = r(mean)\n\
         scalar r_n = _N\n",
        dir.path().display(),
        mock_rscript.display()
    );
    session.run_script(&script).unwrap();
    assert_eq!(sc(&session, "r_mean_a"), Some(20.0));
    assert_eq!(sc(&session, "r_n"), Some(2.0));
    assert_eq!(
        fs::read_to_string(dir.path().join("rscript_ran.txt")).unwrap(),
        "# mock R analysis\n"
    );
}

#[test]
fn aie115_gr_edit_addline_addtext_overrides_export_and_warn_continue() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let outcome = session
        .run_script(
            r#"
clear
set obs 10
gen double x = _n
gen double y = 2 * x + 1
scatter y x, name(g1, replace)

* Recorded Graph Editor edits: titles, axes, lines, text boxes, styles, legend
gr_edit .title.text = {"Edited Title"}
gr_edit .subtitle.text = {"Sub A" "Sub B"}
gr_edit .note.text = {"Source: test"}
gr_edit .xaxis1.title.text = {"Edited X"}
gr_edit .yaxis1.title.text = {"Edited Y"}
gr_edit .plotregion1.AddLine added_lines editor 2 5 8 17
gr_edit .plotregion1.added_lines_new = 1
gr_edit .plotregion1.added_lines_rec = 1
gr_edit .plotregion1.added_lines_new.style.editstyle linestyle(color(red) pattern(dash) width(thick)) editcopy
gr_edit .AddLine added_lines editor 1 3 9 19
gr_edit .plotregion1.AddTextBox added_text editor 12 4
gr_edit .plotregion1.added_text_new = 1
gr_edit .plotregion1.added_text_rec = 1
gr_edit .plotregion1.added_text[1].text = {"Peak annotation"}
gr_edit .plotregion1.added_text[1].style.editstyle color(blue) size(large) editcopy
gr_edit .AddText added_text editor 6 10 "Direct label"
gr_edit .legend.draw_view.setstyle, style(no)

* Unrecognized internal widget-tree paths must warn and continue (never abort).
gr_edit .style.editstyle declared_ysize(4.5) editcopy
gr_edit .plotregion1.plot1.style.editstyle marker(fillcolor(navy)) editcopy
gr_edit .plotregion1.AddLine added_lines editor NaN inf 1 2

* Export both SVG and PDF after gr_edit mutations.
graph export "edited.svg", replace
graph export "edited.pdf", replace

* Named-graph editing and composite (`graph combine`) editing.
scatter y x, name(g2, replace)
gr_edit g1 .title.text = {"Retargeted G1"}
graph combine g1 g2, name(comb, replace)
gr_edit .AddLine added_lines editor 10 20 90 80
gr_edit .AddText added_text editor 50 50 "Combined note"
graph export "combined.svg", replace
graph export "combined.pdf", replace

* Error contracts: no graph -> r(111), by: -> r(190).
gen byte g = 1
sort g
capture by g: gr_edit .title.text = {"No"}
scalar gr_edit_by_rc = _rc
graph drop _all
capture gr_edit .title.text = {"No Graph"}
scalar gr_edit_nograph_rc = _rc
capture assert 1 == 1
"#,
        )
        .unwrap();

    assert_eq!(outcome.rc, 0);
    assert_eq!(sc(&session, "gr_edit_by_rc"), Some(190.0));
    assert_eq!(sc(&session, "gr_edit_nograph_rc"), Some(111.0));
    assert!(
        outcome
            .output
            .contains("note: gr_edit: unsupported graph editor command ignored:"),
        "expected non-fatal gr_edit warning, got:\n{}",
        outcome.output
    );
    // Recorder bookkeeping lines must NOT spam warnings.
    assert!(!outcome.output.contains("added_lines_new = 1"));
    assert!(!outcome.output.contains("added_text_rec = 1"));

    let svg = fs::read_to_string(dir.path().join("edited.svg")).unwrap();
    assert!(svg.contains("Edited Title"), "svg missing title");
    assert!(svg.contains("Sub A"), "svg missing subtitle");
    assert!(svg.contains("Edited X"), "svg missing x title");
    assert!(svg.contains("Edited Y"), "svg missing y title");
    assert!(svg.contains("rs-gr-edit-line"), "svg missing added line");
    assert!(svg.contains("stroke=\"#ff0000\""), "svg missing red stroke");
    assert!(svg.contains("stroke-dasharray=\"6 3\""), "svg missing dash");
    assert!(
        svg.contains("Peak annotation"),
        "svg missing AddTextBox text"
    );
    assert!(svg.contains("Direct label"), "svg missing AddText text");

    let pdf = fs::read(dir.path().join("edited.pdf")).unwrap();
    assert!(pdf.starts_with(b"%PDF-1.4"), "invalid PDF header");
    assert!(pdf.len() > 500, "PDF unexpectedly tiny");

    let comb_svg = fs::read_to_string(dir.path().join("combined.svg")).unwrap();
    assert!(comb_svg.contains("rs-gr-edit-line"));
    assert!(comb_svg.contains("Combined note"));
    let comb_pdf = fs::read(dir.path().join("combined.pdf")).unwrap();
    assert!(comb_pdf.starts_with(b"%PDF-1.4"));
}

#[test]
fn aie115_gr_edit_parser_fuzz_and_edge_cases_never_panic() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    session
        .run_script("clear\nset obs 5\ngen x = _n\ngen y = x^2\nscatter y x\n")
        .unwrap();

    let stress_inputs = [
        "",
        ".",
        "...",
        ".plotregion1.",
        ".title.text = {}",
        ".title.text = {\"\"}",
        ".title.text.Arrpush \"Québec éàü\"",
        ".AddLine",
        ".AddLine added_lines editor 1 2",
        ".AddLine added_lines editor 1e309 -1e309 0 0",
        ".AddLine added_lines editor a b c d",
        ".AddTextBox added_text editor",
        ".AddTextBox added_text editor 1e400 1",
        ".added_text[0].text = {\"oob\"}",
        ".added_text[999999].text = {\"oob\"}",
        ".added_lines[999].style.editstyle linestyle(color(red))",
        ".legend.plotregion1.label[1].text = {\"L1\"}",
        ".legend.plotregion1.label[99999].text = {\"huge\"}",
        ".style.editstyle boxstyle(shadestyle(color(gs12)))",
        ".plotregion1.graph1.yaxis1.style.editstyle majorstyle(tickstyle(textstyle(color(black))))",
        ".title.text = `\"compound \"nested\" quote\"'",
        "nonexistent_graph .title.text = {\"missing\"}",
        "unrecognized_bare_token_without_dot",
    ];
    for raw in stress_inputs {
        let cmd = format!("gr_edit {raw}");
        if raw.starts_with("nonexistent_graph") {
            let err = session.eval(&cmd).unwrap_err();
            assert_eq!(err.rc(), 111);
        } else {
            session.eval(&cmd).unwrap();
        }
    }
    // Verify gr_edit with `{...}` text assignments works inside `{ ... }` control blocks and
    // with Arrpush sequences.
    session
        .run_script(
            r#"
forvalues i = 1/2 {
    gr_edit .title.text = {}
    gr_edit .title.text.Arrpush "Loop Title `i'"
    gr_edit .title.text.Arrpush "Line 2"
}
"#,
        )
        .unwrap();
    assert_eq!(
        session.latest_plot().unwrap().title.as_deref(),
        Some("Loop Title 2\nLine 2")
    );
    session.latest_plot().unwrap().validate().unwrap();
}

#[test]
fn aie116_rolling_fixed_recursive_rrecursive_keep_reject_panel_and_newey() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    session
        .run_script(
            r#"
clear
set obs 15
gen int t = _n
gen double x = _n * 0.5 + mod(_n, 3)
gen double y = 1 + 2 * x + mod(_n * 7, 5) * 0.3
tsset t

* 1. Fixed window with newey HAC + _b _se
preserve
rolling _b _se, window(6) clear nodots: newey y x, lag(1)
scalar n_newey = _N
scalar s1 = start[1]
scalar e1 = end[1]
scalar b_x1 = _b_x[1]
scalar se_x1 = _se_x[1]
restore

* 2. Recursive with stepsize(2) and quarterly %tq start()/end()
preserve
rolling _b, window(6) recursive stepsize(2) start(2) end(12) clear nodots: regress y x
scalar n_rec = _N
scalar rec_s_last = start[_N]
scalar rec_e_last = end[_N]
restore

* 3. Reverse-recursive with stepsize(2)
preserve
rolling _b, window(6) rrecursive stepsize(2) clear nodots: regress y x
scalar n_rrec = _N
scalar rrec_s1 = start[1]
scalar rrec_e1 = end[1]
scalar rrec_s_last = start[_N]
restore

* 4. keep(x) right-edge vs keep(x, start) left-edge + saving() preserves memory dataset
rolling _b, window(5) keep(x) saving("roll_out.dta", replace) nodots: regress y x
scalar n_after_saving = _N
use "roll_out.dta", clear
scalar date1_right = date[1]

* 5. Panel xtset + reject() posts missing for rejected windows + error guards
clear
set obs 16
gen int panel = cond(_n <= 8, 1, 2)
bysort panel: gen int pt = _n
gen double x = _n * 0.3 + mod(_n, 4)
gen double y = 0.5 + 1.5 * x + mod(_n, 3) * 0.1
xtset panel pt
capture rolling _b, window(4) nodots: regress y x
scalar rc_dirty = _rc
capture rolling _b, clear nodots: regress y x
scalar rc_nowin = _rc
capture rolling _b, window(4) recursive rrecursive clear nodots: regress y x
scalar rc_both = _rc
rolling _b, window(4) keep(x) reject(_b[x] > 1.47) clear nodots: regress y x
scalar n_panel = _N
scalar rej_miss = missing(_b_x[1])
scalar ok_row2 = !missing(_b_x[2])

* 6. Shrunk Tier-2 live-fuzz discrepancies:
*    (a) Unnamed expr after named expr uses 1-based expression position (`_stat_2`).
*    (b) Panel newey without `force` fails with r(198); with `force` succeeds.
clear
set obs 16
gen byte panel = cond(_n <= 8, 1, 2)
gen int pt = cond(_n <= 8, _n, _n - 8)
gen double x = _n * 0.3 + mod(_n, 4)
gen double y = 0.5 + 1.5 * x + mod(_n, 3) * 0.1
xtset panel pt
capture rolling _b, w(5) r clear nodots: newey y x, lag(1)
scalar rc_panel_newey_noforce = _rc
preserve
rolling _b, w(5) r clear nodots: newey y x, lag(1) force
scalar n_panel_newey_force = _N
restore
preserve
keep if panel == 1
tsset pt
rolling m=r(mean) r(sd), w(4) clear nodots: summarize y
confirm variable _stat_2
scalar stat2_ok = (_rc == 0) & !missing(_stat_2[1])
restore
"#,
        )
        .unwrap();

    assert_eq!(sc(&session, "n_newey"), Some(10.0));
    assert_eq!(sc(&session, "s1"), Some(1.0));
    assert_eq!(sc(&session, "e1"), Some(6.0));
    assert!((sc(&session, "b_x1").unwrap() - 1.929412).abs() < 1e-4);
    assert!((sc(&session, "se_x1").unwrap() - 0.1953286).abs() < 1e-4);
    assert_eq!(sc(&session, "n_rec"), Some(3.0)); // (2,7), (2,9), (2,11)
    assert_eq!(sc(&session, "rec_s_last"), Some(2.0));
    assert_eq!(sc(&session, "rec_e_last"), Some(11.0));
    assert_eq!(sc(&session, "n_rrec"), Some(5.0)); // (1,15), (3,15), (5,15), (7,15), (9,15)
    assert_eq!(sc(&session, "rrec_s1"), Some(1.0));
    assert_eq!(sc(&session, "rrec_e1"), Some(15.0));
    assert_eq!(sc(&session, "rrec_s_last"), Some(9.0));
    assert_eq!(sc(&session, "n_after_saving"), Some(15.0));
    // x at t=5 is 5*0.5 + mod(5,3) = 2.5 + 2 = 4.5
    assert!((sc(&session, "date1_right").unwrap() - 4.5).abs() < 1e-5);
    assert_eq!(sc(&session, "rc_dirty"), Some(4.0));
    assert_eq!(sc(&session, "rc_nowin"), Some(198.0));
    assert_eq!(sc(&session, "rc_both"), Some(198.0));
    assert_eq!(sc(&session, "n_panel"), Some(10.0));
    assert_eq!(sc(&session, "rej_miss"), Some(1.0));
    assert_eq!(sc(&session, "ok_row2"), Some(1.0));
    assert_eq!(sc(&session, "rc_panel_newey_noforce"), Some(198.0));
    assert_eq!(sc(&session, "n_panel_newey_force"), Some(8.0));
    assert_eq!(sc(&session, "stat2_ok"), Some(1.0));
}

// =============================================================================================
// Pure-Rust GIS (spshape2dta, shp2dta, twoway area, spmap)
// =============================================================================================

fn make_test_polygon_shapefile() -> (Vec<u8>, Vec<u8>) {
    let mut recs: Vec<u8> = Vec::new();
    let push_poly = |buf: &mut Vec<u8>, rec_num: i32, rings: &[&[(f64, f64)]]| {
        let n_parts = rings.len() as i32;
        let all_pts: Vec<(f64, f64)> = rings.iter().flat_map(|r| r.iter().copied()).collect();
        let n_pts = all_pts.len() as i32;
        let xmin = all_pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let ymin = all_pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let xmax = all_pts
            .iter()
            .map(|p| p.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let ymax = all_pts
            .iter()
            .map(|p| p.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(&5i32.to_le_bytes());
        body.extend_from_slice(&xmin.to_le_bytes());
        body.extend_from_slice(&ymin.to_le_bytes());
        body.extend_from_slice(&xmax.to_le_bytes());
        body.extend_from_slice(&ymax.to_le_bytes());
        body.extend_from_slice(&n_parts.to_le_bytes());
        body.extend_from_slice(&n_pts.to_le_bytes());
        let mut off = 0i32;
        for r in rings {
            body.extend_from_slice(&off.to_le_bytes());
            off += r.len() as i32;
        }
        for (x, y) in all_pts {
            body.extend_from_slice(&x.to_le_bytes());
            body.extend_from_slice(&y.to_le_bytes());
        }
        buf.extend_from_slice(&rec_num.to_be_bytes());
        buf.extend_from_slice(&((body.len() / 2) as i32).to_be_bytes());
        buf.extend_from_slice(&body);
    };
    // State 1: 4x4 outer square with 1x1 inner hole at (1,1)-(2,2).
    // Area = 16 - 1 = 15; centroid = ((16*2 - 1*1.5)/15, (16*2 - 1*1.5)/15) = (30.5/15, 30.5/15)
    let s1_outer = [(0.0, 0.0), (0.0, 4.0), (4.0, 4.0), (4.0, 0.0), (0.0, 0.0)];
    let s1_hole = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0), (1.0, 1.0)];
    // State 2: rectangle [4,8] x [0,4], centroid = (6, 2)
    let s2_box = [(4.0, 0.0), (4.0, 4.0), (8.0, 4.0), (8.0, 0.0), (4.0, 0.0)];
    // State 3: rectangle [0,4] x [4,8], centroid = (2, 6)
    let s3_box = [(0.0, 4.0), (0.0, 8.0), (4.0, 8.0), (4.0, 4.0), (0.0, 4.0)];
    push_poly(&mut recs, 1, &[&s1_outer, &s1_hole]);
    push_poly(&mut recs, 2, &[&s2_box]);
    push_poly(&mut recs, 3, &[&s3_box]);

    let total_bytes = 100 + recs.len();
    let mut shp = vec![0u8; 100];
    shp[0..4].copy_from_slice(&9994i32.to_be_bytes());
    shp[24..28].copy_from_slice(&((total_bytes / 2) as i32).to_be_bytes());
    shp[28..32].copy_from_slice(&1000i32.to_le_bytes());
    shp[32..36].copy_from_slice(&5i32.to_le_bytes());
    shp[36..44].copy_from_slice(&0.0f64.to_le_bytes());
    shp[44..52].copy_from_slice(&0.0f64.to_le_bytes());
    shp[52..60].copy_from_slice(&8.0f64.to_le_bytes());
    shp[60..68].copy_from_slice(&8.0f64.to_le_bytes());
    shp.extend_from_slice(&recs);

    // .dbf with NAME (C, 8), SCORE (N, 8, 2), DT (D, 8)
    let hdr_len = 32 + 3 * 32 + 1;
    let rec_len = 1 + 8 + 8 + 8;
    let mut dbf = vec![0u8; hdr_len + 3 * rec_len + 1];
    dbf[0] = 0x03;
    dbf[1] = 126;
    dbf[2] = 12;
    dbf[3] = 11;
    dbf[4..8].copy_from_slice(&3u32.to_le_bytes());
    dbf[8..10].copy_from_slice(&(hdr_len as u16).to_le_bytes());
    dbf[10..12].copy_from_slice(&(rec_len as u16).to_le_bytes());
    dbf[32..36].copy_from_slice(b"NAME");
    dbf[43] = b'C';
    dbf[48] = 8;
    dbf[64..69].copy_from_slice(b"SCORE");
    dbf[75] = b'N';
    dbf[80] = 8;
    dbf[81] = 2;
    dbf[96..98].copy_from_slice(b"DT");
    dbf[107] = b'D';
    dbf[112] = 8;
    dbf[hdr_len - 1] = 0x0D;
    // 1 (flag) + 8 (NAME) + 8 (SCORE) + 8 (DT) = 25 bytes per record
    dbf[hdr_len..hdr_len + rec_len].copy_from_slice(b" Alpha      10.5020240115");
    dbf[hdr_len + rec_len..hdr_len + 2 * rec_len].copy_from_slice(b" Beta       25.00        ");
    dbf[hdr_len + 2 * rec_len..hdr_len + 3 * rec_len].copy_from_slice(b" Gamma           20250601");
    dbf[hdr_len + 3 * rec_len] = 0x1A;

    (shp, dbf)
}

#[test]
fn aie117_spshape2dta_shp2dta_twoway_area_and_spmap_pdf() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (shp, dbf) = make_test_polygon_shapefile();
    fs::write(tmp.path().join("states.shp"), &shp).unwrap();
    fs::write(tmp.path().join("states.dbf"), &dbf).unwrap();

    let mut session = StataSession::new(tmp.path());
    session
        .run_script(
            r#"
* 1. spshape2dta parity: rejects clear (r(198)), preserves memory, computes exact hole centroids
clear
set obs 2
gen byte keepme = _n
capture spshape2dta states, saving(sp_out) replace clear
scalar rc_sp_clear = _rc
spshape2dta states, saving(sp_out) replace
scalar mem_preserved = _N
capture spshape2dta states, saving(sp_out)
scalar rc_sp_exists = _rc
use sp_out, clear
scalar sp_n = _N
scalar cx1 = _CX[1]
scalar cy1 = _CY[1]
scalar cx2 = _CX[2]
scalar dt1 = DT[1]
use sp_out_shp, clear
scalar shp_rows = _N
count if missing(_X) & missing(_Y)
scalar shp_seps = r(N)

* 2. shp2dta with genid + gencentroids + replace
shp2dta using states.shp, database(st_db) coordinates(st_coord) genid(state_id) gencentroids(c) replace
use st_db, clear
scalar db_n = _N
scalar db_cx1 = x_c[1]
scalar db_id3 = state_id[3]

* 3. Point overlay dataset (e.g. facility locations)
preserve
clear
set obs 2
gen double lon = cond(_n == 1, 2.5, 6.0)
gen double lat = cond(_n == 1, 3.0, 2.0)
gen byte arm = _n
save facilities, replace
restore

* 4. spmap choropleth with point overlay -> export valid vector PDF
spmap SCORE using st_coord, id(state_id) clmethod(quantile) clnumber(2) ///
    fcolor(Blues) ocolor(black) osize(thin) ndfcolor(gs14) ndlabel("No score") ///
    point(data(facilities) xcoord(lon) ycoord(lat) by(arm) fcolor(red navy) legenda(on)) ///
    title("Study Regions") name(map1, replace)
graph export "studymap.pdf", replace

* 5. twoway area enhancements: horizontal, vertical conflict r(198), nodropbase, cmissing(y|n)
clear
set obs 6
gen double x = _n
gen double y = _n * 1.5
replace y = . in 3
capture tw area y x, hor vert
scalar rc_hor_vert = _rc
tw area y x, hor base(1) nodropb name(a_hor, replace)
tw area y x, cmiss(y) fcolor(navy) fintensity(50) lcolor(cranberry) name(a_cmiss_y, replace)
tw area y x, cmiss(n) name(a_cmiss_n, replace)
"#,
        )
        .unwrap();

    assert_eq!(sc(&session, "rc_sp_clear"), Some(198.0));
    assert_eq!(sc(&session, "mem_preserved"), Some(2.0));
    assert_eq!(sc(&session, "rc_sp_exists"), Some(602.0));
    assert_eq!(sc(&session, "sp_n"), Some(3.0));
    // Exact multi-ring polygon centroid: (30.5/15, 30.5/15) = 2.0333333333...
    assert!((sc(&session, "cx1").unwrap() - (30.5 / 15.0)).abs() < 1e-12);
    assert!((sc(&session, "cy1").unwrap() - (30.5 / 15.0)).abs() < 1e-12);
    assert!((sc(&session, "cx2").unwrap() - 6.0).abs() < 1e-12);
    // 2024-01-15 in Stata %td = 23390
    assert_eq!(sc(&session, "dt1"), Some(23390.0));
    // 4 rings (2 for state 1 + 1 + 1) => 4 separator rows + 20 vertices = 24 rows
    assert_eq!(sc(&session, "shp_rows"), Some(24.0));
    assert_eq!(sc(&session, "shp_seps"), Some(4.0));

    assert_eq!(sc(&session, "db_n"), Some(3.0));
    assert!((sc(&session, "db_cx1").unwrap() - (30.5 / 15.0)).abs() < 1e-12);
    assert_eq!(sc(&session, "db_id3"), Some(3.0));

    // Verify studymap.pdf was exported as a real non-empty PDF and SVG has map marks + legend
    let pdf_bytes = fs::read(tmp.path().join("studymap.pdf")).expect("studymap.pdf");
    assert!(pdf_bytes.starts_with(b"%PDF-"), "valid PDF header");
    assert!(pdf_bytes.len() > 1_000, "non-trivial vector PDF");
    let map_plot = session
        .plots()
        .iter()
        .find(|p| p.name.as_deref() == Some("map1"))
        .expect("map1 recorded");
    let map_svg = map_plot.svg.as_deref().expect("map1 svg");
    assert!(map_svg.contains("Study Regions"));
    assert!(map_svg.contains("rs-area-fill"));
    assert!(map_svg.contains("fill-rule=\"evenodd\""));
    assert!(map_svg.contains("rs-scatter"));
    assert!(!map_svg.contains("rs-axes"), "map_mode hides numeric axes");

    // Verify twoway area behaviors
    assert_eq!(sc(&session, "rc_hor_vert"), Some(198.0));
    let a_y = session
        .plots()
        .iter()
        .find(|p| p.name.as_deref() == Some("a_cmiss_y"))
        .unwrap();
    let a_n = session
        .plots()
        .iter()
        .find(|p| p.name.as_deref() == Some("a_cmiss_n"))
        .unwrap();
    assert!(!a_y.metadata.contains_key("subpath_starts"));
    assert!(a_n.metadata.contains_key("subpath_starts"));
    let a_y_svg = a_y.svg.as_deref().unwrap();
    // Black-box Stata 19.5: navy with half the intensity.
    assert!(a_y_svg.contains("fill=\"#8da3b7\""));
    assert!(a_y_svg.contains("stroke=\"#c10534\""));
}

#[test]
fn aie117_gis_corrupt_inputs_fail_closed_without_panic() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (shp, dbf) = make_test_polygon_shapefile();

    // 1. Bad file code
    let mut bad_code = shp.clone();
    bad_code[0..4].copy_from_slice(&1234i32.to_be_bytes());
    fs::write(tmp.path().join("badcode.shp"), &bad_code).unwrap();
    fs::write(tmp.path().join("badcode.dbf"), &dbf).unwrap();

    // 2. Truncated .shp
    fs::write(tmp.path().join("trunc.shp"), &shp[..80]).unwrap();
    fs::write(tmp.path().join("trunc.dbf"), &dbf).unwrap();

    // 3. Adversarial huge n_parts / n_pts inside record body
    let mut huge = shp.clone();
    // First record body starts at byte 108; n_parts is at +36 (byte 144), n_pts at +40 (byte 148).
    huge[144..148].copy_from_slice(&i32::MAX.to_le_bytes());
    huge[148..152].copy_from_slice(&i32::MAX.to_le_bytes());
    fs::write(tmp.path().join("huge.shp"), &huge).unwrap();
    fs::write(tmp.path().join("huge.dbf"), &dbf).unwrap();

    // 4. Valid files for genid collision check
    fs::write(tmp.path().join("valid.shp"), &shp).unwrap();
    fs::write(tmp.path().join("valid.dbf"), &dbf).unwrap();

    let mut session = StataSession::new(tmp.path());
    session
        .run_script(
            r#"
capture spshape2dta badcode, saving(out1) replace
scalar rc_badcode = _rc
capture spshape2dta trunc, saving(out2) replace
scalar rc_trunc = _rc
capture shp2dta using huge.shp, database(h_db) coordinates(h_co) replace
scalar rc_huge = _rc
capture shp2dta using valid.shp, database(v_db) coordinates(v_co) genid(NAME) replace
scalar rc_collide = _rc
capture shp2dta using missing.shp, database(m_db) coordinates(m_co) replace
scalar rc_missing = _rc
"#,
        )
        .unwrap();

    assert_eq!(sc(&session, "rc_badcode"), Some(610.0));
    assert_eq!(sc(&session, "rc_trunc"), Some(610.0));
    assert_eq!(sc(&session, "rc_huge"), Some(610.0));
    assert_eq!(sc(&session, "rc_collide"), Some(110.0));
    assert_eq!(sc(&session, "rc_missing"), Some(601.0));
}

// =============================================================================================
// Psychometric & inequality commands (alpha, factor, rotate, ineqdeco)
// =============================================================================================

#[test]
fn aie118_alpha_factor_rotate_and_ineqdeco() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut session = StataSession::new(tmp.path());
    session
        .run_script(
            r#"
clear
set obs 40
gen double z1 = sin(_n * 0.3) + 0.1 * mod(_n, 5)
gen double z2 = cos(_n * 0.25) - 0.1 * mod(_n, 7)
gen double x1 = 0.9 * z1 + 0.2 * mod(_n, 3)
gen double x2 = 0.8 * z1 - 0.15 * mod(_n, 4)
gen double x3 = -0.85 * z1 + 0.2 * mod(_n, 6)
gen double x4 = 0.75 * z2 + 0.25 * mod(_n, 5)
gen double x5 = 0.85 * z2 - 0.1 * mod(_n, 3)
replace x2 = . in 3
replace x5 = . in 7

* 1. alpha default (auto sign reversal), item, std, casewise, gen
alpha x1 x2 x3 x4, item
scalar a_def = r(alpha)
scalar a_cov = r(cov)
scalar a_k = r(k)
matrix A_del = r(Alpha)
scalar a_del1 = A_del[1,1]

alpha x1 x2 x3 x4, std asis casewise item gen(sc_std)
scalar a_std = r(alpha)
scalar a_rho = r(rho)
quietly summarize sc_std
scalar n_sc_std = r(N)

* 2. factor pf / pcf / ipf / ml + predict (regression & bartlett)
factor x1 x2 x3 x4 x5, pcf factors(2) mineigen(0)
scalar f_pcf = e(f)
scalar n_pcf = e(N)
scalar chi2_i = e(chi2_i)
predict pf1 pf2, bartlett
quietly summarize pf1
scalar n_pf1 = r(N)

* 3. rotate: varimax, varimax norm, promax(3), oblimin, equamax, parsimax, clear
rotate, varimax
matrix RV = e(r_Ev)
scalar rv1 = RV[1,1]
scalar rv2 = RV[1,2]
predict vr1 vr2
quietly summarize vr1
scalar n_vr1 = r(N)

rotate, promax(3)
matrix RP = e(r_Phi)
scalar rp_off = RP[1,2]

rotate, oblimin
scalar ob_fmin = e(r_fmin)

rotate, equamax
scalar eq_fmin = e(r_fmin)

rotate, parsimax
scalar pa_fmin = e(r_fmin)

rotate, clear
capture confirm matrix e(r_L)
scalar rc_after_clear = _rc

* 4. factor ml
factor x1 x2 x3 x4 x5, ml factors(2)
scalar ml_ll = e(ll)
scalar ml_aic = e(aic)
scalar ml_bic = e(bic)

* 5. ineqdeco exact analytical & additive within+between decomposition
clear
set obs 8
gen byte grp = cond(_n <= 4, 1, 2)
gen double inc = cond(_n == 1, 10, cond(_n == 2, 20, cond(_n == 3, 30, cond(_n == 4, 40, cond(_n == 5, 50, cond(_n == 6, 100, cond(_n == 7, 150, 200)))))))
ineqdeco inc, bygroup(grp)
scalar gini = r(gini)
scalar ge0 = r(ge0)
scalar ge1 = r(ge1)
scalar ge2 = r(ge2)
scalar gem1 = r(gem1)
scalar a05 = r(ahalf)
scalar a1 = r(a1)
scalar a2 = r(a2)
scalar w_ge0 = r(within_ge0)
scalar b_ge0 = r(between_ge0)
scalar w_ge1 = r(within_ge1)
scalar b_ge1 = r(between_ge1)
scalar w_ge2 = r(within_ge2)
scalar b_ge2 = r(between_ge2)
scalar w_gem1 = r(within_gem1)
scalar b_gem1 = r(between_gem1)
"#,
        )
        .unwrap();

    // Matches our black-box Stata 19.5 probe values
    assert!((sc(&session, "a_def").unwrap() - 0.9290538538).abs() < 1e-5);
    assert!((sc(&session, "a_cov").unwrap() - 0.3489177899).abs() < 1e-5);
    assert_eq!(sc(&session, "a_k"), Some(4.0));
    assert!((sc(&session, "a_del1").unwrap() - 0.88477145).abs() < 1e-5);
    assert!((sc(&session, "a_std").unwrap() - 0.01770011).abs() < 1e-5);
    assert!((sc(&session, "a_rho").unwrap() - 0.00448456).abs() < 1e-5);
    assert_eq!(sc(&session, "n_sc_std"), Some(39.0));

    assert_eq!(sc(&session, "f_pcf"), Some(2.0));
    assert_eq!(sc(&session, "n_pcf"), Some(38.0));
    assert!((sc(&session, "chi2_i").unwrap() - 193.7619888).abs() < 1e-4);
    assert_eq!(sc(&session, "n_pf1"), Some(38.0));
    assert_eq!(sc(&session, "n_vr1"), Some(38.0));
    assert!(sc(&session, "rv1").unwrap() >= sc(&session, "rv2").unwrap());
    assert!(sc(&session, "rp_off").unwrap().abs() > 0.1);
    assert!(sc(&session, "ob_fmin").unwrap().is_finite());
    assert!(sc(&session, "eq_fmin").unwrap().is_finite());
    assert!(sc(&session, "pa_fmin").unwrap().is_finite());
    assert_ne!(sc(&session, "rc_after_clear"), Some(0.0));
    assert!(sc(&session, "ml_ll").unwrap() <= 0.0);
    assert!(sc(&session, "ml_bic").unwrap() > sc(&session, "ml_aic").unwrap());

    // Exact inequality identities: Gini([10,20,30,40,50,100,150,200]) = 2200/4800 = 11/24;
    // within + between == total for ALL four GE indices!
    assert!((sc(&session, "gini").unwrap() - (11.0 / 24.0)).abs() < 1e-12);
    assert!(
        (sc(&session, "w_ge0").unwrap() + sc(&session, "b_ge0").unwrap()
            - sc(&session, "ge0").unwrap())
        .abs()
            < 1e-12
    );
    assert!(
        (sc(&session, "w_ge1").unwrap() + sc(&session, "b_ge1").unwrap()
            - sc(&session, "ge1").unwrap())
        .abs()
            < 1e-12
    );
    assert!(
        (sc(&session, "w_ge2").unwrap() + sc(&session, "b_ge2").unwrap()
            - sc(&session, "ge2").unwrap())
        .abs()
            < 1e-12
    );
    assert!(
        (sc(&session, "w_gem1").unwrap() + sc(&session, "b_gem1").unwrap()
            - sc(&session, "gem1").unwrap())
        .abs()
            < 1e-12
    );
    // Exact Atkinson identities: A(1) = 1 - exp(-GE(0)), A(2) = 1 - 1/(1 + 2*GE(-1))
    assert!(
        (sc(&session, "a1").unwrap() - (1.0 - (-sc(&session, "ge0").unwrap()).exp())).abs() < 1e-12
    );
    assert!(
        (sc(&session, "a2").unwrap() - (1.0 - 1.0 / (1.0 + 2.0 * sc(&session, "gem1").unwrap())))
            .abs()
            < 1e-12
    );
    assert!(
        sc(&session, "a05").unwrap() > 0.0
            && sc(&session, "a05").unwrap() < sc(&session, "a1").unwrap()
    );
}

#[test]
fn aie118_shrunk_ipf_ml_rotate_and_weighted_ineqdeco() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut session = StataSession::new(tmp.path());
    session
        .run_script(
            r#"
clear
set obs 48
gen double f1 = sin(_n * 0.4) + 0.3 * mod(_n, 5) - 0.6
gen double f2 = cos(_n * 0.35) - 0.25 * mod(_n, 7) + 0.8
gen double v1 = 1.2 * f1 + 0.2 * f2 + 0.3 * mod(_n * 3, 7) * 0.2
gen double v2 = 0.9 * f1 - 0.1 * f2 + 0.25 * mod(_n * 5, 11) * 0.15
gen double v3 = -0.8 * f1 + 0.3 * f2 + 0.2 * mod(_n * 7, 13) * 0.15
gen double v4 = 0.15 * f1 + 1.1 * f2 + 0.25 * mod(_n * 11, 9) * 0.2
gen double v5 = -0.1 * f1 + 0.95 * f2 + 0.3 * mod(_n * 13, 7) * 0.15

* 1. factor ipf default L2 convergence
factor v1 v2 v3 v4 v5, ipf factors(2)
scalar ipf_evsum = e(evsum)

* 2. factor ml Heywood boundary (v5 = 1e-5 * (1 - SMC_5)) + exact tight optimum
factor v1 v2 v3 v4 v5, ml fa(2) tol(1e-10) ltol(1e-10) nrtol(1e-10)
scalar ml_ll = e(ll)
scalar ml_evsum = e(evsum)
matrix MP = e(Psi)
scalar ml_psi5 = MP[1,5]

* 3. rotate equamax exact Jennrich GPF parity + oblique cf(0.5)
factor v1 v2 v3 v4 v5, pcf factors(2)
rotate, equa
matrix RL = e(r_L)
scalar eq_l51 = abs(RL[5,1])
rotate, cf(0.5) oblique
matrix RP = e(r_Phi)
scalar cf_phi12 = RP[1,2]

* 4. ineqdeco with analytic and frequency weights
clear
set obs 4
gen double inc = cond(_n == 1, 10, cond(_n == 2, 20, cond(_n == 3, 30, 40)))
gen int fw = cond(_n <= 2, 2, 1)
gen double aw = cond(_n <= 2, 2.0, 1.0)
ineqdeco inc [fw=fw]
scalar gini_fw = r(gini)
scalar ge1_fw = r(ge1)
ineqdeco inc [aw=aw]
scalar gini_aw = r(gini)
scalar ge1_aw = r(ge1)
"#,
        )
        .unwrap();

    // Shrunk Stata 19.5 differential values
    assert!((sc(&session, "ipf_evsum").unwrap() - 4.9227).abs() < 0.02);
    assert!((sc(&session, "ml_ll").unwrap() - (-0.66461655456)).abs() < 1e-7);
    assert!((sc(&session, "ml_evsum").unwrap() - 4.922736511785).abs() < 1e-6);
    assert!((sc(&session, "ml_psi5").unwrap() - 2.3006559e-7).abs() < 1e-11);
    assert!((sc(&session, "eq_l51").unwrap() - 0.027978581687).abs() < 1e-6);
    assert!(sc(&session, "cf_phi12").unwrap().abs() < 1.0);
    // Analytic and frequency weights with proportional weights yield identical inequality indices
    assert!((sc(&session, "gini_fw").unwrap() - sc(&session, "gini_aw").unwrap()).abs() < 1e-12);
    assert!((sc(&session, "ge1_fw").unwrap() - sc(&session, "ge1_aw").unwrap()).abs() < 1e-12);
    // Exact Gini of [10, 10, 20, 20, 30, 40]: mean = 130/6, Gini = 260 / (12 * 130) = 1/6? Let's check exact sum |xi-xj|/(2*N^2*mu) = 420 / (2*6*130) = 7/26.
    assert!((sc(&session, "gini_fw").unwrap() - (7.0 / 26.0)).abs() < 1e-12);
}

// =============================================================================================
// Programmable maximum-likelihood engine (`ml`) & general derivative optimizer
// =============================================================================================

#[test]
fn aie119_ml_lf_d0_d1_d2_techniques_constraints_scores_and_predict() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut session = StataSession::new(tmp.path());
    session
        .run_script(
            r#"
clear all
set obs 50
gen double x1 = sin(_n * 0.37) + 0.1 * mod(_n, 5)
gen double x2 = cos(_n * 0.29) - 0.15 * mod(_n, 4)
gen double y = 1.5 + 0.8 * x1 - 0.5 * x2 + 0.25 * sin(_n * 1.9)
gen byte yb = (0.2 + 1.1 * x1 - 0.7 * x2 + 0.4 * sin(_n * 1.3) > 0)
gen byte cl = mod(_n, 5) + 1
gen int fw = mod(_n, 3) + 1

* Built-in probit baseline for exact parity check against custom d0/d1/d2/lf evaluators
quietly probit yb x1 x2
scalar p_ll = e(ll)
scalar p_b1 = _b[x1]
scalar p_b2 = _b[x2]
scalar p_se1 = _se[x1]

* 1. d2 evaluator (default H) with interactive check/init/maximize/display/predict
program define myprobit_d2
    args todo b lnf g H
    tempvar xb lj d1 d2
    mleval `xb' = `b', eq(1)
    quietly gen double `lj' = cond($ML_y1 == 1, normal(`xb'), normal(-`xb'))
    mlsum `lnf' = ln(`lj')
    if (`todo' == 0 | `lnf' >= .) exit
    quietly gen double `d1' = cond($ML_y1 == 1, normalden(`xb')/`lj', -normalden(`xb')/`lj')
    mlvecsum `lnf' `g' = `d1', eq(1)
    if (`todo' == 1 | `lnf' >= .) exit
    quietly gen double `d2' = -`d1' * (`d1' + `xb')
    mlmatsum `lnf' `H' = `d2', eq(1,1)
end
ml model d2 myprobit_d2 (yb = x1 x2)
ml query
ml init x1=0.1 x2=-0.1 _cons=0
ml check
quietly ml maximize
ml display
scalar d2_ll = e(ll)
scalar d2_b1 = _b[x1]
scalar d2_b2 = _b[x2]
scalar d2_se1 = _se[x1]
predict double xb_d2, xb
predict double se_d2, stdp
quietly summarize xb_d2
scalar n_xb = r(N)
quietly summarize se_d2
scalar min_se = r(min)
ml clear

* 2. d2 evaluator with `negh` option
program define myprobit_negh
    args todo b lnf g negH
    tempvar xb lj d1 d2
    mleval `xb' = `b', eq(1)
    quietly gen double `lj' = cond($ML_y1 == 1, normal(`xb'), normal(-`xb'))
    mlsum `lnf' = ln(`lj')
    if (`todo' == 0 | `lnf' >= .) exit
    quietly gen double `d1' = cond($ML_y1 == 1, normalden(`xb')/`lj', -normalden(`xb')/`lj')
    mlvecsum `lnf' `g' = `d1', eq(1)
    if (`todo' == 1 | `lnf' >= .) exit
    quietly gen double `d2' = `d1' * (`d1' + `xb')
    mlmatsum `lnf' `negH' = `d2', eq(1,1)
end
quietly ml model d2 myprobit_negh (yb = x1 x2), negh maximize
scalar negh_ll = e(ll)
scalar negh_b1 = _b[x1]
scalar negh_se1 = _se[x1]

* 3. d0 and d1 evaluators
program define myprobit_d0
    args todo b lnf
    tempvar xb
    mleval `xb' = `b', eq(1)
    mlsum `lnf' = cond($ML_y1 == 1, lnnormal(`xb'), lnnormal(-`xb'))
end
quietly ml model d0 myprobit_d0 (yb = x1 x2), maximize
scalar d0_ll = e(ll)
scalar d0_b1 = _b[x1]

program define myprobit_d1
    args todo b lnf g
    tempvar xb lj d1
    mleval `xb' = `b', eq(1)
    quietly gen double `lj' = cond($ML_y1 == 1, normal(`xb'), normal(-`xb'))
    mlsum `lnf' = ln(`lj')
    if (`todo' == 0 | `lnf' >= .) exit
    quietly gen double `d1' = cond($ML_y1 == 1, normalden(`xb')/`lj', -normalden(`xb')/`lj')
    mlvecsum `lnf' `g' = `d1', eq(1)
end
quietly ml model d1 myprobit_d1 (yb = x1 x2), technique(bfgs) tol(1e-10) ltol(1e-10) nrtol(1e-10) maximize
scalar d1_ll = e(ll)
scalar d1_b1 = _b[x1]

* 4. Multi-equation `lf` OLS with `/lnsigma` free parameter, constraints, cluster, dfp, bhhh, ml score, predict scores
program define myols_lf
    args lnf xb lns
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', exp(`lns'))
end
quietly regress y x1 x2
scalar ols_b1 = _b[x1]
scalar ols_b2 = _b[x2]

quietly ml model lf myols_lf (y = x1 x2) /lnsigma, technique(bfgs 3 nr) maximize
scalar lf_b1 = _b[x1]
scalar lf_b2 = _b[x2]
scalar lf_lns = _b[/lnsigma]
scalar lf_keq = e(k_eq)
scalar lf_keqm = e(k_eq_model)
ml score double sc1 sc2
quietly summarize sc1
scalar sc1_mean = r(mean)
predict double psc*, scores
quietly summarize psc1
scalar psc1_mean = r(mean)

* Constrained `lf` with `/lnsigma` and projected gradient == 0 on constrained param
constraint drop _all
constraint 1 x1 = 0.5
quietly ml model lf myols_lf (y = x1 x2) /lnsigma, constraints(1) vce(cluster cl) maximize
scalar cns_b1 = _b[x1]
scalar cns_rank = e(rank)
scalar cns_nclust = e(N_clust)
matrix CG = e(gradient)
scalar cns_g1 = CG[1,1]

* `bhhh` + `vce(opg)` and `dfp`
quietly ml model lf myols_lf (y = x1 x2) (), technique(bhhh) vce(opg) tol(1e-10) ltol(1e-10) nrtol(1e-10) maximize
scalar bhhh_b1 = _b[x1]
quietly ml model lf myols_lf (y = x1 x2) (), technique(dfp) tol(1e-10) ltol(1e-10) nrtol(1e-10) maximize
scalar dfp_b1 = _b[x1]
"#,
        )
        .unwrap();

    // Exact parity of custom d2 / negh / d0 / d1 probit against built-in `probit`
    let p_ll = sc(&session, "p_ll").unwrap();
    let p_b1 = sc(&session, "p_b1").unwrap();
    let p_b2 = sc(&session, "p_b2").unwrap();
    let p_se1 = sc(&session, "p_se1").unwrap();

    assert!((sc(&session, "d2_ll").unwrap() - p_ll).abs() < 1e-7);
    assert!((sc(&session, "d2_b1").unwrap() - p_b1).abs() < 1e-6);
    assert!((sc(&session, "d2_b2").unwrap() - p_b2).abs() < 1e-6);
    assert!((sc(&session, "d2_se1").unwrap() - p_se1).abs() < 1e-6);
    assert_eq!(sc(&session, "n_xb"), Some(50.0));
    assert!(sc(&session, "min_se").unwrap() > 0.0);

    assert!((sc(&session, "negh_ll").unwrap() - p_ll).abs() < 1e-7);
    assert!((sc(&session, "negh_b1").unwrap() - p_b1).abs() < 1e-6);
    assert!((sc(&session, "negh_se1").unwrap() - p_se1).abs() < 1e-6);

    assert!((sc(&session, "d0_ll").unwrap() - p_ll).abs() < 1e-7);
    assert!((sc(&session, "d0_b1").unwrap() - p_b1).abs() < 1e-5);
    assert!((sc(&session, "d1_ll").unwrap() - p_ll).abs() < 1e-7);
    assert!((sc(&session, "d1_b1").unwrap() - p_b1).abs() < 1e-5);

    // Exact parity of custom `lf` OLS against `regress` across hybrid, bhhh, dfp
    let ols_b1 = sc(&session, "ols_b1").unwrap();
    let ols_b2 = sc(&session, "ols_b2").unwrap();
    assert!((sc(&session, "lf_b1").unwrap() - ols_b1).abs() < 1e-6);
    assert!((sc(&session, "lf_b2").unwrap() - ols_b2).abs() < 1e-6);
    assert!(sc(&session, "lf_lns").unwrap().is_finite());
    assert_eq!(sc(&session, "lf_keq"), Some(2.0));
    assert_eq!(sc(&session, "lf_keqm"), Some(1.0));
    assert!(sc(&session, "sc1_mean").unwrap().abs() < 1e-6);
    assert!(sc(&session, "psc1_mean").unwrap().abs() < 1e-6);

    // Constrained fit: exact x1 == 0.5, rank == 3, N_clust == 5, projected gradient[1] == 0
    assert!((sc(&session, "cns_b1").unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(sc(&session, "cns_rank"), Some(3.0));
    assert_eq!(sc(&session, "cns_nclust"), Some(5.0));
    assert!(sc(&session, "cns_g1").unwrap().abs() < 1e-10);

    assert!((sc(&session, "bhhh_b1").unwrap() - ols_b1).abs() < 1e-5);
    assert!((sc(&session, "dfp_b1").unwrap() - ols_b1).abs() < 1e-5);
}

#[test]
fn phase2_review_hardening_regressions() {
    use tempfile::tempdir;

    let tmp = tempdir().unwrap();

    // 1. ML hardening: estimates store/restore, dataset shrink/sort, evaluator sort, score overwrite,
    //    lf0 fw OPG + nocons scores, ml check omitted H, iterate(0), abbreviated offset, collinearity,
    //    failed ml model clearing, nonexistent evaluator, mlmatbysum 2/3-var + weights, Mata cluster.
    let mut session = StataSession::new(tmp.path().to_path_buf());
    session
        .run_script(
            r#"
clear
set obs 10
gen double x = _n
gen double z = mod(_n, 2)
gen double offlong = 0.25 * _n
gen double y = 2*x + 1 + z
gen double y0 = 2*x + 1
gen double x2 = 2*x
gen double fw3 = 3

program define gauss_lf
    args lnf xb
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', 1)
end

program define gauss_lf_sort
    args lnf xb
    sort z x
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', 1)
end

program define gauss_lf0
    args todo b lnf
    tempvar xb
    mleval `xb' = `b'
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', 1)
end

program define d2_noh
    args todo b lnf g H
    tempvar xb
    mleval `xb' = `b'
    mlsum `lnf' = lnnormalden($ML_y1, `xb', 1)
    if `todo' == 0 exit
    tempvar d1
    quietly gen double `d1' = $ML_y1 - `xb'
    mlvecsum `lnf' `g' = `d1', eq(1)
end

* (a) estimates store / restore with different parameter counts + predict
quietly ml model lf gauss_lf (y = x), maximize
estimates store m1
quietly ml model lf gauss_lf (y = x z), maximize
estimates restore m1
predict double p_restored
scalar p_restored_1 = p_restored[1]
scalar p_restored_exp = _b[x]*x[1] + _b[_cons]

* (b) ml score after e(b) replaced by regress fails cleanly (no panic)
quietly regress y x
capture ml score s_after_reg
scalar rc_score_after_reg = _rc

* (c) score() must not overwrite existing variable x
capture ml model lf gauss_lf (y0 = x), maximize score(x)
scalar rc_score_overwrite = _rc
scalar x_1_preserved = x[1]

* (d) dataset shrink + gsort before maximize and before score + evaluator internal sort
quietly ml model lf gauss_lf (y = x)
preserve
drop in 6/10
quietly ml maximize
scalar shrunk_N = e(N)
restore

quietly ml model lf gauss_lf (y = x), maximize
scalar ref_bx = _b[x]
predict double sc_ref, scores
scalar sc_ref_1 = sc_ref[1]
scalar sc_ref_10 = sc_ref[10]

preserve
keep in 1/5
predict double sc_keep, scores
scalar sc_keep_1 = sc_keep[1]
restore

preserve
gsort -x
predict double sc_sorted, scores
scalar sc_sorted_1 = sc_sorted[1]
restore

preserve
quietly ml model lf gauss_lf (y = x)
gsort -x
quietly ml maximize
scalar post_sort_bx = _b[x]
restore

preserve
quietly ml model lf gauss_lf_sort (y = x), maximize
scalar eval_sort_bx = _b[x]
restore

* (e) lf0 frequency-weighted OPG matches lf; lf0 nocons scores match lf
quietly ml model lf gauss_lf (y = x) [fw=fw3], vce(opg) maximize
matrix V_lf_fw = e(V)
scalar v_lf_fw_11 = V_lf_fw[1,1]
quietly ml model lf0 gauss_lf0 (y = x) [fw=fw3], vce(opg) maximize
matrix V_lf0_fw = e(V)
scalar v_lf0_fw_11 = V_lf0_fw[1,1]

quietly ml model lf gauss_lf (y = x, nocons), maximize
predict double sc_lf_nc, scores
scalar sc_lf_nc_2 = sc_lf_nc[2]
quietly ml model lf0 gauss_lf0 (y = x, nocons), maximize
predict double sc_lf0_nc, scores
scalar sc_lf0_nc_2 = sc_lf0_nc[2]

* (f) ml check catches omitted Hessian in d2
quietly ml model d2 d2_noh (y = x)
capture ml check
scalar rc_check_noh = _rc

* (g) iterate(0) leaves coefficients untouched even with huge nrtol
quietly ml model lf gauss_lf (y = x), init(0 0, copy) iterate(0) nrtol(10000) maximize
scalar iter0_bx = _b[x]
scalar iter0_ic = e(ic)

* (h) abbreviated offset works in predict
quietly ml model lf gauss_lf (y = x, offset(off)), maximize
predict double p_off
scalar p_off_1 = p_off[1]
scalar p_off_exp = _b[x]*x[1] + _b[_cons] + offlong[1]

* (i) collinear regressor omitted
quietly ml model lf gauss_lf (y0 = x x2), maximize
scalar coll_bx = _b[x]
scalar coll_bx2 = _b[o.x2]
scalar coll_rank = e(rank)

* (j) failed ml model clears prior model; nonexistent evaluator returns r(199)
quietly ml model lf gauss_lf (y = x)
capture ml model lf gauss_lf (y = x) if x > 100
scalar rc_empty_model = _rc
capture ml maximize
scalar rc_after_failed = _rc
capture ml model lf nosuchprog_xyz (y = x)
scalar rc_nosuch = _rc

* (k) mlmatbysum 2-var, 3-var, and weighted exact Stata 19.5 values
clear
set obs 4
gen id = cond(_n <= 2, 1, 2)
gen double a = 1
gen double b = 2
gen double c3 = 3
gen double w = cond(id == 1, 2, 3)
gen double y = _n
program define mbs_eval
    args todo b lnf g H
    tempname m2 m3
    mlmatbysum `lnf' `m2' a b, by(id) eq(1)
    mlmatbysum `lnf' `m3' a b c3, by(id) eq(1)
    scalar g_m2 = `m2'[1,1]
    scalar g_m3 = `m3'[1,1]
    tempvar xb
    mleval `xb' = `b'
    mlsum `lnf' = -(`xb' - 1)^2
end
quietly ml model d0 mbs_eval (y=)
quietly ml report
scalar mbs_unw_2 = g_m2
scalar mbs_unw_3 = g_m3
quietly ml model d0 mbs_eval (y=) [fw=w]
quietly ml report
scalar mbs_fw_2 = g_m2
scalar mbs_fw_3 = g_m3

* (l) Mata optimize cluster validation
mata:
void mygf2(todo, p, v, g, H) {
    external yv
    v = -0.5 * (yv :- p[1]):^2
    if (todo >= 1) g = (yv :- p[1])
    if (todo >= 2) H = J(1, 1, -rows(yv))
}
yv = (1 \ 2 \ 3 \ 4)
S_miss = optimize_init()
optimize_init_evaluator(S_miss, &mygf2())
optimize_init_evaluatortype(S_miss, "gf2")
optimize_init_params(S_miss, 0)
optimize_init_cluster(S_miss, (1 \ 1 \ . \ 2))
(void) _optimize(S_miss)
st_numscalar("mata_cl_miss_v", optimize_result_V_robust(S_miss)[1,1])

S_bad = optimize_init()
optimize_init_evaluator(S_bad, &mygf2())
optimize_init_evaluatortype(S_bad, "gf2")
optimize_init_params(S_bad, 0)
optimize_init_cluster(S_bad, (1 \ 2))
(void) _optimize(S_bad)
end
capture mata: V_bad = optimize_result_V_robust(S_bad)
scalar rc_mata_cl_bad = _rc
"#,
        )
        .unwrap();

    assert!(
        (sc(&session, "p_restored_1").unwrap() - sc(&session, "p_restored_exp").unwrap()).abs()
            < 1e-10
    );
    assert_eq!(sc(&session, "rc_score_after_reg"), Some(301.0));
    assert_eq!(sc(&session, "rc_score_overwrite"), Some(110.0));
    assert_eq!(sc(&session, "x_1_preserved"), Some(1.0));
    assert_eq!(sc(&session, "shrunk_N"), Some(5.0));
    assert!((sc(&session, "sc_keep_1").unwrap() - sc(&session, "sc_ref_1").unwrap()).abs() < 1e-8);
    assert!(
        (sc(&session, "sc_sorted_1").unwrap() - sc(&session, "sc_ref_10").unwrap()).abs() < 1e-8
    );
    assert!((sc(&session, "post_sort_bx").unwrap() - sc(&session, "ref_bx").unwrap()).abs() < 1e-6);
    assert!((sc(&session, "eval_sort_bx").unwrap() - sc(&session, "ref_bx").unwrap()).abs() < 1e-6);
    assert!(
        (sc(&session, "v_lf0_fw_11").unwrap() - sc(&session, "v_lf_fw_11").unwrap()).abs() < 1e-7
    );
    assert!(
        (sc(&session, "sc_lf0_nc_2").unwrap() - sc(&session, "sc_lf_nc_2").unwrap()).abs() < 1e-7
    );
    assert_eq!(sc(&session, "rc_check_noh"), Some(111.0));
    assert_eq!(sc(&session, "iter0_bx"), Some(0.0));
    assert_eq!(sc(&session, "iter0_ic"), Some(0.0));
    assert!((sc(&session, "p_off_1").unwrap() - sc(&session, "p_off_exp").unwrap()).abs() < 1e-10);
    assert!((sc(&session, "coll_bx").unwrap() - 2.0).abs() < 1e-6);
    assert_eq!(sc(&session, "coll_bx2"), Some(0.0));
    assert_eq!(sc(&session, "coll_rank"), Some(2.0));
    assert_eq!(sc(&session, "rc_empty_model"), Some(2000.0));
    assert_eq!(sc(&session, "rc_after_failed"), Some(198.0));
    assert_eq!(sc(&session, "rc_nosuch"), Some(199.0));
    assert!((sc(&session, "mbs_unw_2").unwrap() - 64.0).abs() < 1e-10);
    assert!((sc(&session, "mbs_unw_3").unwrap() - 96.0).abs() < 1e-10);
    assert!((sc(&session, "mbs_fw_2").unwrap() - 160.0).abs() < 1e-10);
    assert!((sc(&session, "mbs_fw_3").unwrap() - 240.0).abs() < 1e-10);
    assert!((sc(&session, "mata_cl_miss_v").unwrap() - 0.609375).abs() < 1e-10);
    assert_eq!(sc(&session, "rc_mata_cl_bad"), Some(3498.0));

    // 2. Rolling hardening: stripe alignment on omitted factor levels, dataset restoration on
    //    error, invalid reject() -> r(198), and clearing active estimation.
    session
        .run_script(
            r#"
clear
set obs 12
gen t = _n
gen g = ceil(_n / 4)
gen y = 10 * g
tsset t
rolling _b, window(8) clear: regress y i.g
scalar r1_b3g = _b_3_g[1]
scalar r1_bcons = _b_cons[1]

clear
set obs 10
gen t = _n
gen y = _n
tsset t
capture rolling start=r(mean), window(3) saving(r_fail, replace): summarize t
scalar rc_roll_dup = _rc
scalar n_after_fail = _N

capture rolling m=r(mean), window(3) reject(badname>1) clear: summarize y
scalar rc_roll_badrej = _rc
scalar n_after_badrej = _N
"#,
        )
        .unwrap();
    assert!(sc(&session, "r1_b3g").is_none());
    assert!((sc(&session, "r1_bcons").unwrap() - 10.0).abs() < 1e-6);
    assert_eq!(sc(&session, "rc_roll_dup"), Some(110.0));
    assert_eq!(sc(&session, "n_after_fail"), Some(10.0));
    assert_eq!(sc(&session, "rc_roll_badrej"), Some(198.0));
    assert_eq!(sc(&session, "n_after_badrej"), Some(10.0));

    // 3. GIS hardening: dotted shapefile stems, identical db/coord rejection, spmap custom breaks
    //    out-of-range -> No data, attribute-free empty selection, and confined spmap select().
    let (shp2, dbf2) = make_test_polygon_shapefile();
    // Write a distinct 1-record pair under `counties` and the 2-record pair under `counties.2024`
    // (VAL values in make_test_polygon_shapefile are 10.5 and 25.0 — wait: use custom breaks 0 5 10
    // so both 10.5 and 25.0 are strictly > 10 and must land in No data!).
    fs::write(tmp.path().join("counties.shp"), &shp2[..100]).unwrap();
    fs::write(tmp.path().join("counties.dbf"), &dbf2[..33]).unwrap();
    fs::write(tmp.path().join("counties.2024.shp"), &shp2).unwrap();
    fs::write(tmp.path().join("counties.2024.dbf"), &dbf2).unwrap();
    session
        .run_script(
            r#"
clear
spshape2dta "counties.2024.shp", saving("out.2024") replace
use "out.2024.dta", clear
scalar n_dotted = _N
capture shp2dta using "counties.2024.shp", database(both) coordinates(both.dta) genid(id) replace
scalar rc_same_out = _rc

* Custom breaks clbreaks(0 1 2): values > 2 must go to No data, NOT (1, 2]
spmap SCORE using "out.2024_shp.dta", id(_ID) clmethod(custom) clbreaks(0 1 2)
"#,
        )
        .unwrap();
    assert_eq!(sc(&session, "n_dotted"), Some(3.0));
    assert_eq!(sc(&session, "rc_same_out"), Some(198.0));
    assert!(tmp.path().join("out.2024.dta").exists());
    assert!(tmp.path().join("out.2024_shp.dta").exists());
    assert!(!tmp.path().join("out.dta").exists());
    let map_svg = session.latest_plot().unwrap().svg.as_deref().unwrap();
    assert!(map_svg.contains("No data"));
    assert!(!map_svg.contains("(1, 2]"));

    // Attribute-free `spmap using ... if 0` must draw 0 polygon fills.
    session
        .run_script(r#"spmap using "out.2024_shp.dta" if 0, id(_ID)"#)
        .unwrap();
    let empty_svg = session.latest_plot().unwrap().svg.as_deref().unwrap();
    assert!(!empty_svg.contains("class=\"rs-area-fill\""));

    // Workspace-confined `spmap ... select(keep if fileexists("/etc/passwd"))` must NOT leak host fs.
    session
        .run_script(
            r#"
clear
set obs 2
gen double _CX = _n
gen double _CY = _n
save pts.dta, replace
"#,
        )
        .unwrap();
    let mut confined = StataSession::new(tmp.path().to_path_buf());
    confined.set_workspace_policy(WorkspaceRootPolicy::confined(tmp.path()).unwrap());
    confined
        .run_script(
            r#"
use "out.2024.dta", clear
spmap SCORE using "out.2024_shp.dta", id(_ID) point(data(pts) xcoord(_CX) ycoord(_CY) select(keep if fileexists("/etc/passwd")))
"#,
        )
        .unwrap();
    let conf_svg = confined.latest_plot().unwrap().svg.as_deref().unwrap();
    assert!(
        !conf_svg.contains("rs-scatter"),
        "confined spmap select() must not probe /etc/passwd"
    );

    // 4. gr_edit composite preservation + title replacement + strict hex color validation.
    session
        .run_script(
            r#"
clear
set obs 5
gen x = _n
gen y = x * 2
twoway scatter y x, name(ga, replace)
gr_edit .plotregion1.AddTextBox added_text editor 4 2
gr_edit .plotregion1.added_text[1].text = {}
gr_edit .plotregion1.added_text[1].text.Arrpush "CHILD_NOTE"
twoway scatter y x, name(gb, replace)
graph combine ga gb, title("OLD_COMP_TITLE") name(gc, replace)
gr_edit .title.text = {"NEW_COMP_TITLE"}
gr_edit .plotregion1.AddTextBox added_text editor 50 50
gr_edit .plotregion1.added_text[1].text = {}
gr_edit .plotregion1.added_text[1].text.Arrpush "COMP_NOTE"
twoway area y x, fcolor(#<a>) name(gbad, replace)
"#,
        )
        .unwrap();
    let comp_svg = session
        .plots()
        .iter()
        .rfind(|p| p.name.as_deref() == Some("gc"))
        .unwrap()
        .svg
        .as_deref()
        .unwrap();
    assert!(comp_svg.contains(">CHILD_NOTE<"));
    assert!(comp_svg.contains(">COMP_NOTE<"));
    assert!(comp_svg.contains(">NEW_COMP_TITLE<"));
    assert!(!comp_svg.contains(">OLD_COMP_TITLE<"));
    let bad_svg = session
        .plots()
        .iter()
        .rfind(|p| p.name.as_deref() == Some("gbad"))
        .unwrap()
        .svg
        .as_deref()
        .unwrap();
    assert!(!bad_svg.contains("#<a>"));

    // 5. ineqdeco weighted percentiles scale invariance + fweight validation + large-weight Gini.
    session
        .run_script(
            r#"
clear
set obs 10
gen double y = _n
gen double w1 = 1
gen double w01 = 0.1
gen double wfrac = 1.5
gen double whuge = 1e301
ineqdeco y [aw=w1]
scalar med_w1 = r(p50)
ineqdeco y [aw=w01]
scalar med_w01 = r(p50)
capture ineqdeco y [fw=wfrac]
scalar rc_fw_frac = _rc
ineqdeco y [aw=whuge]
scalar gini_huge = r(gini)
"#,
        )
        .unwrap();
    assert!((sc(&session, "med_w1").unwrap() - 5.5).abs() < 1e-10);
    assert!((sc(&session, "med_w01").unwrap() - 5.5).abs() < 1e-10);
    assert_eq!(sc(&session, "rc_fw_frac"), Some(401.0));
    assert!(sc(&session, "gini_huge").unwrap() > 0.25);

    // 6. PCA predict respects rotation (and norotated returns unrotated).
    session
        .run_script(
            r#"
clear
set seed 7
set obs 40
gen double x1 = rnormal()
gen double x2 = 0.7 * x1 + rnormal()
gen double x3 = rnormal()
gen double x4 = 0.6 * x3 + rnormal()
pca x1 x2 x3 x4, comp(2)
predict double pu1 pu2
rotate, varimax
predict double pr1 pr2
predict double pn1 pn2, norotated
scalar pca_rot_diff = abs(pu1[1] - pr1[1])
scalar pca_norot_diff = abs(pu1[1] - pn1[1])
"#,
        )
        .unwrap();
    assert!(sc(&session, "pca_rot_diff").unwrap() > 1e-3);
    assert!(sc(&session, "pca_norot_diff").unwrap() < 1e-10);
}

#[test]
fn phase2_round2_p1_regressions() {
    use tempfile::tempdir;
    let tmp = tempdir().unwrap();
    let mut session = StataSession::new(tmp.path().to_path_buf());

    // 1. PCA partial rotation (`comp(3)` -> `rotate, comp(2)` -> `predict pr*`) never panics,
    //    AND PCA varimax/promax rotated component order + oblique scoring matches Stata 19.5.
    session
        .run_script(
            r#"
clear
set seed 7
set obs 40
gen double x1 = rnormal()
gen double x2 = 0.7 * x1 + rnormal()
gen double x3 = rnormal()
gen double x4 = 0.6 * x3 + rnormal()
pca x1 x2 x3 x4, comp(3)
rotate, varimax comp(2)
predict double pr*
confirm variable pr1 pr2 pr3
predict double pn*, norotated
generate double third = abs(pr3 - pn3)
summarize third
scalar third_moved = r(max)

pca x1 x2 x3 x4, comp(2)
predict double pu1 double pu2
rotate, varimax
matrix EV_V = e(r_Ev)
scalar ev_v1 = EV_V[1,1]
scalar ev_v2 = EV_V[1,2]
predict double pv1 double pv2
rotate, promax
matrix EV_P = e(r_Ev)
scalar ev_p1 = EV_P[1,1]
scalar ev_p2 = EV_P[1,2]
predict double pp1 double pp2
mata:
U = st_data(., ("pu1", "pu2"))
T = st_matrix("e(r_T)")
S = U * luinv(T')
st_numscalar("oblique_diff", max(abs(S - st_data(., ("pp1", "pp2")))))
end
"#,
        )
        .unwrap();
    // The component that is not rotated keeps its scores, as in Stata.
    assert_eq!(sc(&session, "third_moved"), Some(0.0));
    assert!(sc(&session, "ev_v1").unwrap() > sc(&session, "ev_v2").unwrap());
    assert!(sc(&session, "ev_p1").unwrap() > sc(&session, "ev_p2").unwrap());
    let od = sc(&session, "oblique_diff");
    assert!(od.is_some_and(|v| v < 1e-10), "oblique_diff={od:?}");

    // 2. ML:
    //    (a) Evaluator sort keeps `e(sample)` synced with moved rows
    //    (b) `ml model ... in 1/8` -> `gsort -x` tracks original 8 observations
    //    (c) `lf` vs `lf0` weighted OPG agree under `aw` and `iw`
    //    (d) `lf0` scalar `/lnsigma` free-parameter scores match `lf`
    //    (e) What `ml model` omits stays omitted after `replace`, as in Stata
    //    (f) `bootstrap _b: ml ...` preserves `ml_model` for `predict` and `ml score`
    //    (g) `estimates save` / `estimates use` preserves `ml_model` for `predict`
    session
        .run_script(
            r#"
clear
set obs 10
gen double x = _n
gen double z = mod(_n, 2)
gen double y = 2*x + 1 + z
gen double aw = 0.5 + 0.1 * _n

program define gauss_lf_r2
    args lnf xb
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', 1)
end

program define gauss_lf_sort_r2
    args lnf xb
    sort z x
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', 1)
end

program define norm_lf_r2
    args lnf xb lns
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', exp(`lns'))
end

program define norm_lf0_r2
    args todo b lnf
    tempvar xb
    tempname lns
    mleval `xb' = `b', eq(1)
    mleval `lns' = `b', eq(2) scalar
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', exp(`lns'))
end

program define gauss_lf0_r2
    args todo b lnf
    tempvar xb
    mleval `xb' = `b'
    quietly replace `lnf' = lnnormalden($ML_y1, `xb', 1)
end

* (a) Sorting evaluator preserves exact e(sample) rows
preserve
quietly ml model lf gauss_lf_sort_r2 (y = x) if x <= 6, maximize
quietly count if e(sample) & x <= 6
scalar sort_esamp_ok = r(N)
quietly count if e(sample)
scalar sort_esamp_tot = r(N)
restore

* (b) `ml model ... in 1/8` -> `gsort -x` -> `ml maximize` fits the original 8 obs (x <= 8)
preserve
sort x
quietly ml model lf gauss_lf_r2 (y = x) in 1/8
quietly regress y x if x <= 8
scalar ref_in8_bx = _b[x]
gsort -x
quietly ml maximize
scalar sort_in8_bx = _b[x]
restore

* (c) `lf` vs `lf0` weighted OPG under aw and iw
quietly ml model lf gauss_lf_r2 (y = x) [aw=aw], vce(opg) maximize
matrix V_LF_AW = e(V)
scalar v_lf_aw = V_LF_AW[1,1]
quietly ml model lf0 gauss_lf0_r2 (y = x) [aw=aw], vce(opg) maximize
matrix V_LF0_AW = e(V)
scalar v_lf0_aw = V_LF0_AW[1,1]

quietly ml model lf gauss_lf_r2 (y = x) [iw=aw], vce(opg) maximize
matrix V_LF_IW = e(V)
scalar v_lf_iw = V_LF_IW[1,1]
quietly ml model lf0 gauss_lf0_r2 (y = x) [iw=aw], vce(opg) maximize
matrix V_LF0_IW = e(V)
scalar v_lf0_iw = V_LF0_IW[1,1]

* (d) `lf0` scalar `/lnsigma` scores match `lf`
quietly ml model lf norm_lf_r2 (y = x) /lnsigma, maximize
predict double sc_lf1 sc_lf2, scores
scalar lf_sc2_1 = sc_lf2[1]
quietly ml model lf0 norm_lf0_r2 (y = x) /lnsigma, maximize
predict double sc_lf01 sc_lf02, scores
scalar lf0_sc2_1 = sc_lf02[1]

* (e) What `ml model` omits stays omitted after `replace`, as in Stata
preserve
gen double zz = 2 * x
quietly ml model lf gauss_lf_r2 (y = x zz)
replace zz = z
quietly ml maximize
scalar live_coll_bzz = _b[zz]
restore

* (f) `bootstrap _b: ml ...` preserves ml_model for `predict` and `ml score`
set seed 42
quietly bootstrap _b, reps(4): ml model lf gauss_lf_r2 (y = x), maximize
predict double p_boot
scalar p_boot_1 = p_boot[1]
ml score double sc_boot
scalar sc_boot_1 = sc_boot[1]

* (g) `estimates save` / `estimates use` preserves ml_model for `predict`
quietly ml model lf gauss_lf_r2 (y = x), maximize
estimates save "ml_saved.ster", replace
estimates clear
estimates use "ml_saved.ster"
predict double p_used
scalar p_used_1 = p_used[1]
scalar p_used_exp = _b[x]*x[1] + _b[_cons]

* (h) Failed `rolling` restores prior active estimation results too
clear
set obs 10
gen t = _n
gen double y = 2 * t + 1
tsset t
quietly regress y t
scalar prev_N = e(N)
capture rolling start=_b[t], window(4) clear: regress y t
scalar rc_roll_fail = _rc
scalar restored_N = e(N)
scalar restored_obs = _N
"#,
        )
        .unwrap();

    assert_eq!(sc(&session, "sort_esamp_ok"), Some(6.0));
    assert_eq!(sc(&session, "sort_esamp_tot"), Some(6.0));
    assert!(
        (sc(&session, "sort_in8_bx").unwrap() - sc(&session, "ref_in8_bx").unwrap()).abs() < 1e-6
    );
    assert!((sc(&session, "v_lf_aw").unwrap() - sc(&session, "v_lf0_aw").unwrap()).abs() < 1e-7);
    assert!((sc(&session, "v_lf_iw").unwrap() - sc(&session, "v_lf0_iw").unwrap()).abs() < 1e-7);
    assert!(sc(&session, "lf0_sc2_1").unwrap().abs() > 1e-3);
    assert!((sc(&session, "lf0_sc2_1").unwrap() - sc(&session, "lf_sc2_1").unwrap()).abs() < 1e-5);
    assert_eq!(sc(&session, "live_coll_bzz"), Some(0.0));
    assert!(sc(&session, "p_boot_1").unwrap().is_finite());
    assert!(sc(&session, "sc_boot_1").unwrap().is_finite());
    assert!(
        (sc(&session, "p_used_1").unwrap() - sc(&session, "p_used_exp").unwrap()).abs() < 1e-10
    );
    assert_eq!(sc(&session, "rc_roll_fail"), Some(110.0));
    assert_eq!(sc(&session, "restored_N"), Some(10.0));
    assert_eq!(sc(&session, "restored_obs"), Some(10.0));

    // 3. GIS equivalent path collision detection (`out` vs `sub/../out.dta`)
    fs::create_dir_all(tmp.path().join("sub")).unwrap();
    let (shp, dbf) = make_test_polygon_shapefile();
    fs::write(tmp.path().join("geo.shp"), &shp).unwrap();
    fs::write(tmp.path().join("geo.dbf"), &dbf).unwrap();
    session
        .run_script(
            r#"
capture shp2dta using geo.shp, database(out) coordinates("sub/../out.dta") genid(id) replace
scalar rc_alias_collide = _rc
"#,
        )
        .unwrap();
    assert_eq!(sc(&session, "rc_alias_collide"), Some(198.0));
}
