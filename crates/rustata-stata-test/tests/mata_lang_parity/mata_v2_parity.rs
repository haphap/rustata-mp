//! Mata VM v2 core: differential coverage against StataNow/SE 19.5:
//!
//! 1. parser and lvalues: omitted subscripts, subscripted call results, chained and indexed
//!    lvalues, `(a = b()).M`, `(void)`, `::f()`, member increments;
//! 2. the class runtime: access control, statics, virtual dispatch, `extends`, `super`,
//!    `this`, constructors, pointers to class instances with `->` write-through, members
//!    passed by reference, class matrices, and nested instances;
//! 3. nonsymmetric eigensystems (`eigensystem()`, `lefteigensystem()`, `eigenvalues()` and
//!    the `_` forms), polynomials, `matpowersym()`, and triangular solves;
//! 4. the Nelder-Mead `optimize()` subset;
//! 5. the noncentral F family, `panelsum()`, logical reductions, `minindex()`/`maxindex()`,
//!    `sizeof()`/`isfleeting()`, and associative-array iteration;
//! 6. random-number helpers (`jumble()`, `unorder()`, `runiformint()`, `rdiscrete()`,
//!    `rbinomial()`, `rseed()` state round trip);
//! 7. `regexm()`/`ustrregex*()` and the `tokenget()` family;
//! 8. file I/O, timers, and dataset mutation (`st_dropvar()`, `st_dropobsif()`, ...).
//!
//! Every script is a black-box probe that observes only scalars, matrices, and return
//! codes; no StataCorp source is read or embedded.

use std::sync::{Mutex, MutexGuard};

use rustata_stata_test::{DiffCase, GoldenStore, live_engine_lock, run_case_from_env, scalar_key};

/// Serializes the runs of a live Stata in this module.
static ENGINE_LOCK: Mutex<()> = Mutex::new(());

fn engine_lock() -> Option<MutexGuard<'static, ()>> {
    live_engine_lock(&ENGINE_LOCK)
}

fn run(case: &DiffCase) {
    run_case_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed for {}: {e:?}", case.case_id));
}

fn scalars(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| scalar_key::scalar(n)).collect()
}

fn matrices(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_string()).collect()
}

// =============================================================================================
// 1. Parser and lvalues
// =============================================================================================

#[test]
fn mata_v2_parser_and_lvalues() {
    let _guard = engine_lock();
    let script = r##"
clear all
mata:
struct pv_S {
    real scalar n, m
    real matrix M
}
struct pv_S scalar pv_make()
{
    struct pv_S scalar s
    s.n = 4
    return(s)
}
real matrix pv_grid() return((1, 2, 3 \ 4, 5, 6))
real scalar pv_add(a, b) return(a + b)
void pv_bump(x) x = x + 1
class pv_G {
    public:
    real scalar f()
}
real scalar pv_G::f() return(::pv_add(2, 3))
real scalar pv_global()
{
    class pv_G scalar g
    return(g.f())
}
real scalar pv_lvalues()
{
    struct pv_S scalar s, u
    struct pv_S rowvector arr
    real matrix X
    pointer(struct pv_S scalar) scalar p
    X = J(3, 3, 0)
    X[2, ] = (1, 2, 3)
    X[, 3] = (7 \ 8 \ 9)
    arr = pv_S(3)
    arr[2].M = (1, 2)
    p = &(arr[3])
    p->n = 6
    p->n++
    (s = pv_make()).M = (1, 1, 1)
    u = pv_make()
    u.n--
    pv_bump(u.n)
    pv_bump(arr[3].n)
    (void) pv_add(1, 2)
    return(sum(X) * 10000 + sum(arr[2].M) * 1000 + arr[3].n * 10 + cols(s.M) + u.n * 100)
}
end
mata: X = (1, 2, 3 \ 4, 5, 6 \ 7, 8, 9)
mata: st_matrix("pv_row", X[2, ])
mata: st_matrix("pv_col", X[, 3])
mata: st_matrix("pv_all", X[, ])
mata: st_matrix("pv_perm", X[(3 \ 1), ])
mata: st_matrix("pv_call", pv_grid()[, 2])
mata: st_numscalar("pv_callel", pv_grid()[2, 3])
mata: Y = X
mata: Y[2, ] = (0, 0, 0)
mata: st_matrix("pv_assign", Y)
mata: st_matrix("pv_emptysel", (rows(X[J(0, 1, .), ]), cols(X[J(0, 1, .), ])))
mata: st_numscalar("pv_lv", pv_lvalues())
mata: st_numscalar("pv_global", pv_global())
capture mata: (void) 3
scalar pv_rc_void = _rc
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_parser_lvalues", script)
        .require_scalars(scalars(&["pv_callel", "pv_lv", "pv_global", "pv_rc_void"]))
        .require_matrices(matrices(&[
            "pv_row",
            "pv_col",
            "pv_all",
            "pv_perm",
            "pv_call",
            "pv_assign",
            "pv_emptysel",
        ]));
    run(&case);
}

// =============================================================================================
// 2. Class runtime
// =============================================================================================

#[test]
fn mata_v2_class_runtime() {
    let _guard = engine_lock();
    let script = r##"
clear all
mata:
class cl_Base {
    public:
    real scalar x
    static real scalar count
    real matrix M
    string scalar s
    void new()
    virtual real scalar v()
    real scalar nv()
    real scalar callv()
    real scalar callnv()
    private:
    real scalar secret
}
void cl_Base::new()
{
    x = 10
    count = (count == . ? 1 : count + 1)
    secret = 7
}
real scalar cl_Base::v() return(1)
real scalar cl_Base::nv() return(100)
real scalar cl_Base::callv() return(v())
real scalar cl_Base::callnv() return(nv())
class cl_Child extends cl_Base {
    public:
    real scalar y
    void new()
    virtual real scalar v()
    real scalar nv()
    real scalar sup()
}
void cl_Child::new()
{
    y = x + 1
}
real scalar cl_Child::v() return(2)
real scalar cl_Child::nv() return(200)
real scalar cl_Child::sup() return(super.v() * 1000 + this.v())
struct cl_mat {
    real matrix M
}
class cl_Holder {
    public:
    pointer(class cl_Base scalar) scalar pb
    struct cl_mat rowvector arr
    real scalar k
    void fill()
}
void cl_Holder::fill()
{
    pointer(struct cl_mat scalar) scalar ps
    arr = cl_mat(3)
    arr[2].M = (1, 2)
    ps = &(arr[3])
    ps->M = (5, 6, 7)
    k = cols(arr[3].M)
}
class cl_Inner {
    public:
    real scalar v
    real scalar get()
    void bump()
}
real scalar cl_Inner::get() return(v)
void cl_Inner::bump() v = v + 1
class cl_Outer {
    public:
    class cl_Inner scalar in
    class cl_Inner rowvector ins
    real scalar k
    void work()
    real scalar total()
}
void cl_incr(x) x = x + 1
void cl_Outer::work()
{
    in.v = 5
    in.bump()
    ins = cl_Inner(2)
    ins[2].v = 7
    ins[2].bump()
    k = in.get() * 100 + ins[2].get()
    cl_incr(k)
}
real scalar cl_Outer::total() return(k)
real scalar cl_copy()
{
    class cl_Base scalar a, b
    a.x = 1
    b = a
    b.x = 99
    return(a.x)
}
real scalar cl_dispatch()
{
    class cl_Base scalar q
    q = cl_Child()
    return(q.nv() * 10 + q.v())
}
real scalar cl_child()
{
    class cl_Child scalar c
    return(c.y * 100000 + c.callv() * 10000 + c.callnv() * 10 + c.sup() + c.nv())
}
real scalar cl_types()
{
    class cl_Child scalar c
    struct cl_mat scalar s
    return((eltype(c) == "class") * 10000 + (orgtype(c) == "scalar") * 1000
        + (classname(c) == "cl_Child") * 100 + (eltype(s) == "struct") * 10
        + (structname(s) == "cl_mat"))
}
real scalar cl_holder()
{
    class cl_Holder scalar h
    h.fill()
    return(h.k * 100 + cols(h.arr[2].M) * 10 + cols(h.arr))
}
real scalar cl_pointer()
{
    class cl_Child scalar c
    pointer(class cl_Base scalar) scalar p
    p = &c
    p->x = 5
    (*p).x = (*p).x + 1
    return(c.x * 10 + p->v())
}
real scalar cl_outer()
{
    class cl_Outer scalar o
    o.work()
    o.in.bump()
    return(o.total() * 10 + o.in.get())
}
real scalar cl_static()
{
    class cl_Base scalar a, b
    return((a.count > 0) * 10 + (a.count == b.count))
}
real scalar cl_vector()
{
    class cl_Base rowvector z
    z = cl_Base(2)
    return(cols(z) * 100 + z[2].x)
}
end
mata: st_numscalar("cl_copy", cl_copy())
mata: st_numscalar("cl_dispatch", cl_dispatch())
mata: st_numscalar("cl_child", cl_child())
mata: st_numscalar("cl_types", cl_types())
mata: st_numscalar("cl_holder", cl_holder())
mata: st_numscalar("cl_pointer", cl_pointer())
mata: st_numscalar("cl_outer", cl_outer())
mata: st_numscalar("cl_vector", cl_vector())
mata: st_numscalar("cl_static", cl_static())
mata: c = cl_Child()
capture mata: st_numscalar("cl_secret", c.secret)
scalar cl_rc_private = _rc
capture mata: st_numscalar("cl_nofield", c.nosuch)
scalar cl_rc_nofield = _rc
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_class_runtime", script).require_scalars(scalars(&[
        "cl_copy",
        "cl_dispatch",
        "cl_child",
        "cl_types",
        "cl_holder",
        "cl_pointer",
        "cl_outer",
        "cl_vector",
        "cl_static",
        "cl_rc_private",
        "cl_rc_nofield",
    ]));
    run(&case);
}

// =============================================================================================
// 3. Eigensystems, polynomials, matrix powers, triangular solves
// =============================================================================================

#[test]
fn mata_v2_eigen_polynomials_solves() {
    let _guard = engine_lock();
    let script = r##"
clear all
mata:
A = (1, 2, 3 \ 4, 5, 6 \ 7, 8, 10)
X = .
L = .
rc = .
eigensystem(A, X, L)
st_matrix("ev_XR", Re(X))
st_matrix("ev_XI", Im(X))
st_matrix("ev_LR", Re(L))
st_matrix("ev_LI", Im(L))
eigensystem(A, X, L, rc)
st_matrix("ev_rcond_off", rc)
rc = 1
eigensystem(A, X, L, rc)
st_matrix("ev_rcond", rc)
lefteigensystem(A, X, L)
st_matrix("ev_lXR", Re(X))
st_matrix("ev_lL", Re(L))
st_matrix("ev_lcheck", Re(X * A - L :* X))
B = (0, -1 \ 1, 0)
eigensystem(B, X, L)
st_matrix("ev_bXR", Re(X))
st_matrix("ev_bXI", Im(X))
st_matrix("ev_bLI", Im(L))
D = (4, 1, 0 \ 2, 3, 1 \ 0, 1, 2)
eigensystem(D, X, L)
st_matrix("ev_dX", Re(X))
st_matrix("ev_dL", Re(eigenvalues(D)))
C = (2, 0, 0 \ 0, -5, 0 \ 0, 0, 1)
eigensystem(C, X, L)
st_matrix("ev_cX", Re(X))
st_matrix("ev_cL", Re(L))
R = (1, 2, 0 \ -2, 1, 0 \ 0, 0, 3)
eigensystem(R, X, L)
st_matrix("ev_rXR", Re(X))
st_matrix("ev_rXI", Im(X))
st_matrix("ev_rLR", Re(L))
st_matrix("ev_rLI", Im(L))
G = A
_eigensystem(G, X, L)
st_matrix("ev_uX", Re(X))
st_matrix("ev_uL", Re(L))
st_matrix("ev_uG", (rows(G), cols(G)))
G = A
_lefteigensystem(G, X, L)
st_matrix("ev_ulX", Re(X))
G = A
st_matrix("ev_uvals", Re(_eigenvalues(G)))
st_matrix("ev_uvG", (rows(G), cols(G)))
rc = 0
st_matrix("ev_nobal", Re(eigenvalues(A, rc, 1)))
st_matrix("ev_missing", Re(eigenvalues((1, . \ 0, 1))))
st_numscalar("ev_complex", iscomplex(L) * 10 + iscomplex(X))
st_matrix("pr_quad", Re(polyroots((6, -5, 1))))
st_matrix("pr_cubic", Re(polyroots((-6, 11, -6, 1))))
st_matrix("pr_imag", Im(polyroots((1, 0, 1))))
st_matrix("pr_mult", polymult((1, 1), (1, -1, 2)))
st_matrix("pr_add", polyadd((1, 2), (1, 2, 3)))
st_matrix("pr_d1", polyderiv((1, 2, 3, 4), 1))
st_matrix("pr_d2", polyderiv((1, 2, 3, 4), 2))
st_matrix("pr_d0", polyderiv((1, 2, 3, 4), 0))
st_matrix("pr_eval", polyeval((1, 2, 3), (0, 1, 2)))
st_matrix("pr_integ", polyinteg((1, 2, 3), 1))
S = (4, 1 \ 1, 3)
st_matrix("mp_half", matpowersym(S, .5))
st_matrix("mp_inv", matpowersym(S, -1))
st_matrix("mp_neg", matpowersym((1, 2 \ 2, 1), .5))
Lo = (2, 0, 0 \ 1, 3, 0 \ 4, 5, 6)
b = (1 \ 2 \ 3)
st_matrix("sl_x", solvelower(Lo, b))
st_matrix("su_x", solveupper(Lo', b))
rk = .
st_matrix("sl_sing", solvelower((2, 0, 0 \ 1, 0, 0 \ 4, 5, 6), b, rk))
st_numscalar("sl_rank", rk)
st_matrix("sl_multi", solvelower(Lo, (1, 2 \ 3, 4 \ 5, 6)))
st_matrix("sl_d", solvelower(Lo, b, rk, ., 1))
st_matrix("sl_tol", solvelower((1e-10, 0 \ 1, 1), (1 \ 1), rk, -1e-9))
st_numscalar("sl_tolrank", rk)
Bm = b
st_numscalar("sl_urank", _solveupper(Lo', Bm))
st_matrix("sl_ux", Bm)
end
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_eigen_poly_solve", script)
        .require_scalars(scalars(&[
            "ev_complex",
            "sl_rank",
            "sl_tolrank",
            "sl_urank",
        ]))
        .require_matrices(matrices(&[
            "ev_XR",
            "ev_XI",
            "ev_LR",
            "ev_LI",
            "ev_rcond_off",
            "ev_rcond",
            "ev_lXR",
            "ev_lL",
            "ev_lcheck",
            "ev_bXR",
            "ev_bXI",
            "ev_bLI",
            "ev_dX",
            "ev_dL",
            "ev_cX",
            "ev_cL",
            "ev_rXR",
            "ev_rXI",
            "ev_rLR",
            "ev_rLI",
            "ev_uX",
            "ev_uL",
            "ev_uG",
            "ev_ulX",
            "ev_uvals",
            "ev_uvG",
            "ev_nobal",
            "ev_missing",
            "pr_quad",
            "pr_cubic",
            "pr_imag",
            "pr_mult",
            "pr_add",
            "pr_d1",
            "pr_d2",
            "pr_d0",
            "pr_eval",
            "pr_integ",
            "mp_half",
            "mp_inv",
            "mp_neg",
            "sl_x",
            "su_x",
            "sl_sing",
            "sl_multi",
            "sl_d",
            "sl_tol",
            "sl_ux",
        ]));
    run(&case);
}

// =============================================================================================
// 4. Nelder-Mead optimize()
// =============================================================================================

#[test]
fn mata_v2_optimize_nelder_mead() {
    let _guard = engine_lock();
    let script = r##"
clear all
mata:
void nm_quad(todo, p, a, v, g, H)
{
    v = (p[1] - a)^2 + 2 * (p[2] + 1)^2 + 3
}
void nm_ros(todo, p, v, g, H)
{
    v = -(100 * (p[2] - p[1]^2)^2 + (1 - p[1])^2)
}
S = optimize_init()
optimize_init_evaluator(S, &nm_quad())
optimize_init_which(S, "min")
optimize_init_technique(S, "nm")
optimize_init_argument(S, 1, 5)
optimize_init_nmsimplexdeltas(S, (1, 1))
optimize_init_params(S, (0, 0))
optimize_init_conv_ptol(S, 1e-8)
optimize_init_conv_vtol(S, 1e-10)
optimize_init_tracelevel(S, "none")
p = optimize(S)
st_matrix("nm_q_p", p)
st_numscalar("nm_q_v", optimize_result_value(S))
st_numscalar("nm_q_it", optimize_result_iterations(S))
st_numscalar("nm_q_conv", optimize_result_converged(S))
st_numscalar("nm_q_ec", optimize_result_errorcode(S))
T = optimize_init()
optimize_init_evaluator(T, &nm_quad())
optimize_init_which(T, "min")
optimize_init_technique(T, "nm")
optimize_init_argument(T, 1, 5)
optimize_init_nmsimplexdeltas(T, (1, 1))
optimize_init_params(T, (0, 0))
optimize_init_tracelevel(T, "none")
nm_d_rc = _optimize(T)
st_numscalar("nm_d_it", optimize_result_iterations(T))
st_matrix("nm_d_p", optimize_result_params(T))
U = optimize_init()
optimize_init_evaluator(U, &nm_quad())
optimize_init_which(U, "min")
optimize_init_technique(U, "nm")
optimize_init_argument(U, 1, 5)
optimize_init_nmsimplexdeltas(U, (1, 1))
optimize_init_conv_maxiter(U, 5)
optimize_init_params(U, (0, 0))
optimize_init_tracelevel(U, "none")
st_numscalar("nm_m_rc", _optimize(U))
st_matrix("nm_m_p", optimize_result_params(U))
st_numscalar("nm_m_v", optimize_result_value(U))
st_numscalar("nm_m_it", optimize_result_iterations(U))
st_numscalar("nm_m_conv", optimize_result_converged(U))
R = optimize_init()
optimize_init_evaluator(R, &nm_ros())
optimize_init_technique(R, "nm")
optimize_init_nmsimplexdeltas(R, (.1, .1))
optimize_init_params(R, (-1.2, 1))
optimize_init_tracelevel(R, "none")
st_matrix("nm_r_p", optimize(R))
st_numscalar("nm_r_it", optimize_result_iterations(R))
st_numscalar("nm_r_which", optimize_init_which(R) == "max")
st_numscalar("nm_maxiter", optimize_init_conv_maxiter(optimize_init()))
end
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_optimize_nm", script)
        .require_scalars(scalars(&[
            "nm_q_v",
            "nm_q_it",
            "nm_q_conv",
            "nm_q_ec",
            "nm_d_it",
            "nm_m_rc",
            "nm_m_v",
            "nm_m_it",
            "nm_m_conv",
            "nm_r_it",
            "nm_r_which",
            "nm_maxiter",
        ]))
        .require_matrices(matrices(&["nm_q_p", "nm_d_p", "nm_m_p", "nm_r_p"]));
    run(&case);
}

/// One simplex delta counts for every parameter, and so does any count of equal ones. Each other wrong
/// setting has its own error, and the parameters go back to the starting values.
#[test]
fn mata_v2_simplex_deltas() {
    let _guard = engine_lock();
    let show = r##"
clear all
set linesize 80
mata:
void one(todo, p, v, g, H) v = -(p[1] - 1.5)^2
void two(todo, p, v, g, H) v = -(p[1] - 1.5)^2 - 2 * (p[2] + 1.5)^2 - .5 * p[1] * p[2]
void three(todo, p, v, g, H) v = -(p[1] - 1)^2 - (p[2] + 2)^2 - 3 * (p[3] - p[1])^2
void none(todo, p, v, g, H) v = .
void steps(todo, p, v, g, H) v = -abs(p[1] - .37) - .1 * floor(8 * p[1] + p[2]) / 8 - round(p[2]^2, .1)
void edge(todo, p, v, g, H) v = (p[1] > .55 ? . : p[1]^2)
void line(string scalar name, real matrix m)
{
    real scalar j
    printf("%s", name)
    for (j = 1; j <= cols(m); j++) printf(" %10.0g", m[1, j])
    printf("\n")
}
void outcome(transmorphic S, real scalar rc)
{
    printf("error %g, r(%g), %g iterations, converged %g\n", rc, optimize_result_returncode(S), optimize_result_iterations(S), optimize_result_converged(S))
    if (rc) printf("%s\n", substr(optimize_result_errortext(S), 1, 60))
    line("value", optimize_result_value(S))
    line("at", optimize_result_params(S))
    line("deltas", optimize_init_nmsimplexdeltas(S))
}
transmorphic problem(pointer scalar f, real rowvector start, real rowvector deltas)
{
    transmorphic S
    S = optimize_init()
    optimize_init_evaluator(S, f)
    optimize_init_technique(S, "nm")
    optimize_init_tracelevel(S, "none")
    if (cols(deltas)) optimize_init_nmsimplexdeltas(S, deltas)
    optimize_init_params(S, start)
    return(S)
}
void solve(string scalar name, pointer scalar f, real rowvector start, real rowvector deltas)
{
    transmorphic S
    printf("\n%s\n", name)
    S = problem(f, start, deltas)
    outcome(S, _optimize(S))
}
void again()
{
    transmorphic S
    real scalar i
    real rowvector ptol, delta
    S = problem(&two(), (0, 0), .1)
    printf("\nseveral runs\n")
    outcome(S, _optimize(S))
    optimize_init_nmsimplexdeltas(S, .5)
    outcome(S, _optimize(S))
    optimize_init_nmsimplexdeltas(S, 0)
    outcome(S, _optimize(S))
    optimize_init_nmsimplexdeltas(S, (.1, .2, .3))
    outcome(S, _optimize(S))
    optimize_init_nmsimplexdeltas(S, (.1, .2))
    outcome(S, _optimize(S))
    printf("\nwider limits for a run that goes on\n")
    S = problem(&two(), (0, 0), (.1, .2))
    optimize_init_conv_maxiter(S, 3)
    optimize_init_conv_warning(S, "off")
    outcome(S, _optimize(S))
    optimize_init_conv_ptol(S, .5)
    outcome(S, _optimize_evaluate(S))
    outcome(S, _optimize(S))
    optimize_init_nmsimplexdeltas(S, (.1, .2))
    outcome(S, _optimize(S))
    printf("\nonly evaluated\n")
    S = problem(&two(), (0, 0), (.1, .1, .1))
    outcome(S, _optimize_evaluate(S))
    S = problem(&two(), (0, 0), 0)
    outcome(S, _optimize_evaluate(S))
    S = problem(&two(), (0, 0), J(1, 0, .))
    outcome(S, _optimize_evaluate(S))
    optimize_init_verbose(S, 0)
    outcome(S, _optimize(S))
    printf("\nthe limit follows ptol\n")
    ptol = (.01, .01, .3, .3, .3, 1e-8, 1e-8, 0)
    delta = (.1, .0999, 3, -3, .5, 1e-7, 1e-9, 1e-12)
    for (i = 1; i <= cols(ptol); i++) {
        S = problem(&two(), (0, 0), delta[i])
        optimize_init_conv_ptol(S, ptol[i])
        outcome(S, _optimize(S))
    }
}
void set(real matrix deltas)
{
    transmorphic S
    S = problem(&two(), (0, 0), J(1, 0, .))
    optimize_init_nmsimplexdeltas(S, deltas)
}
real rowvector run(real matrix deltas)
{
    transmorphic S
    S = problem(&two(), (0, 0), deltas)
    return(optimize(S))
}
end
program try
    capture mata: `0'
    display `"`0' r("' _rc ")"
end
program show
    mata: solve("one parameter, one delta", &one(), 0, .1)
    mata: solve("one parameter, two equal deltas", &one(), 0, (1, 1))
    foreach d in ".1" "1" "-.1" "1e-5" "5" "(.1, .1)" "(.1, .1, .1)" "(.1, .2)" "(.1, .2, .3)" "0" "1e-9" "(0, .1)" "(0, .1, .2, .3)" "J(1, 0, .)" {
        mata: solve("two parameters, `d'", &two(), (0, 0), `d')
    }
    mata: solve("three parameters, one delta", &three(), (0, 0, 0), .5)
    mata: solve("three parameters, two deltas", &three(), (0, 0, 0), (.1, .2))
    mata: solve("missing values", &none(), (0, 0), .1)
    foreach d in .1 .01 -.3 1 {
        mata: solve("function with steps, `d'", &steps(), (0, .5), `d')
        mata: solve("missing values on the way, `d'", &edge(), 0, `d')
    }
    mata: solve("missing values in the first step", &edge(), .5, -.3)
    mata: again()
    foreach d in "." "(.1, .)" ".a" "(.1 \ .1)" "J(0, 0, .)" "J(2, 2, .1)" "J(1, 0, .)" "0" {
        try set(`d')
    }
    foreach d in ".1" "0" "(.1, .2, .3)" "J(1, 0, .)" {
        try run(`d')
    }
end
"##;
    let case = DiffCase::new("mata_v2_simplex_deltas", "run show.do\nshow\n* @OBSERVE\n")
        .with_input_file("show.do", show.as_bytes().to_vec())
        .compare_stdout(true);
    run(&case);
}

// =============================================================================================
// 5. Distributions, panels, reductions, indices, introspection, asarray iteration
// =============================================================================================

#[test]
fn mata_v2_functions() {
    let _guard = engine_lock();
    let script = r##"
clear all
mata:
st_matrix("nf_inv", (invnFtail(3, 20, 2, .05), invnFtail(5, 7, .5, .9), invnFtail(2, 100, 10, .001), invnFtail(3, 20, 0, .05), invnFtail(10, 3, 50, .5)))
st_matrix("nf_tail", (nFtail(3, 20, 2, 4.5), nFtail(1, 1, 30, .5), nFtail(3, 20, 2, (1, 2, 3))))
st_numscalar("nf_cdf", nF(3, 20, 2, 4.5))
st_numscalar("nf_den", nFden(3, 20, 2, 1.5))
info = (1, 2 \ 3, 5)
X = (1, 10 \ 2, 20 \ 3, 30 \ 4, 40 \ 5, 50)
st_matrix("ps_sum", panelsum(X, info))
st_matrix("ps_wsum", panelsum(X, (1 \ 1 \ 2 \ 1 \ 1), info))
st_matrix("lg_anyall", (any((0, 0, 1)), all((1, 2, .)), all(J(0, 0, .)), any(J(0, 0, .)), all((1, 0)), any((., 0))))
st_matrix("lg_of", (anyof((1, 2, 3), 2), allof((2, 2), 2), anyof(("a", "b"), "c"), allof(J(0, 0, .), 2)))
i = .
w = .
minindex((3, 1, 2, 1, 5, 1), 2, i, w)
st_matrix("mi_i1", i)
st_matrix("mi_w1", w)
minindex((3, 1, 2, 1, 5, 1), 10, i, w)
st_matrix("mi_i2", i)
st_matrix("mi_w2", w)
maxindex((3, 1, 5, 1, 5, 1)', 1, i, w)
st_matrix("mi_i3", i)
st_matrix("mi_w3", w)
maxindex((3, ., 5), 2, i, w)
st_matrix("mi_i4", i)
st_matrix("mi_w4", w)
minindex((4, 2, 2, 1, 1), -1, i, w)
st_matrix("mi_i5", i)
st_matrix("mi_w5", w)
maxindex((4, 2, 2, 1, 1), -2, i, w)
st_matrix("mi_i6", i)
st_matrix("mi_w6", w)
st_matrix("sz", (sizeof(J(3, 4, 1)), sizeof("abc"), sizeof(J(2, 2, "ab")), sizeof(C(1)), sizeof(J(0, 0, .))))
Q = J(2, 2, 1)
st_matrix("fl", (isfleeting(J(2, 2, 1)), isfleeting(Q)))
A = asarray_create()
asarray(A, "one", 1)
asarray(A, "two", 2)
asarray(A, "three", 3)
n = 0
tot = 0
klen = 0
for (loc = asarray_first(A); loc != NULL; loc = asarray_next(A, loc)) {
    n++
    tot = tot + asarray_contents(A, loc)
    klen = klen + strlen(asarray_key(A, loc))
}
st_matrix("aa_iter", (n, tot, klen))
E = asarray_create()
st_numscalar("aa_empty", asarray_first(E) == NULL)
end
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_functions", script)
        .require_scalars(scalars(&["nf_cdf", "nf_den", "aa_empty"]))
        .require_matrices(matrices(&[
            "nf_inv",
            "nf_tail",
            "ps_sum",
            "ps_wsum",
            "lg_anyall",
            "lg_of",
            "mi_i1",
            "mi_w1",
            "mi_i2",
            "mi_w2",
            "mi_i3",
            "mi_w3",
            "mi_i4",
            "mi_w4",
            "mi_i5",
            "mi_w5",
            "mi_i6",
            "mi_w6",
            "sz",
            "fl",
            "aa_iter",
        ]));
    run(&case);
}

// =============================================================================================
// 6. Random-number helpers
// =============================================================================================

#[test]
fn mata_v2_random_numbers() {
    let _guard = engine_lock();
    let script = r##"
clear all
mata:
rseed(123)
st_matrix("rn_j1", jumble((1::10)))
st_matrix("rn_j1n", runiform(1, 1))
rseed(123)
st_matrix("rn_o1", unorder(10))
rseed(123)
st_matrix("rn_j2", jumble((1, 2 \ 3, 4 \ 5, 6)))
rseed(123)
Xj = (1::6)
_jumble(Xj)
st_matrix("rn_j3", Xj)
rseed(123)
st_matrix("rn_ri", runiformint(5, 1, 1, 6))
st_matrix("rn_rin", runiform(1, 1))
rseed(123)
st_matrix("rn_ri2", runiformint(2, 2, (1, 10), (3, 20)))
st_matrix("rn_ri2n", runiform(1, 1))
rseed(123)
st_matrix("rn_rd", rdiscrete(6, 1, (.2, .3, .5)'))
st_matrix("rn_rdn", runiform(1, 1))
rseed(123)
st_matrix("rn_rb", rbinomial(4, 1, 10, .3))
st_matrix("rn_rb7", rbinomial(4, 1, 10, .7))
st_matrix("rn_rbn", runiform(1, 1))
s = rseed()
x1 = runiform(3, 1)
rseed(s)
x2 = runiform(3, 1)
st_numscalar("rn_same", x1 == x2)
st_numscalar("rn_slen", strlen(s) > 1000)
end
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_random_numbers", script)
        .require_scalars(scalars(&["rn_same", "rn_slen"]))
        .require_matrices(matrices(&[
            "rn_j1", "rn_j1n", "rn_o1", "rn_j2", "rn_j3", "rn_ri", "rn_rin", "rn_ri2", "rn_ri2n",
            "rn_rd", "rn_rdn", "rn_rb", "rn_rb7", "rn_rbn",
        ]));
    run(&case);
}

// =============================================================================================
// 7. Regular expressions and tokens
// =============================================================================================

#[test]
fn mata_v2_regex_and_tokens() {
    let _guard = engine_lock();
    let script = r##"
clear all
mata:
st_numscalar("re_m1", regexm("abc123def", "[0-9]+"))
st_strscalar("re_s1", regexs(0))
st_numscalar("re_m2", regexm("hello world", "(h[a-z]+) (w[a-z]+)"))
st_strscalar("re_s2", regexs(2))
st_strscalar("re_r1", regexr("aaa bbb aaa", "a+", "X"))
st_strscalar("re_r2", regexr("abc", "(b)", "[x]"))
st_numscalar("re_m3", regexm("abc", "x"))
st_strscalar("re_s3", regexs(0))
st_numscalar("re_m4", regexm("x", "("))
st_strscalar("re_r3", regexr("a.b.c", "\.", "-"))
st_matrix("re_vec", regexm(("ab", "cd", "eb"), "b$"))
st_numscalar("ure_m1", ustrregexm("Héllo Wörld", "W(ö)r"))
st_strscalar("ure_s1", ustrregexs(1))
st_strscalar("ure_ra", ustrregexra("a1b22c333", "[0-9]+", "#"))
st_strscalar("ure_rf", ustrregexrf("a1b22c333", "([0-9]+)", "<$1>"))
st_strscalar("ure_swap", ustrregexra("John Smith", "(\w+) (\w+)", "$2, $1"))
st_numscalar("ure_noc", ustrregexm("ABC", "abc", 1) * 10 + ustrregexm("ABC", "abc"))
st_strscalar("ure_empty", ustrregexra("aaa", "a*", "-"))
st_numscalar("ure_bad", ustrregexm("x", "("))
t = tokeninit()
tokenset(t, "  alpha beta   gamma ")
st_strscalar("tk_1", tokenget(t))
st_numscalar("tk_off", tokenoffset(t))
st_strscalar("tk_peek", tokenpeek(t))
st_strscalar("tk_rest", tokenrest(t))
st_strscalar("tk_2", tokenget(t))
st_strscalar("tk_3", tokenget(t))
st_numscalar("tk_end", strlen(tokenget(t)))
t = tokeninit(" ", (",", "=", "=="))
tokenset(t, `"a==b,c = "x y" d"')
st_strscalar("tk_p", invtokens(tokengetall(t), "|"))
t = tokeninit(" ", ("+", "-", "."), "", 1)
tokenset(t, "x+1.5e-3 -2 .5 a.b 2e5 1a.3")
st_strscalar("tk_num", invtokens(tokengetall(t), "|"))
t = tokeninit(" ", ("+", "-", "."))
tokenset(t, "x+1.5e-3 -2 .5 a.b 2e5 1a.3")
st_strscalar("tk_nonum", invtokens(tokengetall(t), "|"))
t = tokeninit()
tokenset(t, `"a `"b "c" d"' e"')
st_strscalar("tk_q", invtokens(tokengetall(t), "|"))
st_strscalar("tk_w", tokenwchars(t))
st_numscalar("tk_nq", cols(tokenqchars(t)))
st_numscalar("tk_np", cols(tokenpchars(t)))
t = tokeninit(",")
tokenset(t, "a,,b , c")
st_strscalar("tk_comma", invtokens(tokengetall(t), "|"))
t = tokeninit()
tokenset(t, "one two three")
x = tokenget(t)
tokenoffset(t, 1)
st_strscalar("tk_reset", tokenget(t))
u = tokeninit()
end
capture mata: x = tokenget(u)
scalar tk_rc_unset = _rc
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_regex_tokens", script)
        .require_scalars(scalars(&[
            "re_m1",
            "re_s1",
            "re_m2",
            "re_s2",
            "re_r1",
            "re_r2",
            "re_m3",
            "re_s3",
            "re_m4",
            "re_r3",
            "ure_m1",
            "ure_s1",
            "ure_ra",
            "ure_rf",
            "ure_swap",
            "ure_noc",
            "ure_empty",
            "ure_bad",
            "tk_1",
            "tk_off",
            "tk_peek",
            "tk_rest",
            "tk_2",
            "tk_3",
            "tk_end",
            "tk_p",
            "tk_num",
            "tk_nonum",
            "tk_q",
            "tk_w",
            "tk_nq",
            "tk_np",
            "tk_comma",
            "tk_reset",
            "tk_rc_unset",
        ]))
        .require_matrices(matrices(&["re_vec"]));
    run(&case);
}

// =============================================================================================
// 8. Files, timers, dataset mutation
// =============================================================================================

#[test]
fn mata_v2_files_timers_dataset() {
    let _guard = engine_lock();
    let script = r##"
clear all
set obs 6
gen x = _n
gen y = 2 * _n
gen z = 3
gen w = 4
mata:
st_dropvar("z")
st_numscalar("ds_nvar1", st_nvar())
st_dropvar(2)
st_numscalar("ds_nvar2", st_nvar())
st_strscalar("ds_name2", st_varname(2))
st_varrename("w", "ww")
st_strscalar("ds_renamed", st_varname(2))
st_dropobsif(st_data(., "x") :> 4)
st_numscalar("ds_nobs1", st_nobs())
st_dropobsin((1 \ 3))
st_numscalar("ds_nobs2", st_nobs())
st_numscalar("ds_sumx", sum(st_data(., "x")))
st_keepobsin(2)
st_numscalar("ds_nobs3", st_nobs())
st_numscalar("ds_x", st_data(1, "x"))
st_keepvar("ww")
st_numscalar("ds_nvar3", st_nvar())
st_strscalar("ds_kept", st_varname(1))
fh = fopen("zz_mata_v2_io.txt", "w")
fput(fh, "line one")
fwrite(fh, "abc")
fput(fh, "")
fwrite(fh, "tail")
fclose(fh)
fh = fopen("zz_mata_v2_io.txt", "r")
st_strscalar("io_l1", fget(fh))
st_numscalar("io_tell", ftell(fh))
st_strscalar("io_l2", fget(fh))
st_strscalar("io_l3", fget(fh))
st_numscalar("io_st0", fstatus(fh))
eof = fget(fh)
st_matrix("io_eof", (rows(eof), cols(eof), fstatus(fh)))
fseek(fh, 2, -1)
st_strscalar("io_read", fread(fh, 4))
fseek(fh, -2, 1)
st_strscalar("io_tail", fread(fh, 10))
fseek(fh, 0, -1)
st_strscalar("io_nl", fgetnl(fh))
fclose(fh)
st_matrix("io_codes", (_fopen("zz_mata_v2_io.txt", "w"), _fopen("zz_mata_v2_none.txt", "r")))
fh = fopen("zz_mata_v2_io.txt", "a")
fput(fh, "more")
fclose(fh)
fh = fopen("zz_mata_v2_io.txt", "r")
fseek(fh, 0, 1)
st_numscalar("io_size", ftell(fh))
fclose(fh)
unlink("zz_mata_v2_io.txt")
st_numscalar("io_gone", fileexists("zz_mata_v2_io.txt"))
st_numscalar("io_unlink2", _unlink("zz_mata_v2_io.txt"))
timer_clear(5)
timer_on(5)
timer_off(5)
tv = timer_value(5)
st_matrix("tm_shape", (cols(tv), tv[2]))
end
capture mata: fh = fopen("zz_mata_v2_none.txt", "r")
scalar io_rc_missing = _rc
* @OBSERVE
"##;
    let case = DiffCase::new("mata_v2_files_timers_dataset", script)
        .require_scalars(scalars(&[
            "ds_nvar1",
            "ds_nvar2",
            "ds_name2",
            "ds_renamed",
            "ds_nobs1",
            "ds_nobs2",
            "ds_sumx",
            "ds_nobs3",
            "ds_x",
            "ds_nvar3",
            "ds_kept",
            "io_l1",
            "io_tell",
            "io_l2",
            "io_l3",
            "io_st0",
            "io_read",
            "io_tail",
            "io_nl",
            "io_size",
            "io_gone",
            "io_unlink2",
            "io_rc_missing",
        ]))
        .require_matrices(matrices(&["io_eof", "io_codes", "tm_shape"]));
    run(&case);
}
