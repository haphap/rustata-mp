//! Offline SSC pure-source package staging (`rustata-crater stage-ssc`) for Crater Tier B runs.
//!
//! Pre-populates `~/.cache/rustata-crater/ssc-plus/` (outside git) with top pure-source SSC
//! packages using [`rustata_kernel::commands::pkg_mirror::stage_live_ssc_package`], which
//! automatically enforces clean-room rules, path-traversal guards, atomic installs, SHA-256
//! ledgers (`stata.trk`), and hard `r(199)` rejection of opaque binary plugins/libraries
//! (`.plugin`, `.dll`, `.so`, `.dylib`, `.mlib`, `.mo`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use reqwest::blocking::Client;
use rustata_kernel::commands::pkg_mirror::{
    DEFAULT_SSC_BASE_URL, GITHUB_PURE_SOURCE_PINS, LEDGER_FILE, MAX_MEMBER_BYTES,
    MAX_PACKAGE_MEMBERS, MAX_PACKAGE_TOTAL_BYTES, MAX_PKG_FILE_BYTES, NATIVE_COMPANIONS,
    SSC_FALLBACK_HTTP_BASE_URL, exec_net, exec_ssc, is_hard_native_binary, is_mata_binary,
    stage_live_ssc_package,
};
use rustata_kernel::session::{AdoSysdirs, StataSession};
use serde::{Deserialize, Serialize};

use super::census::{TierACensusReport, classify_ssc_command};
use super::runner::{QualificationReport, StataQualCategory};
use super::{Split, assign_split};

const STAGE_USER_AGENT: &str = "rustata-crater/0.3 (clean-room pure-source package staging)";

/// Origin category for non-SSC pure-source packages staged into `ssc-plus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtraPackageOriginKind {
    StataJournal,
    GitHubPinned,
    AcademicSite,
}

/// Verified non-SSC pure-source package descriptor (Stata Journal article, academic repository,
/// or immutable 40-char commit-pinned GitHub package; zero StataCorp hosts, zero opaque binaries).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraPureSourcePackage {
    pub package: &'static str,
    pub origin_kind: ExtraPackageOriginKind,
    pub base_url: &'static str,
    /// Remote `.pkg` stem (e.g. `Some("st0039")` for `st0039.pkg`), or `None` when staging an
    /// explicit flat list of pure-source files from a pinned GitHub commit directory.
    pub pkg_file: Option<&'static str>,
    /// Explicit pure-source member filenames:
    /// - When `pkg_file` is `None`, the flat list of member paths relative to `base_url`.
    /// - When `pkg_file` is `Some(...)` and non-empty, an allowlist of basenames retained AFTER
    ///   full `.pkg` clean-room authorship and binary verification (e.g. omitting colliding
    ///   ancillary scripts such as `example.do`).
    pub explicit_files: &'static [&'static str],
}

/// Verified non-SSC pure-source packages (non-StataCorp Stata Journal articles, Stanford SPost13,
/// academic sites, and immutable commit-pinned GitHub repos). Every source is verified pure
/// `.ado`/`.sthlp`/`.scheme` with zero StataCorp authorship, zero opaque `.plugin`/`.mlib`/`.mo`
/// binaries, and zero StataCorp host URLs.
pub const EXTRA_PURE_SOURCE_PACKAGES: &[ExtraPureSourcePackage] = &[
    ExtraPureSourcePackage {
        package: "renvars",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj5-4",
        pkg_file: Some("dm88_1"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "feologit",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj20-2",
        pkg_file: Some("st0596"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "mhbounds",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj7-1",
        pkg_file: Some("st0121"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "pscore",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj2-4",
        pkg_file: Some("st0026"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "lean",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj4-3",
        pkg_file: Some("gr0002_3"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "rdmulti",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj20-4",
        pkg_file: Some("st0620"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "rdlocrand",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj16-2",
        pkg_file: Some("st0435"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "spost13",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://spost.su.domains",
        pkg_file: Some("spost13_ado"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "sgmediation2",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://tdmize.github.io/data",
        pkg_file: Some("sgmediation2"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "binscatter2",
        origin_kind: ExtraPackageOriginKind::GitHubPinned,
        base_url: "https://raw.githubusercontent.com/mdroste/stata-binscatter2/d4d5c523ff315c2c2cc6105d590894d09cb724e0",
        pkg_file: Some("binscatter2"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "fect",
        origin_kind: ExtraPackageOriginKind::GitHubPinned,
        base_url: "https://raw.githubusercontent.com/xuyiqing/fect_stata/8b6aa9a7e39d131ba35fd5ff13d65815bf4662cc",
        pkg_file: Some("fect"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "rdperm",
        origin_kind: ExtraPackageOriginKind::GitHubPinned,
        base_url: "https://raw.githubusercontent.com/iacanay/rdperm-stata/bca5cc6e523e1abdec909fdee91874f839668345/v.4.0.0/rdperm_v400",
        pkg_file: None,
        explicit_files: &["rdperm.ado", "rdperm.hlp"],
    },
    // Also serves as the verified non-SSC `from(...)` URL in `runner.rs` when `cleanplots` is
    // already staged from SSC (SSC is tried first; `tdmize.github.io` is the clean-room fallback).
    ExtraPureSourcePackage {
        package: "cleanplots",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://tdmize.github.io/data/cleanplots",
        pkg_file: Some("cleanplots"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "polychoric",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://staskolenikov.net/stata",
        pkg_file: Some("polychoric"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "collin",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://stats.oarc.ucla.edu/stat/stata/ado/analysis",
        pkg_file: Some("collin"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "xi3",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://stats.oarc.ucla.edu/stat/stata/ado/analysis",
        pkg_file: Some("xi3"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "fapara",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://stats.oarc.ucla.edu/stat/stata/ado/analysis",
        pkg_file: Some("fapara"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "pvar",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj16-3",
        pkg_file: Some("st0455"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "mcartest",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj13-4",
        pkg_file: Some("st0318"),
        // Filter out non-runtime `example.do` (collides with `pvar`'s `e/example.do`) and sample
        // data while STILL downloading and clean-room verifying `st0318.pkg`.
        explicit_files: &["mcartest.ado", "mcartest.sthlp"],
    },
    ExtraPureSourcePackage {
        package: "xfill",
        origin_kind: ExtraPackageOriginKind::AcademicSite,
        base_url: "https://www.sealedenvelope.com",
        pkg_file: Some("xfill"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "cdsimeq",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj3-2",
        pkg_file: Some("st0038"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "mcp",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj13-3",
        pkg_file: Some("gr0056"),
        explicit_files: &[],
    },
    ExtraPureSourcePackage {
        package: "mvprobit",
        origin_kind: ExtraPackageOriginKind::StataJournal,
        base_url: "https://www.stata-journal.com/software/sj6-2",
        pkg_file: Some("st0045_2"),
        explicit_files: &[],
    },
];

/// Look up a verified non-SSC pure-source package descriptor by canonical package name.
#[must_use]
pub fn lookup_extra_pure_source_package(pkg: &str) -> Option<&'static ExtraPureSourcePackage> {
    EXTRA_PURE_SOURCE_PACKAGES
        .iter()
        .find(|entry| entry.package.eq_ignore_ascii_case(pkg))
}

/// Look up a verified non-SSC pure-source package descriptor by canonical package name OR remote
/// `.pkg` stem (e.g. `gr0002_3` -> `lean`, `st0455` -> `pvar`, `spost13_ado` -> `spost13`).
#[must_use]
pub fn lookup_extra_pure_source_package_by_stem(
    name: &str,
) -> Option<&'static ExtraPureSourcePackage> {
    EXTRA_PURE_SOURCE_PACKAGES.iter().find(|entry| {
        entry.package.eq_ignore_ascii_case(name)
            || entry
                .pkg_file
                .is_some_and(|stem| stem.eq_ignore_ascii_case(name))
    })
}

/// Isolated Stata-side companion package allowlist: packages Rustata implements natively
/// ([`NATIVE_COMPANIONS`]) plus `ranktest` (Stata runtime dependency of `ivreg2`/`ivreghdfe`
/// whose math Rustata implements natively inside `ivreg2`/`ivreghdfe`).
///
/// Installed ONLY into the isolated `<root>/stata-native-plus/` directory and mounted ONLY on
/// `stata-se` — NEVER mounted on `rustata-cli`.
pub const STATA_NATIVE_COMPANION_PACKAGES: &[&str] = &[
    "reghdfe",
    "ivreghdfe",
    "ivreg2",
    "ranktest",
    "ppmlhdfe",
    "estout",
    "gtools",
    "outreg2",
    "outreg",
    "rdrobust",
    "xtivreg2",
    "avar",
    "condivreg",
    "shp2dta",
    "spmap",
    "ineqdeco",
    "coefplot",
    "grc1leg",
    "cem",
];

/// Whether `pkg` is a Rustata native-companion family in [`NATIVE_COMPANIONS`].
#[must_use]
pub fn is_native_companion_package(pkg: &str) -> bool {
    NATIVE_COMPANIONS
        .iter()
        .any(|c| c.package.eq_ignore_ascii_case(pkg))
}

/// Curated top pure-source empirical economics & political science SSC packages (ordered roughly
/// by real-world frequency in Dataverse/Zenodo replication packages; binary packages like `gtools`
/// are intentionally checked by the same `r(199)` pure-source filter and skipped safely).
pub const TOP_CURATED_SSC_PACKAGES: &[&str] = &[
    "estout",
    "outreg2",
    "outreg",
    "ftools",
    "reghdfe",
    "ivreghdfe",
    "ppmlhdfe",
    "ivreg2",
    "ranktest",
    "coefplot",
    "binscatter",
    "winsor",
    "winsor2",
    "unique",
    "distinct",
    "fre",
    "mdesc",
    "carryforward",
    "labutil",
    "labutil2",
    "renvars",
    "tabout",
    "sutex",
    "latab",
    "asdoc",
    "regsave",
    "parmest",
    "listtex",
    "texsave",
    "grstyle",
    "palettes",
    "colrspace",
    "blindschemes",
    "schemepack",
    "cleanplots",
    "vioplot",
    "heatplot",
    "hexplot",
    "joyplot",
    "spmap",
    "geo2xy",
    "geodist",
    "geonear",
    "maptile",
    "kountry",
    "psmatch2",
    "cem",
    "ebalance",
    "boottest",
    "weakiv",
    "weakivtest",
    "ivreg2h",
    "xtivreg2",
    "xtabond2",
    "xtscc",
    "xtcsd",
    "xtcd2",
    "xttest2",
    "xttest3",
    "xtoverid",
    "xthreg",
    "xtqreg",
    "qreg2",
    "qregpd",
    "ivqreg2",
    "rif",
    "oaxaca",
    "fairlie",
    "ineqdeco",
    "ineqdec0",
    "glcurve",
    "lorenz",
    "povdeco",
    "csdid",
    "drdid",
    "did_imputation",
    "did_multiplegt",
    "did_multiplegt_dyn",
    "eventdd",
    "eventstudyinteract",
    "bacondecomp",
    "event_plot",
    "synth",
    "sdid",
    "rdrobust",
    "rddensity",
    "rdmulti",
    "rdpower",
    "rdlocrand",
    "lpdensity",
    "nprobust",
    "binsreg",
    "cmp",
    "ghk2",
    "moremata",
    "rangestat",
    "rangerun",
    "runby",
    "egenmore",
    "missings",
    "nmissing",
    "findname",
    "tuples",
    "fs",
    "filelist",
    "groups",
    "tabplot",
    "catplot",
    "spineplot",
    "stripplot",
    "cibar",
    "eclplot",
    "ciplot",
    "addplot",
    "grc1leg2",
    "combomarginsplot",
    "marginscontplot2",
    "mfx2",
    "margeff",
    "fitstat",
    "firthlogit",
    "relogit",
    "clogithet",
    "mixlogit",
    "lclogit2",
    "psacalc",
    "rbounds",
    "mhbounds",
    "rwolf",
    "rwolf2",
    "wyyoung",
    "mhtexp",
    "mhtreg",
    "ritest",
    "ietoolkit",
    "iefieldkit",
    "orth_out",
    "balancetable",
    "sumstats",
    "corrtex",
    "makematrix",
    "mat2txt",
    "xml_tab",
    "tab2xl",
    "asgen",
    "astile",
    "fastxtile",
    "require",
    "dataex",
    "savesome",
    "use13",
    "elabel",
    "sencode",
    "multencode",
    "sxpose",
    "panelview",
    "fect",
    "regsensitivity",
    "sreg",
    "rdperm",
    "center",
    "zscore",
    "sum2docx",
    "reg2docx",
    "corr2docx",
    "fsum",
    "tabstatmat",
    "mat2tex",
    "est2tex",
    "logout",
    "kdens",
    "akdensity",
    "pscore",
    "clarify",
    "spost13",
    "metan",
    "metareg",
    "metabias",
    "gtools",
    "pdslasso",
    "lassopack",
    "xtwest",
    "wbopendata",
    "statastates",
    "bdiff",
    "lean",
    "ivendog",
    "ivreset",
    "abar",
    "actest",
    "xtpmg",
    "xtmg",
    "xtdcce2",
    "xtdhcoint",
    "kmatch",
    "khb",
    "honestdid",
    "pretrends",
    "binscatter2",
    "labvalch3",
    "matsave",
    "cdfplot",
    "mif2dta",
    "vam",
    "bcuse",
    "did_multiplegt_stat",
    "ereplace",
    "fmlogit",
    "geoinpoly",
    "gllamm",
    "ihstrans",
    "keeporder",
    "lclogit",
    "lgraph",
    "newey2",
    "pv",
    "qqvalue",
    "repest",
    "scheme_tufte",
    "tmap",
    "twowayfeweights",
    "mmerge",
    "outtex",
    "matmap",
    "univar",
    "copydesc",
    "tab_chi",
    "feologit",
    "sgmediation2",
    "mediation",
    "avar",
    "condivreg",
    "ivcrc",
    "psidtools",
    // Verified pure-source community SSC & non-SSC academic/SJ packages
    "polychoric",
    "collin",
    "xi3",
    "fapara",
    "pvar",
    "mcartest",
    "xfill",
    "texdoc",
    "plausexog",
    "metafunnel",
    "hdfe",
    "how_many_imputations",
    "ivreg_ss",
    "didplacebo",
    "rd",
    "a2reg",
    "labsumm",
    "skilmack",
    "survwgt",
    "dmerge",
    "wgttest",
    "spmlreg",
    "jb6",
    "pre",
    "norm",
    "conjoint",
    "zscore06",
    "project",
    // M4 verified pure-source SJ & SSC additions (0 binaries, 0 StataCorp authorship).
    "cdsimeq",
    "mcp",
    "mvprobit",
    "cltest",
    "mrtab",
    "ppml_fe_bias",
    "estwrite",
    "tab3way",
    "adecomp",
    "skdecomp",
    "b1x2",
    "paramed",
    "gformula",
    "powercal",
    "metaninf",
    "metacum",
    "diagt",
    "iccvar",
    "paran",
    "tpm",
    "cqiv",
    "cmogram",
    "rdcv",
    "synth2",
    "stackedev",
    "didq",
    "flexpaneldid",
    "stcompet",
    "metaprop",
    "mvmeta",
    "admetan",
    "ridgeline",
    "bimap",
    "vincenty",
    "tscollap",
    "reg2hdfe",
    "poi2hdfe",
    "ppml_panel_sg",
    "table1",
    "randtreat",
    "entropyetc",
    "descsave",
    "reclink",
    "matchit",
    "nearmrg",
    "xtgcause",
    "ivhettest",
    "domin",
    "shapley2",
    "jmpierce",
    "fastgini",
    "sgini",
    "alorenz",
];

/// Configuration for `rustata-crater stage-ssc`.
#[derive(Debug, Clone)]
pub struct StageSscConfig {
    /// Maximum number of packages to attempt staging (default 700, covering harvested + census +
    /// full curated list without silent tail truncation).
    pub top_n: usize,
    /// Optional explicit package list overriding curated/census defaults.
    pub explicit_packages: Vec<String>,
    /// Optional Tier A census report path to prioritize top empirically observed SSC packages.
    pub census_report: Option<PathBuf>,
    /// Optional Tier B `qualification.json` path to harvest missing pure-source commands strictly
    /// from Dev-split `missing_ssc_package` failures (Hold-Out records are never inspected).
    pub qualification_report: Option<PathBuf>,
    /// Allow clean-room pure-source `.mata` / pinned GitHub source fallback via
    /// `pkg_mirror::exec_ssc` for non-companion packages when SSC ships `.mlib` alongside pure
    /// `.mata` sources (never downloads or writes `.mlib`/`.mo`/`.plugin` binaries).
    pub allow_mata_source_fallback: bool,
    /// Allow staging verified non-SSC pure-source packages (Stata Journal, academic sites,
    /// immutable commit-pinned GitHub repos) when a package is absent from SSC.
    pub allow_extra_sources: bool,
    /// Re-download packages already listed in `stata.trk`.
    pub replace: bool,
    /// Optional SSC base URL override (primarily for local loopback testing).
    pub base_url_override: Option<String>,
}

impl Default for StageSscConfig {
    fn default() -> Self {
        Self {
            top_n: 700,
            explicit_packages: Vec::new(),
            census_report: None,
            qualification_report: None,
            allow_mata_source_fallback: true,
            allow_extra_sources: true,
            replace: false,
            base_url_override: None,
        }
    }
}

/// Machine-readable summary written to `<ssc_plus_dir>/stage-ssc-summary.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageSscSummary {
    pub schema_version: u32,
    pub attempted: usize,
    pub installed: Vec<String>,
    #[serde(default)]
    pub installed_mata_source_fallback: Vec<String>,
    #[serde(default)]
    pub installed_extra_source: Vec<(String, String)>,
    pub already_staged: Vec<String>,
    pub skipped_opaque_binary: Vec<String>,
    pub not_found: Vec<String>,
    pub failed: Vec<(String, i32, String)>,
    /// Complete cumulative map of `package -> origin URL` read from `<ssc_plus_dir>/stata.trk`,
    /// preserved across incremental `stage-ssc` runs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub staged_origins: BTreeMap<String, String>,
    /// Candidate package names omitted because the merged candidate list exceeded `cfg.top_n`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truncated_candidates: Vec<String>,
    /// Packages refused because a member shadows a protected official Stata built-in `.ado`
    /// ([`BLOCKED_OFFICIAL_STATA_SHADOW_ADOS`]), recorded as `(package, reason)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refused_official_shadow: Vec<(String, String)>,
}

/// Machine-readable summary written to `<stata_native_plus_dir>/stage-stata-native-summary.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageStataNativeSummary {
    pub schema_version: u32,
    pub attempted: usize,
    pub installed: Vec<String>,
    pub already_staged: Vec<String>,
    pub failed: Vec<String>,
}

/// Read the set of completely staged package names (lowercase) from `<ssc_plus_dir>/stata.trk`.
/// A package is considered staged ONLY when its ledger entry records at least one installed member
/// (`f <rel>`) and EVERY recorded member exists as a regular file inside `ssc_plus_dir`.
#[must_use]
pub fn list_staged_ssc_packages(ssc_plus_dir: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let trk_path = ssc_plus_dir.join(LEDGER_FILE);
    let Ok(raw) = std::fs::read_to_string(&trk_path) else {
        return out;
    };
    let mut cur_pkg: Option<String> = None;
    let mut cur_members: Vec<String> = Vec::new();
    let flush =
        |pkg_opt: &mut Option<String>, members: &mut Vec<String>, out: &mut BTreeSet<String>| {
            if let Some(pkg) = pkg_opt.take()
                && !members.is_empty()
                && members.iter().all(|rel| {
                    let p = std::path::Path::new(rel);
                    !p.is_absolute()
                        && !p
                            .components()
                            .any(|c| matches!(c, std::path::Component::ParentDir))
                        && ssc_plus_dir.join(p).is_file()
                })
            {
                out.insert(pkg);
            }
            members.clear();
        };

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == "e" {
            flush(&mut cur_pkg, &mut cur_members, &mut out);
        } else if let Some(rest) = trimmed.strip_prefix("N ")
            && let Some(pkg) = rest.trim().strip_suffix(".pkg")
        {
            flush(&mut cur_pkg, &mut cur_members, &mut out);
            let low = pkg.trim().to_ascii_lowercase();
            if !low.is_empty() {
                cur_pkg = Some(low);
            }
        } else if let Some(rest) = trimmed.strip_prefix("f ")
            && cur_pkg.is_some()
        {
            let rel = rest.trim();
            if !rel.is_empty() {
                cur_members.push(rel.to_string());
            }
        }
    }
    flush(&mut cur_pkg, &mut cur_members, &mut out);
    out
}

/// Read the authoritative `package -> origin URL` map from `<ssc_plus_dir>/stata.trk` for all
/// completely staged packages.
#[must_use]
pub fn list_staged_ssc_origins(ssc_plus_dir: &Path) -> BTreeMap<String, String> {
    let valid_pkgs = list_staged_ssc_packages(ssc_plus_dir);
    let mut out = BTreeMap::new();
    let trk_path = ssc_plus_dir.join(LEDGER_FILE);
    let Ok(raw) = std::fs::read_to_string(&trk_path) else {
        return out;
    };
    let mut cur_src: Option<String> = None;
    let mut cur_pkg: Option<String> = None;
    let mut flush = |src: &mut Option<String>, pkg: &mut Option<String>| {
        if let (Some(s), Some(p)) = (src.take(), pkg.take())
            && valid_pkgs.contains(&p)
        {
            out.insert(p, s);
        }
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == "e" {
            flush(&mut cur_src, &mut cur_pkg);
        } else if let Some(rest) = trimmed.strip_prefix("S ") {
            flush(&mut cur_src, &mut cur_pkg);
            let s = rest.trim();
            if !s.is_empty() {
                cur_src = Some(s.to_string());
            }
        } else if let Some(rest) = trimmed.strip_prefix("N ")
            && let Some(pkg) = rest.trim().strip_suffix(".pkg")
        {
            let low = pkg.trim().to_ascii_lowercase();
            if !low.is_empty() {
                cur_pkg = Some(low);
            }
        }
    }
    flush(&mut cur_src, &mut cur_pkg);
    out
}

/// List staged packages inside `ssc_plus_dir` that were installed via pure-source `.mata`
/// extraction (recording a `.rustata-mlib` member in `stata.trk`) or match [`GITHUB_PURE_SOURCE_PINS`].
/// These packages execute in Rustata from pure `.mata` sources while `stata-se` needs its own
/// matching `.mlib` installed in the isolated `stata-native-plus` directory.
#[must_use]
pub fn list_mata_fallback_ssc_packages(ssc_plus_dir: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let trk_path = ssc_plus_dir.join(LEDGER_FILE);
    let Ok(raw) = std::fs::read_to_string(&trk_path) else {
        return out;
    };
    let mut cur_pkg: Option<String> = None;
    let mut cur_members: Vec<String> = Vec::new();
    let flush =
        |pkg_opt: &mut Option<String>, members: &mut Vec<String>, out: &mut BTreeSet<String>| {
            if let Some(pkg) = pkg_opt.take()
                && !members.is_empty()
                && members.iter().all(|rel| {
                    let p = Path::new(rel);
                    !p.is_absolute()
                        && !p
                            .components()
                            .any(|c| matches!(c, std::path::Component::ParentDir))
                        && ssc_plus_dir.join(p).is_file()
                })
            {
                let has_rustata_mlib = members
                    .iter()
                    .any(|m| m.to_ascii_lowercase().ends_with(".rustata-mlib"));
                let is_github_pin = GITHUB_PURE_SOURCE_PINS
                    .iter()
                    .any(|pin| pin.package.eq_ignore_ascii_case(&pkg));
                if has_rustata_mlib || is_github_pin {
                    out.insert(pkg);
                }
            }
            members.clear();
        };

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == "e" {
            flush(&mut cur_pkg, &mut cur_members, &mut out);
        } else if let Some(rest) = trimmed.strip_prefix("N ")
            && let Some(pkg) = rest.trim().strip_suffix(".pkg")
        {
            flush(&mut cur_pkg, &mut cur_members, &mut out);
            let low = pkg.trim().to_ascii_lowercase();
            if !low.is_empty() {
                cur_pkg = Some(low);
            }
        } else if let Some(rest) = trimmed.strip_prefix("f ")
            && cur_pkg.is_some()
        {
            let rel = rest.trim();
            if !rel.is_empty() {
                cur_members.push(rel.to_string());
            }
        }
    }
    flush(&mut cur_pkg, &mut cur_members, &mut out);
    out
}

/// Build the strict allowlist of packages permitted in the isolated Stata-only `stata-native-plus`
/// directory: Rustata native companions ([`STATA_NATIVE_COMPANION_PACKAGES`]) plus any pure-source
/// `.mata` fallback packages verified staged in `ssc_plus_dir`.
#[must_use]
pub fn allowed_stata_native_packages(ssc_plus_dir: Option<&Path>) -> BTreeSet<String> {
    let mut allowed = BTreeSet::new();
    for &pkg in STATA_NATIVE_COMPANION_PACKAGES {
        allowed.insert(pkg.to_ascii_lowercase());
    }
    for comp in NATIVE_COMPANIONS {
        allowed.insert(comp.package.to_ascii_lowercase());
    }
    if let Some(plus) = ssc_plus_dir {
        for pkg in list_mata_fallback_ssc_packages(plus) {
            allowed.insert(pkg);
        }
    }
    allowed
}

/// List allowlisted packages staged in `<stata_native_plus_dir>` by reading ONLY its `stata.trk`
/// ledger (never opening or reading `.ado`/`.mlib`/`.plugin` files) and intersecting with
/// [`allowed_stata_native_packages`].
#[must_use]
pub fn list_staged_stata_native_packages(
    stata_native_plus_dir: &Path,
    ssc_plus_dir: Option<&Path>,
) -> BTreeSet<String> {
    let allowed = allowed_stata_native_packages(ssc_plus_dir);
    list_staged_ssc_packages(stata_native_plus_dir)
        .into_iter()
        .map(|pkg| match pkg.as_str() {
            "st0033_2" => "condivreg".to_string(),
            _ => pkg,
        })
        .filter(|pkg| allowed.contains(pkg))
        .collect()
}

/// Resolve a path to a normalized absolute path (canonicalizing the deepest existing ancestor)
/// so overlap/containment checks fail closed even before target directories are created.
fn normalize_abs_path(p: &Path) -> Result<PathBuf, String> {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("failed to resolve cwd: {e}"))?
            .join(p)
    };
    if let Ok(canon) = std::fs::canonicalize(&abs) {
        return Ok(canon);
    }
    let mut missing_tail = Vec::new();
    let mut cur = abs.as_path();
    loop {
        if let Ok(canon) = std::fs::canonicalize(cur) {
            let mut out = canon;
            for part in missing_tail.into_iter().rev() {
                out.push(part);
            }
            return Ok(out);
        }
        let Some(name) = cur.file_name() else {
            break;
        };
        missing_tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    // Fallback lexical normalization (resolving `.` and `..`).
    let mut norm = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                norm.pop();
            }
            other => norm.push(other.as_os_str()),
        }
    }
    Ok(norm)
}

/// Fail-closed clean-room guard: enforce that pure-source `ssc-plus` and Stata-only
/// `stata-native-plus` directories are canonically disjoint (neither equal nor nested).
pub fn ensure_disjoint_plus_dirs(
    ssc_plus_dir: Option<&Path>,
    stata_native_plus_dir: Option<&Path>,
) -> Result<(), String> {
    let (Some(ssc), Some(native)) = (ssc_plus_dir, stata_native_plus_dir) else {
        return Ok(());
    };
    let a = normalize_abs_path(ssc)?;
    let b = normalize_abs_path(native)?;
    if a == b || a.starts_with(&b) || b.starts_with(&a) {
        return Err(format!(
            "CLEAN-ROOM VIOLATION: ssc_plus_dir ({}) and stata_native_plus_dir ({}) must be canonically disjoint",
            a.display(),
            b.display()
        ));
    }
    Ok(())
}

/// Map a missing Stata command token harvested from a Dev qualification failure into its canonical
/// SSC package name (returning `None` for Stata built-in/syntax keywords that cannot be SSC).
#[must_use]
pub fn map_missing_command_to_ssc_package(cmd: &str) -> Option<String> {
    let low = cmd.trim().to_ascii_lowercase();
    if low.len() < 2
        || low.len() > 32
        || !low
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        || !low.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    // Exclude obvious built-in/non-SSC keywords & noise tokens.
    if matches!(
        low.as_str(),
        "if" | "else"
            | "for"
            | "foreach"
            | "forvalues"
            | "while"
            | "end"
            | "exit"
            | "clear"
            | "use"
            | "save"
            | "gen"
            | "generate"
            | "replace"
            | "drop"
            | "keep"
            | "reg"
            | "regress"
            | "local"
            | "global"
            | "scalar"
            | "matrix"
            | "mata"
            | "python"
            | "rsource"
            | "shell"
            | "cd"
            | "chdir"
            | "do"
            | "run"
            | "include"
            | "pkg"
            | "ado"
            | "command"
            | "cls"
            | "browse"
            | "br"
            | "edit"
            | "window"
            | "create"
            | "creates"
            | "this"
            | "authors"
            | "load"
            | "npregress"
            | "lpoly"
            | "overid"
            | "nnmatch"
            | "shp2dta"
            | "xtserial"
            | "grc1leg"
            | "spmat"
            | "metatrim"
            | "meta"
            | "genl"
            | "modl"
            | "wealth"
            | "initvar"
            | "a"
            | "x"
            | "y"
    ) {
        return None;
    }
    if let Some(mapped) = classify_ssc_command(&low) {
        return Some(mapped.to_string());
    }
    let extra = match low.as_str() {
        "colorpalette" | "colorpalette9" => "palettes",
        "plotplain" | "plotplainblind" | "plottig" | "plottigblind" => "blindschemes",
        "lean1" | "lean2" | "lean" | "gr0002_3" => "lean",
        "gr0059" => "coefplot",
        "labmask" | "labvalclone" | "labutil" => "labutil",
        "renvars" | "dm88_1" => "renvars",
        "pdslasso" | "ivlasso" | "rlasso" => "pdslasso",
        "lasso2" | "cvlasso" => "lassopack",
        "xtwest" => "xtwest",
        "wbopendata" => "wbopendata",
        "statastates" => "statastates",
        "bdiff" => "bdiff",
        "ivendog" => "ivendog",
        "ivreset" => "ivreset",
        "abar" => "abar",
        "actest" => "actest",
        "xtpmg" => "xtpmg",
        "xtmg" => "xtmg",
        "xtcce2" | "xtdcce2" | "xtdcce2fast" => "xtdcce2",
        "xtdhcoint" => "xtdhcoint",
        "kmatch" => "kmatch",
        "khb" => "khb",
        "honestdid" => "honestdid",
        "pretrends" => "pretrends",
        "twowayfeweights" => "twowayfeweights",
        "geoinpoly" => "geoinpoly",
        "gllamm" => "gllamm",
        "fmlogit" => "fmlogit",
        "newey2" => "newey2",
        "qqvalue" => "qqvalue",
        "cdfplot" => "cdfplot",
        "lgraph" => "lgraph",
        "keeporder" => "keeporder",
        "ereplace" => "ereplace",
        "ihstrans" => "ihstrans",
        "tmap" => "tmap",
        "mif2dta" => "mif2dta",
        "bcuse" => "bcuse",
        "repest" => "repest",
        "pv" => "pv",
        "medeff" | "medsens" => "mediation",
        "tabchi" | "chitesti" | "chitest" | "tab_chi" => "tab_chi",
        "oaxaca_rif" | "rifhdreg" | "rifreg" | "rifvar" => "rif",
        "fcollapse" | "fegen" | "fmerge" | "fsort" | "ftab" | "flevelsof" | "fisid"
        | "freshape" => "ftools",
        "esttab" | "eststo" | "estadd" | "estpost" => "estout",
        "attnd" | "attk" | "attnw" | "attr" | "atts" | "pscore" => "pscore",
        "brant" | "mlogtest" | "mchange" | "mtable" | "mgen" | "listcoef" | "spost13"
        | "spost13_ado" => "spost13",
        "rdwinselect" | "rdrandinf" | "rdsensitivity" | "rdrbounds" | "rdlocrand" => "rdlocrand",
        "rdmc" | "rdmcplot" | "rdms" | "rdmulti" => "rdmulti",
        "forestplot" | "labbe" | "metani" | "metannt" => "metan",
        "feologit" | "st0596" => "feologit",
        "mhbounds" | "st0121" => "mhbounds",
        "st0026" => "pscore",
        "st0620" => "rdmulti",
        "st0435" => "rdlocrand",
        "sgmediation2" => "sgmediation2",
        "binscatter2" => "binscatter2",
        "fect" => "fect",
        "rdperm" => "rdperm",
        "cleanplots" => "cleanplots",
        "polychoric" | "polychoricpca" => "polychoric",
        "collin" => "collin",
        "xi3" => "xi3",
        "fapara" => "fapara",
        "pvar" | "pvargranger" | "pvarirf" | "pvarsoc" | "pvarstable" | "pvarfevd" | "st0455" => {
            "pvar"
        }
        "mcartest" | "st0318" => "mcartest",
        "xfill" => "xfill",
        "iebaltab" | "ieboilstart" | "iefolder" | "ieduplicates" | "iegraph" | "ietoolkit" => {
            "ietoolkit"
        }
        "baltable" | "balancetable" => "balancetable",
        "texdoc" => "texdoc",
        "plausexog" => "plausexog",
        "hdfe" => "hdfe",
        "marginscontplot2" => "marginscontplot2",
        _ => return Some(low),
    };
    Some(extra.to_string())
}

/// Harvest frequency-ranked missing SSC package candidates strictly from Dev-bucket
/// `missing_ssc_package` records in `qual_path` (`qualification.json`).
///
/// Enforces the Blind Sealed Hold-Out firewall fail-closed: refuses empty salts and skips EVERY
/// record whose DOI hashes to [`Split::HoldOut`] without inspecting its `missing_command_hint`.
pub fn harvest_dev_missing_ssc_packages(qual_path: &Path) -> Result<Vec<(String, usize)>, String> {
    let raw = std::fs::read_to_string(qual_path)
        .map_err(|e| format!("failed to read {}: {e}", qual_path.display()))?;
    let report: QualificationReport =
        serde_json::from_str(&raw).map_err(|e| format!("corrupt {}: {e}", qual_path.display()))?;
    let salt = report.partition.salt.as_str();
    if salt.trim().is_empty() {
        return Err("FIREWALL VIOLATION: qualification.json has empty partition salt".into());
    }
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for rec in &report.records {
        // Strict firewall: NEVER inspect Hold-Out-bucket records (qualified or unqualified).
        if assign_split(&rec.doi, salt) != Split::Dev {
            continue;
        }
        if rec.category != StataQualCategory::MissingSscPackage {
            continue;
        }
        if let Some(hint) = &rec.missing_command_hint
            && let Some(pkg) = map_missing_command_to_ssc_package(hint)
        {
            *counts.entry(pkg).or_insert(0usize) += 1;
        }
    }
    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(ranked)
}

/// Build the deduplicated target package list: explicit packages if given, else Dev qualification
/// feedback-loop harvested missing packages merged with Tier A census top SSC packages and
/// [`TOP_CURATED_SSC_PACKAGES`], returning `(selected, truncated)` at `cfg.top_n`.
#[must_use]
pub fn resolve_stage_package_list_with_truncated(
    cfg: &StageSscConfig,
) -> (Vec<String>, Vec<String>) {
    let mut seen = BTreeSet::new();
    let mut list = Vec::new();
    let mut push_pkg = |raw: &str| {
        let low = raw.trim().to_ascii_lowercase();
        if !low.is_empty()
            && low.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            && seen.insert(low.clone())
        {
            list.push(low);
        }
    };

    if !cfg.explicit_packages.is_empty() {
        for p in &cfg.explicit_packages {
            push_pkg(p);
        }
        return (list, Vec::new());
    }

    if let Some(qual_path) = &cfg.qualification_report
        && let Ok(harvested) = harvest_dev_missing_ssc_packages(qual_path)
    {
        for (pkg, _count) in harvested {
            push_pkg(&pkg);
        }
    }
    if let Some(census_path) = &cfg.census_report
        && let Ok(raw) = std::fs::read_to_string(census_path)
        && let Ok(report) = serde_json::from_str::<TierACensusReport>(&raw)
    {
        for (pkg, _count) in &report.top_ssc_packages {
            push_pkg(pkg);
        }
    }
    for &pkg in TOP_CURATED_SSC_PACKAGES {
        push_pkg(pkg);
    }
    let truncated = if list.len() > cfg.top_n {
        list.split_off(cfg.top_n)
    } else {
        Vec::new()
    };
    (list, truncated)
}

/// Build the deduplicated target package list: explicit packages if given, else Dev qualification
/// feedback-loop harvested missing packages merged with Tier A census top SSC packages and
/// [`TOP_CURATED_SSC_PACKAGES`], truncated to `top_n`.
#[must_use]
pub fn resolve_stage_package_list(cfg: &StageSscConfig) -> Vec<String> {
    resolve_stage_package_list_with_truncated(cfg).0
}

/// Stage a non-companion SSC package using Rustata's clean-room `.mata` / pinned GitHub
/// pure-source fallback, never downloading or writing `.mlib`/`.mo`/`.plugin` files.
fn try_stage_pure_mata_fallback(
    pkg: &str,
    ssc_plus_dir: &Path,
    replace: bool,
) -> Result<(), rustata_kernel::session::SessionError> {
    let mut session = StataSession::new(ssc_plus_dir);
    session.set_ado_sysdirs(AdoSysdirs {
        personal: None,
        plus: Some(ssc_plus_dir.to_path_buf()),
        oldplace: None,
    });
    let cmd = if replace {
        format!("install {pkg}, replace")
    } else {
        format!("install {pkg}")
    };
    exec_ssc(&mut session, &cmd)
}

/// Build an HTTP client for pure-source package staging with per-hop redirect validation
/// blocking StataCorp hosts, HTTPS downgrades, and private/loopback targets unless `allow_loopback`.
fn stage_http_client(allow_loopback: bool) -> Result<Client, String> {
    let policy = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 5 {
            return attempt.error("too many redirects");
        }
        if !is_allowed_stage_url(attempt.url().as_str(), allow_loopback) {
            return attempt.error("refusing redirect to disallowed or StataCorp host");
        }
        attempt.follow()
    });
    Client::builder()
        .user_agent(STAGE_USER_AGENT)
        .timeout(Duration::from_secs(20))
        .redirect(policy)
        .build()
        .map_err(|e| format!("failed to build staging HTTP client: {e}"))
}

fn parse_stage_host_norm(url: &reqwest::Url) -> Option<String> {
    let raw = url.host_str()?;
    let trimmed = raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw)
        .trim_end_matches('.')
        .to_ascii_lowercase();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn is_non_public_v4_stage(v4: std::net::Ipv4Addr) -> bool {
    let o = v4.octets();
    let is_cgnat = o[0] == 100 && (o[1] & 0xc0) == 64;
    let is_ietf_protocol = o[0] == 192 && o[1] == 0 && o[2] == 0;
    let is_benchmark = o[0] == 198 && (o[1] == 18 || o[1] == 19);
    let is_doc = (o[0] == 192 && o[1] == 0 && o[2] == 2)
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113);
    let is_reserved = o[0] >= 240 || o[0] == 0;
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || is_cgnat
        || is_ietf_protocol
        || is_benchmark
        || is_doc
        || is_reserved
}

fn is_private_or_loopback_host(host: &str) -> bool {
    if host == "localhost" || host.ends_with(".localhost") || host == "::1" {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => is_non_public_v4_stage(v4),
            std::net::IpAddr::V6(v6) => {
                if let Some(v4) = v6.to_ipv4_mapped() {
                    return is_non_public_v4_stage(v4);
                }
                let segs = v6.segments();
                if segs[0..6] == [0, 0, 0, 0, 0, 0] && (segs[6] != 0 || segs[7] > 1) {
                    let v4 = std::net::Ipv4Addr::new(
                        (segs[6] >> 8) as u8,
                        (segs[6] & 0xff) as u8,
                        (segs[7] >> 8) as u8,
                        (segs[7] & 0xff) as u8,
                    );
                    return is_non_public_v4_stage(v4);
                }
                let is_6to4 = segs[0] == 0x2002;
                let is_nat64 = segs[0] == 0x0064
                    && segs[1] == 0xff9b
                    && (segs[2..6] == [0, 0, 0, 0] || segs[2] == 0x0001);
                let is_site_local = (segs[0] & 0xffc0) == 0xfec0;
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    || is_6to4
                    || is_nat64
                    || is_site_local
                    || (segs[0] & 0xfe00) == 0xfc00
                    || (segs[0] & 0xffc0) == 0xfe80
            }
        };
    }
    false
}

fn is_forbidden_statacorp_host(host: &str) -> bool {
    host == "stata.com"
        || host.ends_with(".stata.com")
        || host == "stata-press.com"
        || host.ends_with(".stata-press.com")
}

/// Validate a staging package URL using `reqwest::Url`, blocking StataCorp hosts (including
/// trailing-dot forms such as `www.stata.com.`), userinfo smuggling, non-public/CGNAT/mapped-IPv6
/// targets (when `!allow_loopback`), and non-HTTPS schemes (except Boston College RePEc SSC HTTP).
#[must_use]
pub fn is_allowed_stage_url(url: &str, allow_loopback: bool) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(host) = parse_stage_host_norm(&parsed) else {
        return false;
    };
    if is_forbidden_statacorp_host(&host) {
        return false;
    }
    if !allow_loopback && is_private_or_loopback_host(&host) {
        return false;
    }
    if parsed.scheme() == "https" {
        return true;
    }
    if parsed.scheme() == "http" {
        let is_bc_ssc = host == "fmwww.bc.edu"
            && (parsed.port().is_none() || parsed.port() == Some(80))
            && (parsed.path().eq_ignore_ascii_case("/repec/bocode")
                || parsed
                    .path()
                    .to_ascii_lowercase()
                    .starts_with("/repec/bocode/"));
        if is_bc_ssc {
            return true;
        }
        if allow_loopback {
            let is_loopback = host == "localhost"
                || host.ends_with(".localhost")
                || host
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback());
            return is_loopback;
        }
    }
    false
}

fn fetch_bytes_capped(
    client: &Client,
    url: &str,
    max_bytes: usize,
    allow_loopback: bool,
) -> Result<Vec<u8>, (i32, String)> {
    if !is_allowed_stage_url(url, allow_loopback) {
        return Err((
            199,
            format!("refusing disallowed or StataCorp package URL: {url}"),
        ));
    }
    let resp = client.get(url).send().map_err(|e| {
        let mut is_disallowed = e.is_redirect();
        let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(&e);
        while let Some(err) = cur {
            if err.to_string().contains("disallowed or StataCorp") {
                is_disallowed = true;
                break;
            }
            cur = err.source();
        }
        if is_disallowed {
            (199, format!("refusing redirect to disallowed host: {url}"))
        } else {
            (631, format!("network error fetching {url}: {e}"))
        }
    })?;
    let final_url = resp.url().as_str().to_string();
    if !is_allowed_stage_url(&final_url, allow_loopback) {
        return Err((
            199,
            format!("refusing redirect to disallowed host: {final_url}"),
        ));
    }
    let status = resp.status().as_u16();
    if status == 404 {
        return Err((601, format!("remote file not found: {url}")));
    }
    if !resp.status().is_success() {
        return Err((677, format!("HTTP {status} fetching {url}")));
    }
    let mut buf = Vec::new();
    let mut limited = resp.take((max_bytes as u64).saturating_add(1));
    limited
        .read_to_end(&mut buf)
        .map_err(|e| (677, format!("read error fetching {url}: {e}")))?;
    if buf.len() > max_bytes {
        return Err((
            610,
            format!("remote file {url} exceeds size cap ({max_bytes} bytes)"),
        ));
    }
    Ok(buf)
}

fn is_safe_flat_basename(file: &str) -> bool {
    if file.is_empty() || file == "." || file == ".." || file.len() > 128 {
        return false;
    }
    if file.contains(['/', '\\', ':', '\0']) || file.chars().any(char::is_control) {
        return false;
    }
    !file.to_ascii_lowercase().ends_with(".rustata-mlib")
}

fn ext_lower(file: &str) -> Option<String> {
    Path::new(file)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

/// Official Stata built-in `.ado` basenames that vintage SSC/STB packages MUST NEVER shadow inside
/// `<root>/ssc-plus/` (which is mounted ahead of `BASE` via `adopath ++`):
/// - `meta.ado`: bundled by vintage 1998 `metatrim.pkg`, which shadows Stata 16–19's official
///   `meta` suite (`meta set`, `meta summarize`, `meta forestplot`, etc.) and Rustata's native
///   `meta` implementation.
pub const BLOCKED_OFFICIAL_STATA_SHADOW_ADOS: &[&str] = &["meta.ado"];

const OFFICIAL_SHADOW_REFUSAL_MARKER: &str = "shadows an official Stata built-in command";

fn normalized_shadow_ado_basename(file: &str) -> String {
    let unquoted = file.trim().trim_matches('"').trim().trim_end_matches('.');
    unquoted
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

fn is_blocked_official_shadow_ado(file: &str) -> bool {
    let base = normalized_shadow_ado_basename(file);
    BLOCKED_OFFICIAL_STATA_SHADOW_ADOS
        .iter()
        .any(|blocked| base == *blocked)
}

fn scan_lines_for_blocked_shadow_ado<'a>(lines: impl Iterator<Item = &'a str>) -> Option<String> {
    for raw_line in lines {
        let line = raw_line.trim();
        let Some(tag) = line.chars().next() else {
            continue;
        };
        let after_tag = &line[tag.len_utf8()..];
        if !after_tag.is_empty() && !after_tag.starts_with([' ', '\t']) {
            continue;
        }
        let rest = after_tag.trim();
        if matches!(tag, 'f' | 'F') && !rest.is_empty() {
            let base = normalized_shadow_ado_basename(rest);
            if BLOCKED_OFFICIAL_STATA_SHADOW_ADOS
                .iter()
                .any(|blocked| base == *blocked)
            {
                return Some(base);
            }
        }
    }
    None
}

/// Inspect raw `.pkg` bytes (`f`/`F` member directives) for any member whose basename shadows a
/// protected official Stata built-in `.ado` in [`BLOCKED_OFFICIAL_STATA_SHADOW_ADOS`].
///
/// Intentionally scans BOTH raw LF/CRLF lines (matching `pkg_mirror::parse_pkg_file`) and
/// bare-CR normalized lines (matching `stage_normalized_remote_pkg`), and never stops at `'e'`,
/// so no line-ending or quoting divergence can smuggle a shadowed `.ado` past pre-flight.
fn find_blocked_official_shadow_ado_in_pkg(raw_pkg_bytes: &[u8]) -> Option<String> {
    let raw_lossy = String::from_utf8_lossy(raw_pkg_bytes);
    let raw_text = raw_lossy.strip_prefix('\u{feff}').unwrap_or(&raw_lossy);
    if let Some(hit) = scan_lines_for_blocked_shadow_ado(raw_text.lines()) {
        return Some(hit);
    }
    let norm_text = normalize_pkg_line_endings(raw_text);
    scan_lines_for_blocked_shadow_ado(norm_text.lines())
}

/// Sweep `ssc_plus_dir` (root and depth-1 letter subdirectories) for any already-staged `.ado`
/// matching [`BLOCKED_OFFICIAL_STATA_SHADOW_ADOS`], returning sorted relative paths (e.g.
/// `["m/meta.ado"]`).
#[must_use]
pub fn find_staged_blocked_official_shadow_ados(ssc_plus_dir: &Path) -> Vec<String> {
    let mut hits = BTreeSet::new();
    let Ok(root_entries) = std::fs::read_dir(ssc_plus_dir) else {
        return Vec::new();
    };
    for entry in root_entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if let Ok(sub_entries) = std::fs::read_dir(&path) {
                for sub in sub_entries.flatten() {
                    let sub_path = sub.path();
                    if sub_path.is_file() {
                        let sub_name = sub.file_name().to_string_lossy().into_owned();
                        if is_blocked_official_shadow_ado(&sub_name) {
                            hits.insert(format!("{name}/{sub_name}"));
                        }
                    }
                }
            }
        } else if path.is_file() && is_blocked_official_shadow_ado(&name) {
            hits.insert(name);
        }
    }
    hits.into_iter().collect()
}

fn is_hard_native_bin(file: &str) -> bool {
    let trimmed = file.trim().trim_end_matches('.');
    is_hard_native_binary(file) || is_hard_native_binary(trimmed)
}

fn is_mata_bin(file: &str) -> bool {
    let trimmed = file.trim().trim_end_matches('.');
    is_mata_binary(file) || is_mata_binary(trimmed)
}

fn is_mata_src(file: &str) -> bool {
    let low = file.trim().trim_end_matches('.').to_ascii_lowercase();
    low.ends_with(".mata") || low.ends_with("_source.sthlp")
}

fn is_optional_non_code_member(file: &str) -> bool {
    if is_mata_src(file) {
        return false;
    }
    matches!(
        ext_lower(file).as_deref(),
        Some("do" | "dta" | "hlp" | "sthlp" | "pdf" | "txt" | "csv" | "xlsx" | "xls")
    )
}

fn contains_statacorp_org_token(low: &str) -> bool {
    if low.contains("statacorp")
        || low.contains("stata corporation")
        || low.contains("@stata.com")
        || low.contains("@@stata.com")
    {
        return true;
    }
    // Word-bounded match for "stata corp" / "stata corp." / "stata corp,".
    let bytes = low.as_bytes();
    let needle = b"stata corp";
    if bytes.len() < needle.len() {
        return false;
    }
    for start in 0..=bytes.len() - needle.len() {
        if &bytes[start..start + needle.len()] == needle {
            let before_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
            let after_idx = start + needle.len();
            let after_ok = after_idx == bytes.len() || !bytes[after_idx].is_ascii_alphanumeric();
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

fn is_author_header_line(trimmed_low: &str) -> bool {
    if trimmed_low.starts_with("author:")
        || trimmed_low.starts_with("authors:")
        || trimmed_low.starts_with("support:")
        || trimmed_low.starts_with("maintainer:")
        || trimmed_low.contains("author:")
        || trimmed_low.contains("authors:")
        || trimmed_low.contains("support:")
        || trimmed_low.starts_with("written by ")
        || trimmed_low.starts_with("written by\t")
        || trimmed_low.starts_with("authored by ")
        || trimmed_low.starts_with("authored by\t")
    {
        return true;
    }
    trimmed_low
        .strip_prefix("by")
        .is_some_and(|rest| rest.starts_with(char::is_whitespace))
}

fn is_non_author_section_line(trimmed_low: &str) -> bool {
    trimmed_low.starts_with("kw:")
        || trimmed_low.starts_with("requires:")
        || trimmed_low.starts_with("distribution-date:")
        || trimmed_low.starts_with("version:")
        || trimmed_low.starts_with("after installation")
        || trimmed_low.starts_with("see help")
}

fn looks_like_comparative_prose(low: &str) -> bool {
    low.contains("inspired by")
        || low.contains("similar to")
        || low.contains("compatible with")
        || low.contains("wrapper for")
        || low.contains("extension of")
        || low.contains("alternative to")
        || low.contains("thanks to")
        || low.contains("acknowledg")
        || low.contains("reference manual")
        || low.contains("user's guide")
        || low.contains("users guide")
        || low.contains("stata manual")
        || low.contains("base manual")
        || low.contains("statacorp default")
        || low.contains("statacorp official")
        || low.contains("official stata")
}

/// Clean-room authorship check on `.pkg` description lines: refuse any package authored by
/// StataCorp (including multi-line `Author:` / `Authors:` / `by\t` / `Written by` / `Support:`
/// blocks, affiliation lines without `by`, `Stata Corp.`, `StataCorp LP`, `Stata Corporation`,
/// `StataCorp, College Station`, `Name / StataCorp`, or `@stata.com` addresses) while allowing
/// harmless comparative/citation/acknowledgment lines.
#[must_use]
pub fn has_statacorp_author_description(descriptions: &[String]) -> bool {
    let mut in_author_block = false;
    for line in descriptions {
        let low = line.to_ascii_lowercase();
        let trimmed = low.trim();
        if trimmed.contains("@stata.com") || trimmed.contains("@@stata.com") {
            return true;
        }
        if trimmed.is_empty() || is_non_author_section_line(trimmed) {
            in_author_block = false;
            continue;
        }
        if is_author_header_line(trimmed) {
            in_author_block = true;
            // Explicit author/support headers are NEVER exempted by comparative or thanks prose
            // (e.g. `Author: David M. Drukker, StataCorp, with thanks to ...` MUST be refused).
            if contains_statacorp_org_token(trimmed) {
                return true;
            }
            continue;
        }
        if in_author_block {
            if trimmed.starts_with("thanks to") || trimmed.starts_with("acknowledg") {
                in_author_block = false;
                continue;
            }
            if contains_statacorp_org_token(trimmed) {
                return true;
            }
            continue;
        }
        // Outside an explicit `Author:` / `by` header: still catch direct affiliation lines
        // such as `David M. Drukker, Stata Corporation`, `StataCorp, College Station`,
        // `Jane Doe / StataCorp`, or `Written by X of StataCorp` when not comparative/citation prose.
        if !looks_like_comparative_prose(trimmed)
            && (trimmed == "statacorp"
                || trimmed == "stata corp"
                || trimmed.starts_with("statacorp,")
                || trimmed.starts_with("stata corp,")
                || trimmed.starts_with("stata corp.,")
                || trimmed.contains("stata corporation")
                || trimmed.contains("statacorp lp")
                || trimmed.contains("statacorp llc")
                || trimmed.contains("stata corp.")
                || trimmed.contains(", statacorp")
                || trimmed.contains(", stata corp")
                || trimmed.contains("- statacorp")
                || trimmed.contains("- stata corp")
                || trimmed.contains("/ statacorp")
                || trimmed.contains("/ stata corp")
                || trimmed.contains("(statacorp)")
                || trimmed.contains("(stata corp")
                || trimmed.contains("written by ") && contains_statacorp_org_token(trimmed))
        {
            return true;
        }
    }
    false
}

/// Extract `d` description lines from raw `.pkg` text (handling LF, CRLF, and bare-CR endings).
fn extract_pkg_descriptions(raw_pkg_bytes: &[u8]) -> Vec<String> {
    let raw_text = String::from_utf8_lossy(raw_pkg_bytes);
    let norm_text = normalize_pkg_line_endings(&raw_text);
    let mut descriptions = Vec::new();
    for raw_line in norm_text.lines() {
        let line = raw_line.trim();
        let Some(tag) = line.chars().next() else {
            continue;
        };
        let after_tag = &line[tag.len_utf8()..];
        if !after_tag.is_empty() && !after_tag.starts_with([' ', '\t']) {
            continue;
        }
        let rest = after_tag.trim();
        match tag {
            'e' if rest.is_empty() => break,
            'd' => {
                let clean: String = rest.chars().filter(|c| !c.is_control()).collect();
                descriptions.push(clean);
            }
            _ => {}
        }
    }
    descriptions
}

enum SscPreFlightOutcome {
    CleanOnSsc,
    NotFoundOnSsc,
    RefusedStataCorp,
    RefusedOfficialShadow(String),
}

/// Pre-flight validation on the remote SSC `.pkg` descriptor BEFORE calling
/// `stage_live_ssc_package`:
/// 1. Refuses StataCorp-authored SSC packages (e.g. `nnmatch`, `overid`, `shp2dta`) for clean-room
///    compliance before any `.ado` member is downloaded.
/// 2. Refuses packages shipping a member in [`BLOCKED_OFFICIAL_STATA_SHADOW_ADOS`] (e.g.
///    `metatrim` shipping `meta.ado`) before any member is downloaded or staged ahead of `BASE`.
///
/// Returns `Ok(SscPreFlightOutcome::NotFoundOnSsc)` ONLY when SSC returns HTTP 404 (`r(601)`) so
/// the caller skips `stage_live_ssc_package` and checks verified non-SSC extra sources directly
/// (which enforce the same checks inside `stage_normalized_remote_pkg`). Fails closed on ALL
/// transient/non-404 errors (e.g. HTTP 403/429/500/503 or network failure) so no flaky request can
/// ever bypass pre-flight validation.
fn check_ssc_descriptor_pre_flight(
    client: &Client,
    pkg: &str,
    base_url_override: Option<&str>,
) -> Result<SscPreFlightOutcome, (i32, String)> {
    let letter = ssc_initial_letter(pkg);
    let pkg_bytes = if let Some(base) = base_url_override {
        let url = format!("{}/{letter}/{pkg}.pkg", base.trim_end_matches('/'));
        match fetch_bytes_capped(client, &url, MAX_PKG_FILE_BYTES, true) {
            Ok(b) => Some(b),
            Err((601, _)) => None,
            Err(err) => return Err(err),
        }
    } else {
        let https_url = format!(
            "{}/{letter}/{pkg}.pkg",
            DEFAULT_SSC_BASE_URL.trim_end_matches('/')
        );
        match fetch_bytes_capped(client, &https_url, MAX_PKG_FILE_BYTES, false) {
            Ok(b) => Some(b),
            Err((601, _)) => None,
            Err((631, _)) => {
                let http_url = format!(
                    "{}/{letter}/{pkg}.pkg",
                    SSC_FALLBACK_HTTP_BASE_URL.trim_end_matches('/')
                );
                match fetch_bytes_capped(client, &http_url, MAX_PKG_FILE_BYTES, false) {
                    Ok(b) => Some(b),
                    Err((601, _)) => None,
                    Err(err) => return Err(err),
                }
            }
            Err(err) => return Err(err),
        }
    };
    let Some(bytes) = pkg_bytes else {
        return Ok(SscPreFlightOutcome::NotFoundOnSsc);
    };
    let descriptions = extract_pkg_descriptions(&bytes);
    if has_statacorp_author_description(&descriptions) {
        return Ok(SscPreFlightOutcome::RefusedStataCorp);
    }
    if let Some(shadowed) = find_blocked_official_shadow_ado_in_pkg(&bytes) {
        return Ok(SscPreFlightOutcome::RefusedOfficialShadow(format!(
            "{pkg}: refused — SSC package ships `{shadowed}` which {OFFICIAL_SHADOW_REFUSAL_MARKER}"
        )));
    }
    Ok(SscPreFlightOutcome::CleanOnSsc)
}

/// Atomically rewrite the temporary `from(<tmp_dir>)` origin recorded by `exec_net` inside
/// `<ssc_plus_dir>/stata.trk` to the canonical remote `origin_url` and record a durable
/// `d Normalized-Origin: <origin_url>` line so package provenance survives after the disposable
/// staging directory is deleted.
fn rewrite_ledger_origin_for_package(
    ssc_plus_dir: &Path,
    canonical_pkg: &str,
    temp_from: &str,
    origin_url: &str,
) -> Result<(), (i32, String)> {
    let trk_path = ssc_plus_dir.join(LEDGER_FILE);
    let raw = std::fs::read_to_string(&trk_path)
        .map_err(|e| (603, format!("failed reading {}: {e}", trk_path.display())))?;
    let target_pkg_line = format!("n {}.pkg", canonical_pkg.to_ascii_lowercase());
    let temp_norm = temp_from.trim().trim_end_matches('/');
    let temp_canon = std::fs::canonicalize(temp_from)
        .ok()
        .and_then(|p| p.to_str().map(|s| s.trim_end_matches('/').to_string()));
    let matches_temp = |candidate: &str| {
        let c = candidate.trim().trim_end_matches('/');
        c == temp_norm || temp_canon.as_deref() == Some(c)
    };
    let mut out = String::with_capacity(raw.len() + origin_url.len() * 2);
    let mut block: Vec<&str> = Vec::new();
    let mut updated_any = false;
    let mut flush_block = |blk: &mut Vec<&str>, out: &mut String| {
        let matches_pkg = blk
            .iter()
            .any(|l| l.trim().to_ascii_lowercase() == target_pkg_line);
        let has_norm_origin = blk
            .iter()
            .any(|l| l.trim().starts_with("d Normalized-Origin:"));
        for line in blk.iter() {
            if matches_pkg {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("S ")
                    && matches_temp(rest)
                {
                    out.push_str(&format!("S {origin_url}\n"));
                    updated_any = true;
                    continue;
                }
                if let Some(rest) = trimmed.strip_prefix("d Source: ")
                    && matches_temp(rest)
                {
                    out.push_str(&format!("d Source: {origin_url}\n"));
                    if !has_norm_origin {
                        out.push_str(&format!("d Normalized-Origin: {origin_url}\n"));
                    }
                    updated_any = true;
                    continue;
                }
            }
            out.push_str(line);
            out.push('\n');
        }
        blk.clear();
    };
    for line in raw.lines() {
        block.push(line);
        if line.trim() == "e" {
            flush_block(&mut block, &mut out);
        }
    }
    if !block.is_empty() {
        flush_block(&mut block, &mut out);
    }
    if !updated_any {
        return Err((
            603,
            format!(
                "failed rewriting temporary staging origin for `{canonical_pkg}` in {}",
                trk_path.display()
            ),
        ));
    }
    let tmp_trk = ssc_plus_dir.join(format!(".stata.trk.{}.tmp", std::process::id()));
    std::fs::write(&tmp_trk, out)
        .map_err(|e| (603, format!("failed writing {}: {e}", tmp_trk.display())))?;
    std::fs::rename(&tmp_trk, &trk_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_trk);
        (603, format!("failed replacing {}: {e}", trk_path.display()))
    })?;
    Ok(())
}

fn ssc_initial_letter(file: &str) -> String {
    file.chars()
        .next()
        .map(|c| {
            let low = c.to_ascii_lowercase();
            if low.is_ascii_alphabetic() {
                low.to_string()
            } else {
                "_".to_string()
            }
        })
        .unwrap_or_else(|| "_".to_string())
}

fn fetch_member_with_ssc_fallback(
    client: &Client,
    base: &str,
    remote_rel: &str,
    basename: &str,
    ssc_letter_dir: Option<&str>,
    allow_loopback: bool,
) -> Result<Option<Vec<u8>>, (i32, String)> {
    let primary_url = format!("{base}/{remote_rel}");
    match fetch_bytes_capped(client, &primary_url, MAX_MEMBER_BYTES, allow_loopback) {
        Ok(bytes) => Ok(Some(bytes)),
        Err((601, err_msg)) if ssc_letter_dir.is_some() => {
            // Some upstream SSC `.pkg` files mistype a sibling letter directory (e.g. `metan.pkg`
            // lists `../f/leeflang2008.dta` while SSC hosts it at `l/leeflang2008.dta`).
            let canonical_rel = format!("{}/{basename}", ssc_initial_letter(basename));
            if canonical_rel != remote_rel {
                let fallback_url = format!("{base}/{canonical_rel}");
                if let Ok(bytes) =
                    fetch_bytes_capped(client, &fallback_url, MAX_MEMBER_BYTES, allow_loopback)
                {
                    return Ok(Some(bytes));
                }
            }
            // Skip broken upstream example/doc members (e.g. `xtdhcoint_examples.do` 404) while
            // still failing closed on any missing executable `.ado`/`.mata`/`.scheme` file.
            if is_optional_non_code_member(basename) {
                return Ok(None);
            }
            Err((601, err_msg))
        }
        Err(other) => Err(other),
    }
}

/// Normalize classic-Mac (`\r`-only) and CRLF (`\r\n`) line endings in `.pkg` text to `\n`.
#[must_use]
pub fn normalize_pkg_line_endings(raw: &str) -> String {
    raw.replace("\r\n", "\n").replace('\r', "\n")
}

/// Validate a member path from a `.pkg` file and resolve it to `(remote_relative_url_path, basename)`.
///
/// When `ssc_letter_dir` is `Some(letter)`, canonical single-character SSC sibling paths
/// (`../<letter-or-_>/<basename>`, e.g. `../f/leeflang2008.dta` in `metan.pkg`) are allowed
/// without requiring the sibling directory letter to match the file's initial character, while
/// strictly blocking multi-level traversal, absolute paths, and unsafe filenames.
pub fn resolve_normalized_pkg_member(
    raw_path: &str,
    ssc_letter_dir: Option<&str>,
) -> Result<(String, String), (i32, String)> {
    if raw_path.chars().any(char::is_control) {
        return Err((
            198,
            format!("member path {raw_path:?} contains control chars"),
        ));
    }
    let normalized = raw_path.trim().trim_matches('"').replace('\\', "/");
    let cleaned = normalized.strip_prefix("./").unwrap_or(&normalized);
    if cleaned.is_empty() || cleaned.starts_with('/') {
        return Err((198, format!("invalid member path {raw_path:?}")));
    }
    if let Some(pkg_letter) = ssc_letter_dir {
        if let Some(after) = cleaned.strip_prefix("../") {
            let Some((dir, file)) = after.split_once('/') else {
                return Err((198, format!("invalid SSC sibling path {cleaned:?}")));
            };
            if file.contains('/')
                || dir.len() != 1
                || !(dir.as_bytes()[0].is_ascii_alphabetic() || dir.as_bytes()[0] == b'_')
                || !is_safe_flat_basename(file)
            {
                return Err((198, format!("unsafe SSC sibling member path {cleaned:?}")));
            }
            return Ok((
                format!("{}/{file}", dir.to_ascii_lowercase()),
                file.to_string(),
            ));
        }
        if cleaned
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
        {
            return Err((198, format!("unsafe SSC member path {cleaned:?}")));
        }
        let file = cleaned.rsplit('/').next().unwrap_or(cleaned);
        if !is_safe_flat_basename(file) {
            return Err((198, format!("invalid member filename {file:?}")));
        }
        return Ok((format!("{pkg_letter}/{cleaned}"), file.to_string()));
    }
    if cleaned
        .split('/')
        .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err((198, format!("unsafe relative member path {cleaned:?}")));
    }
    let file = cleaned.rsplit('/').next().unwrap_or(cleaned);
    if !is_safe_flat_basename(file) {
        return Err((198, format!("invalid member filename {file:?}")));
    }
    Ok((cleaned.to_string(), file.to_string()))
}

/// Stage a pure-source package (from SSC with bare-`\r` / sibling-letter `.pkg` hardening, or from
/// a verified Stata Journal / academic / pinned GitHub source) by downloading only verified
/// pure-source members into a disposable local directory, writing a normalized `<pkg>.pkg`, and
/// committing atomically through `pkg_mirror::exec_net` (which enforces clean-room checks,
/// `.mata` -> `.rustata-mlib` compilation, SHA-256 ledger digests, and `stata.trk` atomicity).
#[allow(clippy::too_many_arguments)]
pub fn stage_normalized_remote_pkg(
    client: &Client,
    canonical_pkg: &str,
    origin_base_url: &str,
    remote_pkg_stem: Option<&str>,
    explicit_files: &[&str],
    ssc_letter_dir: Option<&str>,
    ssc_plus_dir: &Path,
    allow_mata_fallback: bool,
    allow_loopback: bool,
    replace: bool,
) -> Result<bool, (i32, String)> {
    let base = origin_base_url.trim_end_matches('/');
    let mut descriptions: Vec<String> = Vec::new();
    let mut member_specs: Vec<(String, String)> = Vec::new();
    let mut skipped_mlibs: Vec<String> = Vec::new();
    let mut origin_pkg_url = base.to_string();

    if let Some(pkg_stem) = remote_pkg_stem {
        let pkg_url = match ssc_letter_dir {
            Some(letter) => format!("{base}/{letter}/{pkg_stem}.pkg"),
            None => format!("{base}/{pkg_stem}.pkg"),
        };
        origin_pkg_url = pkg_url.clone();
        let pkg_bytes = fetch_bytes_capped(client, &pkg_url, MAX_PKG_FILE_BYTES, allow_loopback)?;
        let raw_text = String::from_utf8_lossy(&pkg_bytes);
        let norm_text = normalize_pkg_line_endings(&raw_text);
        let mut seen_basenames: BTreeSet<String> = BTreeSet::new();

        for raw_line in norm_text.lines() {
            let line = raw_line.trim();
            let Some(tag) = line.chars().next() else {
                continue;
            };
            let after_tag = &line[tag.len_utf8()..];
            if !after_tag.is_empty() && !after_tag.starts_with([' ', '\t']) {
                continue;
            }
            let rest = after_tag.trim();
            match tag {
                'e' if rest.is_empty() => break,
                'd' => {
                    let clean: String = rest.chars().filter(|c| !c.is_control()).collect();
                    descriptions.push(clean);
                }
                'g' | 'G' | 'h' => {
                    return Err((
                        199,
                        format!("{canonical_pkg}: platform-specific binary directive refused"),
                    ));
                }
                'f' | 'F' if !rest.is_empty() => {
                    let (remote_rel, basename) =
                        resolve_normalized_pkg_member(rest, ssc_letter_dir)?;
                    if is_hard_native_bin(&basename) || is_hard_native_bin(&remote_rel) {
                        return Err((
                            199,
                            format!("{canonical_pkg}: hard native binary {basename} refused"),
                        ));
                    }
                    if is_mata_bin(&basename) || is_mata_bin(&remote_rel) {
                        if !skipped_mlibs.contains(&basename) {
                            skipped_mlibs.push(basename);
                        }
                        continue;
                    }
                    let key = basename.to_ascii_lowercase();
                    if seen_basenames.insert(key) {
                        member_specs.push((remote_rel, basename));
                    }
                }
                'a' if !rest.is_empty() => {
                    // Reject packages whose ancillary entries include hard native binaries.
                    let (remote_rel, basename) =
                        resolve_normalized_pkg_member(rest, ssc_letter_dir)?;
                    if is_hard_native_bin(&basename) || is_hard_native_bin(&remote_rel) {
                        return Err((
                            199,
                            format!("{canonical_pkg}: ancillary binary {basename} refused"),
                        ));
                    }
                }
                _ => {}
            }
        }
    } else {
        descriptions.push(format!("'{canonical_pkg}': pinned pure-source package"));
        for &rel in explicit_files {
            let (remote_rel, basename) = resolve_normalized_pkg_member(rel, None)?;
            if is_hard_native_bin(&basename) || is_mata_bin(&basename) {
                return Err((
                    199,
                    format!("{canonical_pkg}: binary member {basename} refused"),
                ));
            }
            member_specs.push((remote_rel, basename));
        }
    }

    if has_statacorp_author_description(&descriptions) {
        return Err((
            199,
            format!(
                "{canonical_pkg}: clean-room refusal — package descriptor lists StataCorp authorship"
            ),
        ));
    }

    // When both `remote_pkg_stem` and `explicit_files` are set, keep ONLY the declared allowlisted
    // basenames after full `.pkg` clean-room authorship & binary verification (e.g. omitting
    // colliding sample scripts like `st0318/example.do`). Fail closed if any allowlisted file is
    // absent from the verified `.pkg`.
    if remote_pkg_stem.is_some() && !explicit_files.is_empty() {
        let want: BTreeSet<String> = explicit_files
            .iter()
            .map(|f| f.trim().to_ascii_lowercase())
            .collect();
        member_specs.retain(|(_, basename)| want.contains(&basename.to_ascii_lowercase()));
        let matched: BTreeSet<String> = member_specs
            .iter()
            .map(|(_, basename)| basename.to_ascii_lowercase())
            .collect();
        if matched.len() != want.len() {
            return Err((
                601,
                format!(
                    "{canonical_pkg}: allowlisted member filter matched {}/{} files in .pkg",
                    matched.len(),
                    want.len()
                ),
            ));
        }
    }

    if member_specs.is_empty() {
        if !skipped_mlibs.is_empty() {
            return Err((
                199,
                format!("{canonical_pkg}: opaque compiled Mata binaries only"),
            ));
        }
        return Err((610, format!("{canonical_pkg}.pkg lists no files")));
    }
    for (_, basename) in &member_specs {
        if is_blocked_official_shadow_ado(basename) {
            return Err((
                199,
                format!(
                    "{canonical_pkg}: refused — member `{basename}` {OFFICIAL_SHADOW_REFUSAL_MARKER}"
                ),
            ));
        }
    }
    if member_specs.len().saturating_add(skipped_mlibs.len()) > MAX_PACKAGE_MEMBERS {
        return Err((
            610,
            format!("{canonical_pkg}.pkg exceeds {MAX_PACKAGE_MEMBERS} member limit"),
        ));
    }

    let has_mata_source = member_specs.iter().any(|(_, b)| is_mata_src(b));
    let used_mata_fallback = !skipped_mlibs.is_empty();
    if used_mata_fallback && (!allow_mata_fallback || !has_mata_source) {
        return Err((
            199,
            format!(
                "{canonical_pkg}: compiled Mata binaries ({}) without pure-source .mata fallback",
                skipped_mlibs.join(", ")
            ),
        ));
    }

    let tmp = tempfile::tempdir().map_err(|e| (603, format!("tempdir failed: {e}")))?;
    let mut total_bytes = 0usize;
    let mut pkg_lines = Vec::new();
    pkg_lines.push("v 3".to_string());
    if descriptions.is_empty() {
        pkg_lines.push(format!("d '{canonical_pkg}': pure-source package"));
    } else {
        for d in &descriptions {
            pkg_lines.push(format!("d {d}"));
        }
    }

    let mut downloaded_members = 0usize;
    for (remote_rel, basename) in &member_specs {
        let Some(bytes) = fetch_member_with_ssc_fallback(
            client,
            base,
            remote_rel,
            basename,
            ssc_letter_dir,
            allow_loopback,
        )?
        else {
            continue;
        };
        total_bytes = total_bytes.saturating_add(bytes.len());
        if total_bytes > MAX_PACKAGE_TOTAL_BYTES {
            return Err((
                610,
                format!(
                    "{canonical_pkg}: total package size exceeds {MAX_PACKAGE_TOTAL_BYTES} bytes"
                ),
            ));
        }
        std::fs::write(tmp.path().join(basename), &bytes)
            .map_err(|e| (603, format!("failed writing {basename}: {e}")))?;
        // `F` also installs files that an `f` line leaves out, such as data.
        pkg_lines.push(format!("F {basename}"));
        downloaded_members += 1;
    }
    if downloaded_members == 0 {
        return Err((
            601,
            format!("{canonical_pkg}: no downloadable members found"),
        ));
    }
    // Preserve skipped `.mlib`/`.mo` names ONLY as `.pkg` declarations (never downloading or
    // writing binary bytes) so `pkg_mirror::exec_net` enforces `requires_mata_library = true` and
    // builds a verified `.rustata-mlib` from `.mata` sources, failing closed with `r(199)` if
    // `.mata` yields zero usable definitions.
    for mlib in &skipped_mlibs {
        pkg_lines.push(format!("f {mlib}"));
    }
    pkg_lines.push("e".to_string());

    std::fs::write(
        tmp.path().join(format!("{canonical_pkg}.pkg")),
        pkg_lines.join("\n") + "\n",
    )
    .map_err(|e| (603, format!("failed writing normalized .pkg: {e}")))?;

    let mut session = StataSession::new(ssc_plus_dir);
    session.set_ado_sysdirs(AdoSysdirs {
        personal: None,
        plus: Some(ssc_plus_dir.to_path_buf()),
        oldplace: None,
    });
    let from_str = tmp.path().to_str().ok_or_else(|| {
        (
            603,
            "temporary staging directory path is not valid UTF-8".to_string(),
        )
    })?;
    let cmd = if replace {
        format!("install {canonical_pkg}, from(\"{from_str}\") replace")
    } else {
        format!("install {canonical_pkg}, from(\"{from_str}\")")
    };
    exec_net(&mut session, &cmd).map_err(|e| (e.rc(), e.to_string()))?;
    if let Err(err) =
        rewrite_ledger_origin_for_package(ssc_plus_dir, canonical_pkg, from_str, &origin_pkg_url)
    {
        // Roll back the fresh install so a package is never left staged with an ephemeral `/tmp` origin.
        let _ = exec_ssc(&mut session, &format!("uninstall {canonical_pkg}"));
        return Err(err);
    }
    Ok(used_mata_fallback)
}

/// Try staging an SSC package through the normalized `.pkg` path (trying HTTPS then Boston College
/// HTTP fallback when no override is configured) to handle vintage bare-`\r` `.pkg` files and
/// canonical SSC sibling paths such as `metan`'s `../f/leeflang2008.dta`.
fn try_stage_ssc_normalized(
    client: &Client,
    pkg: &str,
    ssc_plus_dir: &Path,
    base_url_override: Option<&str>,
    allow_mata_fallback: bool,
    replace: bool,
) -> Result<bool, (i32, String)> {
    let letter = pkg
        .chars()
        .next()
        .map(|c| {
            let low = c.to_ascii_lowercase();
            if low.is_ascii_alphabetic() {
                low.to_string()
            } else {
                "_".to_string()
            }
        })
        .unwrap_or_else(|| "_".to_string());
    if let Some(base) = base_url_override {
        return stage_normalized_remote_pkg(
            client,
            pkg,
            base,
            Some(pkg),
            &[],
            Some(&letter),
            ssc_plus_dir,
            allow_mata_fallback,
            true,
            replace,
        );
    }
    match stage_normalized_remote_pkg(
        client,
        pkg,
        DEFAULT_SSC_BASE_URL,
        Some(pkg),
        &[],
        Some(&letter),
        ssc_plus_dir,
        allow_mata_fallback,
        false,
        replace,
    ) {
        Ok(used_mata) => Ok(used_mata),
        Err((631, _)) => stage_normalized_remote_pkg(
            client,
            pkg,
            SSC_FALLBACK_HTTP_BASE_URL,
            Some(pkg),
            &[],
            Some(&letter),
            ssc_plus_dir,
            allow_mata_fallback,
            false,
            replace,
        ),
        Err(other) => Err(other),
    }
}

/// Fail closed if any blocked official Stata shadow `.ado` is already staged on disk.
fn ensure_no_staged_blocked_official_shadow_ados(ssc_plus_dir: &Path) -> Result<(), String> {
    let staged_shadows = find_staged_blocked_official_shadow_ados(ssc_plus_dir);
    if !staged_shadows.is_empty() {
        return Err(format!(
            "blocked official Stata shadow .ado file(s) present in {}: {} — uninstall the offending package before running Crater",
            ssc_plus_dir.display(),
            staged_shadows.join(", ")
        ));
    }
    Ok(())
}

/// Stage pure-source SSC packages into `ssc_plus_dir` using Rustata's live SSC installer,
/// with normalized SSC `.pkg` hardening (bare-`\r` line endings + canonical SSC sibling paths),
/// Pure-source `.mata` / pinned GitHub fallback, and verified Stata Journal / academic /
/// pinned GitHub pure-source resolution when absent from SSC.
pub fn stage_ssc_packages(
    ssc_plus_dir: &Path,
    cfg: &StageSscConfig,
) -> Result<StageSscSummary, String> {
    std::fs::create_dir_all(ssc_plus_dir)
        .map_err(|e| format!("failed to create {}: {e}", ssc_plus_dir.display()))?;
    ensure_no_staged_blocked_official_shadow_ados(ssc_plus_dir)?;
    let http_client = stage_http_client(cfg.base_url_override.is_some())?;
    let existing = list_staged_ssc_packages(ssc_plus_dir);
    let (packages, truncated_candidates) = resolve_stage_package_list_with_truncated(cfg);
    if !truncated_candidates.is_empty() {
        let preview: Vec<&str> = truncated_candidates
            .iter()
            .take(8)
            .map(String::as_str)
            .collect();
        eprintln!(
            "[crater stage-ssc] warning: {} candidate package(s) truncated by --top {} (first: {})",
            truncated_candidates.len(),
            cfg.top_n,
            preview.join(", ")
        );
    }
    let mut summary = StageSscSummary {
        schema_version: 1,
        attempted: packages.len(),
        truncated_candidates,
        ..Default::default()
    };

    for pkg in packages {
        if !cfg.replace && existing.contains(&pkg) {
            summary.already_staged.push(pkg);
            continue;
        }
        let ssc_exists = match check_ssc_descriptor_pre_flight(
            &http_client,
            &pkg,
            cfg.base_url_override.as_deref(),
        ) {
            Ok(SscPreFlightOutcome::CleanOnSsc) => true,
            Ok(SscPreFlightOutcome::NotFoundOnSsc) => false,
            Ok(SscPreFlightOutcome::RefusedStataCorp) => {
                summary.skipped_opaque_binary.push(pkg);
                continue;
            }
            Ok(SscPreFlightOutcome::RefusedOfficialShadow(reason)) => {
                summary.refused_official_shadow.push((pkg, reason));
                continue;
            }
            Err((rc, msg)) => {
                if rc == 199 {
                    summary.skipped_opaque_binary.push(pkg);
                } else {
                    summary.failed.push((pkg, rc, msg));
                }
                continue;
            }
        };
        if !ssc_exists {
            // Absent on SSC (`r(601)`): skip `stage_live_ssc_package` so a flaky 404-then-200
            // mirror can never bypass pre-flight validation, and proceed straight to verified
            // non-SSC extra sources (which enforce the same authorship and shadow checks).
            if cfg.allow_extra_sources
                && cfg.base_url_override.is_none()
                && let Some(extra) = lookup_extra_pure_source_package(&pkg)
            {
                let origin_label = match extra.origin_kind {
                    ExtraPackageOriginKind::StataJournal => "stata_journal",
                    ExtraPackageOriginKind::GitHubPinned => "github_pinned",
                    ExtraPackageOriginKind::AcademicSite => "academic_site",
                };
                match stage_normalized_remote_pkg(
                    &http_client,
                    &pkg,
                    extra.base_url,
                    extra.pkg_file,
                    extra.explicit_files,
                    None,
                    ssc_plus_dir,
                    cfg.allow_mata_source_fallback && !is_native_companion_package(&pkg),
                    false,
                    cfg.replace,
                ) {
                    Ok(used_mata) => {
                        summary.installed.push(pkg.clone());
                        if used_mata {
                            summary.installed_mata_source_fallback.push(pkg.clone());
                        }
                        summary
                            .installed_extra_source
                            .push((pkg, origin_label.to_string()));
                    }
                    Err((erc, emsg)) => {
                        if erc == 199 && emsg.contains(OFFICIAL_SHADOW_REFUSAL_MARKER) {
                            summary.refused_official_shadow.push((pkg, emsg));
                        } else if erc == 199 {
                            summary.skipped_opaque_binary.push(pkg);
                        } else if erc == 601 {
                            summary.not_found.push(pkg);
                        } else {
                            summary.failed.push((pkg, erc, emsg));
                        }
                    }
                }
            } else {
                summary.not_found.push(pkg);
            }
            continue;
        }
        match stage_live_ssc_package(
            &pkg,
            ssc_plus_dir,
            cfg.base_url_override.as_deref(),
            cfg.replace,
        ) {
            Ok(staged) => {
                let shadow_rels: Vec<String> = staged
                    .files_installed
                    .iter()
                    .filter(|rel| is_blocked_official_shadow_ado(rel))
                    .cloned()
                    .collect();
                if !shadow_rels.is_empty() {
                    let mut rollback = StataSession::new(ssc_plus_dir);
                    rollback.set_ado_sysdirs(AdoSysdirs {
                        personal: None,
                        plus: Some(ssc_plus_dir.to_path_buf()),
                        oldplace: None,
                    });
                    let _ = exec_ssc(&mut rollback, &format!("uninstall {pkg}"));
                    for rel in &shadow_rels {
                        let _ = std::fs::remove_file(ssc_plus_dir.join(rel));
                    }
                    summary.refused_official_shadow.push((
                        pkg,
                        format!(
                            "refused post-install — staged `{}` {OFFICIAL_SHADOW_REFUSAL_MARKER}",
                            shadow_rels.join(", ")
                        ),
                    ));
                } else {
                    summary.installed.push(pkg);
                }
            }
            Err(err) => {
                let rc = err.rc();
                // 1. Vintage bare-`\r` SSC `.pkg` files (`r(610)`), non-initial-letter SSC
                //    sibling paths such as `metan` (`r(198)`), or SSC packages whose `.pkg` exists
                //    but references a missing example/doc member (`r(601)` on `member ...`).
                let is_missing_ssc_member = rc == 601 && err.to_string().contains("member ");
                // From a mirror, a compiled library beside its source gets no pinned fallback.
                let is_mirrored_library = rc == 199 && cfg.base_url_override.is_some();
                if matches!(rc, 610 | 198) || is_missing_ssc_member || is_mirrored_library {
                    let allow_mata =
                        cfg.allow_mata_source_fallback && !is_native_companion_package(&pkg);
                    match try_stage_ssc_normalized(
                        &http_client,
                        &pkg,
                        ssc_plus_dir,
                        cfg.base_url_override.as_deref(),
                        allow_mata,
                        cfg.replace,
                    ) {
                        Ok(used_mata) => {
                            summary.installed.push(pkg.clone());
                            if used_mata {
                                summary.installed_mata_source_fallback.push(pkg.clone());
                            }
                            summary
                                .installed_extra_source
                                .push((pkg, "ssc_normalized_pkg".to_string()));
                            continue;
                        }
                        Err((nrc, nmsg)) => {
                            if nrc == 199 && nmsg.contains(OFFICIAL_SHADOW_REFUSAL_MARKER) {
                                summary.refused_official_shadow.push((pkg, nmsg));
                            } else if nrc == 199 {
                                summary.skipped_opaque_binary.push(pkg);
                            } else if nrc == 601 {
                                summary.not_found.push(pkg);
                            } else {
                                summary.failed.push((pkg, nrc, nmsg));
                            }
                            continue;
                        }
                    }
                }
                // 2. Clean-room pure-source `.mata` / pinned GitHub fallback.
                if rc == 199
                    && cfg.allow_mata_source_fallback
                    && cfg.base_url_override.is_none()
                    && !is_native_companion_package(&pkg)
                {
                    match try_stage_pure_mata_fallback(&pkg, ssc_plus_dir, cfg.replace) {
                        Ok(()) => {
                            summary.installed.push(pkg.clone());
                            summary.installed_mata_source_fallback.push(pkg);
                            continue;
                        }
                        Err(fb_err) => {
                            let fb_rc = fb_err.rc();
                            if fb_rc == 199 {
                                summary.skipped_opaque_binary.push(pkg);
                            } else if fb_rc == 601 {
                                summary.not_found.push(pkg);
                            } else {
                                summary.failed.push((pkg, fb_rc, fb_err.to_string()));
                            }
                            continue;
                        }
                    }
                }
                // 3. Verified non-SSC pure-source packages (Stata Journal, Stanford SPost13,
                //    academic sites, immutable commit-pinned GitHub repos).
                if rc == 601
                    && cfg.allow_extra_sources
                    && cfg.base_url_override.is_none()
                    && let Some(extra) = lookup_extra_pure_source_package(&pkg)
                {
                    let origin_label = match extra.origin_kind {
                        ExtraPackageOriginKind::StataJournal => "stata_journal",
                        ExtraPackageOriginKind::GitHubPinned => "github_pinned",
                        ExtraPackageOriginKind::AcademicSite => "academic_site",
                    };
                    match stage_normalized_remote_pkg(
                        &http_client,
                        &pkg,
                        extra.base_url,
                        extra.pkg_file,
                        extra.explicit_files,
                        None,
                        ssc_plus_dir,
                        cfg.allow_mata_source_fallback && !is_native_companion_package(&pkg),
                        false,
                        cfg.replace,
                    ) {
                        Ok(used_mata) => {
                            summary.installed.push(pkg.clone());
                            if used_mata {
                                summary.installed_mata_source_fallback.push(pkg.clone());
                            }
                            summary
                                .installed_extra_source
                                .push((pkg, origin_label.to_string()));
                            continue;
                        }
                        Err((erc, emsg)) => {
                            if erc == 199 && emsg.contains(OFFICIAL_SHADOW_REFUSAL_MARKER) {
                                summary.refused_official_shadow.push((pkg, emsg));
                            } else if erc == 199 {
                                summary.skipped_opaque_binary.push(pkg);
                            } else if erc == 601 {
                                summary.not_found.push(pkg);
                            } else {
                                summary.failed.push((pkg, erc, emsg));
                            }
                            continue;
                        }
                    }
                }
                if rc == 199 {
                    summary.skipped_opaque_binary.push(pkg);
                } else if rc == 601 {
                    summary.not_found.push(pkg);
                } else {
                    summary.failed.push((pkg, rc, err.to_string()));
                }
            }
        }
    }

    ensure_no_staged_blocked_official_shadow_ados(ssc_plus_dir)?;

    summary.staged_origins = list_staged_ssc_origins(ssc_plus_dir);
    let summary_path = ssc_plus_dir.join("stage-ssc-summary.json");
    if let Ok(json) = serde_json::to_string_pretty(&summary) {
        let _ = std::fs::write(summary_path, json);
    }
    Ok(summary)
}

/// Populate the isolated Stata-only `<root>/stata-native-plus/` directory strictly for packages
/// Rustata implements natively ([`STATA_NATIVE_COMPANION_PACKAGES`]) or executes from pure-source
/// `.mata` (verified present in `ssc_plus_dir`).
///
/// Invokes `stata-se` with an isolated temporary `HOME` and `sysdir set PLUS` so `stata-se`
/// fetches its own companion `.ado`/`.mlib` files outside git without ever reading or inspecting
/// third-party binary/Stata source bytes from Rust. NEVER mounted on `rustata-cli`.
pub fn stage_stata_native_plus(
    stata_native_plus_dir: &Path,
    ssc_plus_dir: Option<&Path>,
    explicit_packages: &[String],
    replace: bool,
) -> Result<StageStataNativeSummary, String> {
    ensure_disjoint_plus_dirs(ssc_plus_dir, Some(stata_native_plus_dir))?;
    std::fs::create_dir_all(stata_native_plus_dir)
        .map_err(|e| format!("failed to create {}: {e}", stata_native_plus_dir.display()))?;
    let abs_plus = std::fs::canonicalize(stata_native_plus_dir)
        .unwrap_or_else(|_| stata_native_plus_dir.to_path_buf());
    let abs_plus_str = abs_plus.to_str().ok_or_else(|| {
        format!(
            "stata-native-plus path {} must be valid UTF-8",
            abs_plus.display()
        )
    })?;
    if abs_plus_str.contains(['"', '`', '$', '\n', '\r', ';']) {
        return Err(format!(
            "refusing unsafe stata-native-plus path `{abs_plus_str}` containing Stata metacharacters"
        ));
    }
    let allowed = allowed_stata_native_packages(ssc_plus_dir);

    let targets: Vec<String> = if explicit_packages.is_empty() {
        allowed.iter().cloned().collect()
    } else {
        let mut out = Vec::new();
        for raw in explicit_packages {
            let low = raw.trim().to_ascii_lowercase();
            if !allowed.contains(&low) {
                return Err(format!(
                    "package `{low}` is not in the native-companion or staged-mata allowlist; refusing to stage into stata-native-plus"
                ));
            }
            if !out.contains(&low) {
                out.push(low);
            }
        }
        out
    };

    let existing = list_staged_stata_native_packages(&abs_plus, ssc_plus_dir);
    let mut summary = StageStataNativeSummary {
        schema_version: 1,
        attempted: targets.len(),
        ..Default::default()
    };

    let mut to_install = Vec::new();
    for pkg in &targets {
        if !replace && existing.contains(pkg) {
            summary.already_staged.push(pkg.clone());
        } else {
            to_install.push(pkg.clone());
        }
    }

    if !to_install.is_empty() {
        let tmp = tempfile::tempdir()
            .map_err(|e| format!("failed to create temp dir for stage-stata-native: {e}"))?;
        let home_dir = tmp.path().join("home");
        std::fs::create_dir_all(&home_dir)
            .map_err(|e| format!("failed to create temp HOME: {e}"))?;
        let driver = tmp.path().join("__stage_native.do");
        let mut script = format!("clear all\nset more off\nsysdir set PLUS \"{abs_plus_str}\"\n",);
        for pkg in &to_install {
            if pkg.is_empty()
                || pkg.len() > 32
                || !pkg
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            {
                return Err(format!("refusing invalid package name `{pkg}`"));
            }
            if pkg == "condivreg" {
                script.push_str(
                    "capture noisily net install st0033_2, from(\"https://www.stata-journal.com/software/sj6-3\") replace\n",
                );
            } else if pkg == "grc1leg" {
                script.push_str(
                    "capture noisily net install grc1leg, from(\"https://www.stata.com/users/vwiggins\") replace\n",
                );
            } else {
                script.push_str(&format!("capture noisily ssc install {pkg}, replace\n"));
            }
        }
        std::fs::write(&driver, script)
            .map_err(|e| format!("failed to write {}: {e}", driver.display()))?;

        let status = Command::new("stata-se")
            .args(["-q", "-b", "do", "__stage_native.do"])
            .current_dir(tmp.path())
            .env("HOME", &home_dir)
            .env("XDG_DATA_HOME", &home_dir)
            .env("STATATMP", tmp.path())
            .status()
            .map_err(|e| format!("failed to execute stata-se for stage-stata-native: {e}"))?;
        if !status.success() {
            return Err(format!(
                "stata-se stage-stata-native exited with status {status}"
            ));
        }

        let after = list_staged_stata_native_packages(&abs_plus, ssc_plus_dir);
        for pkg in to_install {
            if after.contains(&pkg) {
                summary.installed.push(pkg);
            } else {
                summary.failed.push(pkg);
            }
        }
    }

    let summary_path = abs_plus.join("stage-stata-native-summary.json");
    if let Ok(json) = serde_json::to_string_pretty(&summary) {
        let _ = std::fs::write(summary_path, json);
    }
    Ok(summary)
}
