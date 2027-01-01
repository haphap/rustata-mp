//! `browse`, `edit` and `doedit`: the commands that open a window of Stata.
//!
//! The kernel has no windows. A host that has some says so with
//! [`StataSession::set_shows_windows`] and collects what was asked for with
//! [`StataSession::take_window_requests`]. In any other session the commands print a note and the
//! do-file goes on, as in Stata with its windows. (Black-box StataNow/SE 19.5: the console version
//! stops at each of them with r(199).)
//!
//! Black-box Stata 19.5: a user's program or `.ado` file with one of these names runs instead, so
//! the dispatcher asks here last.

use std::path::PathBuf;

use crate::commands::{
    eval_row_mask, extract_if_in, parse_options, resolve_varlist, split_options,
};
use crate::runtime::ado_loader::clean_room_source_check;
use crate::runtime::control_flow::{find_do_file, split_filename};
use crate::session::{PathAccess, SessionError, StataSession};

/// The files that the do-file editor of a host opens.
const EDITOR_EXTENSIONS: [&str; 3] = ["do", "ado", "doh"];

/// What a command asked the host to show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WindowRequest {
    /// `browse` and `edit`: the dataset.
    Data {
        /// The first variable of the variable list, if there was one.
        variable: Option<String>,
        /// The first observation (from 1) that `if` and `in` select, if there was one.
        observation: Option<usize>,
        /// Show value labels, and not the numbers behind them (`nolabel`).
        value_labels: bool,
    },
    /// `doedit`: the do-file editor, with this file if one was named.
    Editor { path: Option<PathBuf> },
}

/// What the session remembers about the windows of its host.
#[derive(Debug, Clone, Default)]
pub(crate) struct Windows {
    shown: bool,
    /// The last request for each window.
    data: Option<WindowRequest>,
    editor: Option<WindowRequest>,
}

impl StataSession {
    /// Says that the host shows what [`Self::take_window_requests`] returns.
    pub fn set_shows_windows(&mut self, shown: bool) {
        self.data_glue_state_mut().windows.shown = shown;
    }

    /// The windows asked for since the last call, each at most once with its last request.
    pub fn take_window_requests(&mut self) -> Vec<WindowRequest> {
        let windows = &self.data_glue_state().windows;
        if windows.data.is_none() && windows.editor.is_none() {
            return Vec::new();
        }
        let windows = &mut self.data_glue_state_mut().windows;
        [windows.data.take(), windows.editor.take()]
            .into_iter()
            .flatten()
            .collect()
    }
}

/// Runs `word` if it is one of the commands of this module; `false` if it is not.
pub(crate) fn exec_window_command(
    session: &mut StataSession,
    word: &str,
    rest: &str,
) -> Result<bool, SessionError> {
    match window_command(word) {
        Some("browse") => exec_browse(session, rest, false)?,
        Some("edit") => exec_browse(session, rest, true)?,
        Some(_) => exec_doedit(session, rest)?,
        None => return Ok(false),
    }
    Ok(true)
}

/// The full name of the command of this module that `word` names or shortens.
fn window_command(word: &str) -> Option<&'static str> {
    [("browse", 2), ("edit", 2), ("doedit", 4)]
        .into_iter()
        .find(|&(full, min)| word.len() >= min && full.starts_with(word))
        .map(|(full, _)| full)
}

/// Whether [`exec_window_command`] runs `word`.
pub(crate) fn opens_window(word: &str) -> bool {
    window_command(word).is_some()
}

/// `browse|edit [varlist] [if] [in] [, nolabel]`
fn exec_browse(session: &mut StataSession, rest: &str, edit: bool) -> Result<(), SessionError> {
    let (main, options) = split_options(rest);
    let mut value_labels = true;
    for option in parse_options(options)? {
        if option.arg.is_none() && super::opt_is(&option.raw_name, "nolabel", 3) {
            value_labels = false;
        } else {
            return Err(SessionError::option_not_allowed(&option.raw_name));
        }
    }
    let (names, condition, range) = extract_if_in(main)?;
    let variable = if names.is_empty() {
        None
    } else {
        let mut variables = resolve_varlist(session.dataset(), &names, false)?;
        (!variables.is_empty()).then(|| variables.swap_remove(0))
    };
    let mut matches = 0;
    let mut observation = None;
    let some_rows = condition.is_some() || range.is_some();
    if some_rows {
        let rows = eval_row_mask(session, condition.as_deref(), range.as_ref())?;
        matches = rows.iter().filter(|&&selected| selected).count();
        observation = rows.iter().position(|&selected| selected);
        observation = observation.map(|row| row + 1);
    }

    let command = if edit { "edit" } else { "browse" };
    if !session.data_glue_state().windows.shown {
        session.write_output_line(&format!(
            "note: {command} skipped; there is no data browser here."
        ));
        return Ok(());
    }
    if some_rows && observation.is_none() {
        // The keyboard stays where the condition can be corrected.
        session.write_output_line("note: no observations match; the data browser stays as it is.");
        return Ok(());
    }
    // The data browser has the whole dataset. Whoever asked for a part of it is told where it went.
    let row = observation.map(|row| match matches {
        1 => format!("observation {row} (the only match)"),
        _ => format!("observation {row} (first of {matches} matches)"),
    });
    let place: Vec<String> = variable.iter().cloned().chain(row).collect();
    if !place.is_empty() {
        session.write_output_line(&format!("note: went to {}.", place.join(", ")));
        session.write_output_line("note: the data browser always shows the whole dataset.");
    }
    if edit {
        session.write_output_line(
            "note: the data browser is read-only; use replace to change values.",
        );
    }
    session.data_glue_state_mut().windows.data = Some(WindowRequest::Data {
        variable,
        observation,
        value_labels,
    });
    Ok(())
}

/// `path` as [`find_do_file`] gave it, if the editor may open it. Refused are files of other types
/// and those that only commands may read: the temporary files of a confined session.
fn editor_path(session: &StataSession, path: PathBuf) -> Result<PathBuf, SessionError> {
    let extension = path.extension().unwrap_or_default().to_string_lossy();
    if !EDITOR_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()) {
        let name = path.file_name().unwrap_or_default().display();
        return Err(SessionError::runtime(
            198,
            format!("doedit opens .do, .ado and .doh files, not {name}"),
        ));
    }
    let denied = |reason: String| SessionError::runtime(603, reason);
    if let Some(files) = session.memory_fs() {
        let path = files.resolve_workspace(&path);
        return path.map_err(|err| denied(err.to_string()));
    }
    let path = session
        .workspace_policy()
        .authorize(&path, PathAccess::Read)
        .map_err(|err| denied(err.to_string()))?;
    if !path.is_file() {
        return Err(SessionError::runtime(
            601,
            format!("{} is not a file", path.display()),
        ));
    }
    // A link may lead into a Stata installation.
    let real = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    for path in [&path, &real] {
        clean_room_source_check(path).map_err(|err| denied(err.to_string()))?;
    }
    Ok(path)
}

/// `doedit [filename]`: the file is found as `do` finds it.
fn exec_doedit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    if !session.data_glue_state().windows.shown {
        session.write_output_line("note: doedit skipped; there is no Do-file Editor here.");
        return Ok(());
    }
    let (name, more) = split_filename(rest);
    if !more.trim().is_empty() {
        return Err(SessionError::syntax(format!(
            "{} not allowed; use quotes around a file name with spaces",
            more.trim()
        )));
    }
    let path = if name.is_empty() {
        None
    } else {
        Some(editor_path(session, find_do_file(session, &name)?)?)
    };
    session.data_glue_state_mut().windows.editor = Some(WindowRequest::Editor { path });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(shown: bool) -> (tempfile::TempDir, StataSession) {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        session.set_shows_windows(shown);
        session
            .run_script("set obs 4\ngenerate x = _n\ngenerate yy = 2\n")
            .unwrap();
        session.take_output();
        (folder, session)
    }

    fn data(variable: Option<&str>, observation: Option<usize>) -> WindowRequest {
        WindowRequest::Data {
            variable: variable.map(str::to_string),
            observation,
            value_labels: true,
        }
    }

    #[test]
    fn a_host_with_windows_is_told_what_to_show() {
        let (folder, mut session) = session(true);
        std::fs::write(folder.path().join("my file.do"), "display 1\n").unwrap();
        for (line, expected) in [
            ("browse", data(None, None)),
            ("br", data(None, None)),
            ("edit", data(None, None)),
            ("ed y", data(Some("yy"), None)),
            ("browse yy x", data(Some("yy"), None)),
            ("quietly browse x-yy if x > 2", data(Some("x"), Some(3))),
            ("browse in 2/3", data(None, Some(2))),
            ("doedit", WindowRequest::Editor { path: None }),
        ] {
            session.run_script(line).unwrap();
            assert_eq!(session.take_window_requests(), [expected], "{line}");
            assert_eq!(session.take_window_requests(), [], "{line}");
        }
        session.run_script("browse, nolabel").unwrap();
        assert!(matches!(
            session.take_window_requests()[..],
            [WindowRequest::Data {
                value_labels: false,
                ..
            }]
        ));
        session.run_script("doed \"my file\"").unwrap();
        let [WindowRequest::Editor { path: Some(path) }] = &session.take_window_requests()[..]
        else {
            panic!("no file");
        };
        assert!(path.ends_with("my file.do"), "{}", path.display());
    }

    #[test]
    fn each_window_opens_once_with_its_last_request() {
        let (_folder, mut session) = session(true);
        session
            .run_script("forvalues i = 1/3 {\n browse in `i'\n}\ndoedit\nbrowse x\n")
            .unwrap();
        assert_eq!(
            session.take_window_requests(),
            [data(Some("x"), None), WindowRequest::Editor { path: None }]
        );
    }

    #[test]
    fn what_was_asked_for_in_part_is_explained() {
        let (_folder, mut session) = session(true);
        for (line, output) in [
            ("browse", ""),
            (
                "browse yy",
                "note: went to yy.\n\
                 note: the data browser always shows the whole dataset.\n",
            ),
            (
                "browse if x == 3",
                "note: went to observation 3 (the only match).\n\
                 note: the data browser always shows the whole dataset.\n",
            ),
            (
                "browse yy if x > 1",
                "note: went to yy, observation 2 (first of 3 matches).\n\
                 note: the data browser always shows the whole dataset.\n",
            ),
            (
                "edit",
                "note: the data browser is read-only; use replace to change values.\n",
            ),
        ] {
            session.run_script(line).unwrap();
            assert_eq!(session.take_output(), output, "{line}");
            assert_eq!(session.take_window_requests().len(), 1, "{line}");
        }
        // Nothing to see: the window stays shut and the keyboard where it is.
        session.run_script("browse yy if x == 9").unwrap();
        let note = "note: no observations match; the data browser stays as it is.\n";
        assert_eq!(session.take_output(), note);
        assert_eq!(session.take_window_requests(), []);
    }

    #[test]
    fn without_windows_the_script_goes_on() {
        let (_folder, mut session) = session(false);
        for line in [
            "browse",
            "br x if x > 1",
            "edit",
            "doedit",
            "doedit missing.do",
        ] {
            session
                .run_script(&format!("{line}\nscalar done = 1\n"))
                .unwrap();
            assert!(session.take_output().contains(" skipped; "), "{line}");
            assert_eq!(session.take_window_requests(), [], "{line}");
        }
    }

    #[test]
    fn mistakes_are_errors() {
        for shown in [true, false] {
            let (_folder, mut session) = session(shown);
            for (line, rc) in [
                ("browse nosuch", 111),
                ("browse x if nosuch > 1", 111),
                ("browse x, nosuch", 198),
                ("browse x, NOLABEL", 198),
                ("b", 199),
                ("doe", 199),
                ("Browse", 199),
            ] {
                assert_eq!(session.run_script(line).unwrap_err().rc(), rc, "{line}");
                assert_eq!(session.take_window_requests(), [], "{line}");
            }
        }
        let (folder, mut session) = session(true);
        std::fs::create_dir(folder.path().join("folder.do")).unwrap();
        std::fs::write(folder.path().join("notes.txt"), "a note\n").unwrap();
        for (line, rc) in [
            ("doedit missing", 601),
            ("doedit folder.do", 601),
            ("doedit notes.txt", 198),
            ("doedit a.do b.do", 198),
        ] {
            assert_eq!(session.run_script(line).unwrap_err().rc(), rc, "{line}");
            assert_eq!(session.take_window_requests(), [], "{line}");
        }
    }

    #[test]
    fn a_program_or_an_ado_file_of_that_name_runs_instead() {
        for word in ["browse", "br", "edit", "ed", "doedit"] {
            let (folder, mut session) = session(true);
            let program = format!("program {word}\n display \"mine `0'\"\nend\n");
            session.run_script(&program).unwrap();
            session.run_script(&format!("{word} a b")).unwrap();
            assert_eq!(session.take_output(), "mine a b\n", "{word}");
            session.run_script(&format!("program drop {word}")).unwrap();

            std::fs::write(folder.path().join(format!("{word}.ado")), program).unwrap();
            session.run_script(&format!("{word} c")).unwrap();
            assert_eq!(session.take_output(), "mine c\n", "{word}");
            assert_eq!(session.take_window_requests(), [], "{word}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn doedit_stays_out_of_what_do_may_not_read() {
        use crate::session::WorkspaceRootPolicy;
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.do"), "display 1\n").unwrap();
        // A Stata installation is told by its files.
        let stata = outside.path().join("stata19");
        std::fs::create_dir_all(stata.join("ado/base/r")).unwrap();
        for file in ["stata.lic", "isstata.190", "ado/base/r/regress.do"] {
            std::fs::write(stata.join(file), "x\n").unwrap();
        }

        let (folder, mut open) = session(true);
        let link = folder.path().join("link.do");
        std::os::unix::fs::symlink(stata.join("ado/base/r/regress.do"), &link).unwrap();
        let inside = stata.join("ado/base/r/regress.do");
        for path in [inside.display().to_string(), "link.do".to_string()] {
            for command in ["do", "doedit"] {
                let line = format!("{command} \"{path}\"");
                assert_eq!(open.run_script(&line).unwrap_err().rc(), 603, "{line}");
            }
        }
        assert_eq!(open.take_window_requests(), []);

        let (folder, mut confined) = session(true);
        std::os::unix::fs::symlink(
            outside.path().join("secret.do"),
            folder.path().join("link.do"),
        )
        .unwrap();
        confined.set_workspace_policy(WorkspaceRootPolicy::confined(folder.path()).unwrap());
        let secret = outside.path().join("secret.do").display().to_string();
        for path in [secret.as_str(), "link.do", "../secret.do"] {
            let rc = |command: &str, session: &mut StataSession| {
                session
                    .run_script(&format!("{command} \"{path}\""))
                    .unwrap_err()
                    .rc()
            };
            assert_eq!(
                rc("doedit", &mut confined),
                rc("do", &mut confined),
                "{path}"
            );
        }
        assert_eq!(confined.take_window_requests(), []);
    }
}
