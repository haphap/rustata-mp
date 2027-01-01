/**
 * Privacy-preserving telemetry emitter for the Rustata workbench UI (`ui/`).
 *
 * Transport routing:
 * - Desktop (`isTauriRuntime()`): routes exclusively through Tauri IPC (`rustata_telemetry_emit`)
 *   so the WebView CSP (`connect-src: 'self' ipc: http://ipc.localhost`) stays 100% locked with
 *   zero outbound WebView network calls.
 * - Browser WASM (`/play` on `rustata.org`): posts sanitized JSON to same-origin `/ingest/capture/`
 *   ONLY when `<meta name="rustata-posthog-key" content="phc_...">` is present (injected
 *   by the website).
 *   The browser keeps the random ID of these reports, except in Europe, where it lasts until the
 *   page is closed.
 * - `rustata-cli serve` & unit tests: completely dormant (zero network traffic).
 *
 * Strict privacy contract:
 * NEVER transmits `.do` source text, command arguments, file paths/names, variable names,
 * macro values, cell values, console text, regression tables, or raw email addresses.
 */

import commandNames from "../data/commandNames.generated.json";
import { isTauriRuntime } from "../protocol/tauri";
import { maybeInEurope } from "./region";

export type WorkbenchTelemetryEvent =
  | "workbench_loaded"
  | "command_executed"
  | "dataset_opened"
  | "export_clicked"
  | "cancel_clicked"
  | "workbench_exception";

export type TelemetryPrimitive = string | number | boolean | null;
export type TelemetryProps = Record<string, TelemetryPrimitive | undefined>;

export interface DesktopTelemetryState {
  enabled: boolean;
  env_disabled: boolean;
  notice_dismissed: boolean;
  configured: boolean;
}

const APP_VERSION = "0.2.0-beta.11";
const ANON_STORAGE_KEY = "rustata.telemetry.anon_id";

/**
 * The only words of an error message that are sent. Same text as `DIAGNOSTIC_WORDS` in
 * `crates/rustata-app/src/telemetry.rs`; a test of that crate compares the two.
 */
const DIAGNOSTIC_WORDS = new Set(
  `
  a abort aborted aborterror access after allocate allowed already an and argument array as at
  attempted attempting be because been before bounds buffer but by call can cannot closed completed
  connection constructor could create defined denied destructure directory does domexception
  dynamically element end error evaluating exceeded execute executed exhausted exist exists expected
  failed fetch file files folder for found from function has import imported importing in
  initialization input instance invalid is it iterable json larger length limit list load loading
  loop maximum memory minified mismatch missing module must near network networkerror no not
  notallowederror notfounderror notifications null number object of on open operation or os out
  outside parameter parse path permission promise properties property quotaexceedederror rangeerror
  react read reading recursion referenceerror rejection request requested resizeobserver resolves
  resource response root save script securityerror setting signal signature size stack string such
  syntaxerror than that the this timed timeout to token too type typeerror unable uncaught undefined
  undelivered unexpected unhandled unreachable unsupported use user valid value was wasm when while
  window with without worker workspace write
  `
    .trim()
    .split(/\s+/),
);
/** A word of letters and the punctuation around it. */
const WORD_RE = /^["'`()[\]{},;:.!?]*([A-Za-z]+)["'`()[\]{},;:.!?]*$/;
/** The number of a React production error, which stands for its message. */
const REACT_CODE_RE = /^#\d{1,4};?$/;
const REDACTED = "<redacted>";

/**
 * The properties whose text is a code the workbench chose, not a message. Text under any other
 * key is scrubbed. Same list as in `crates/rustata-app/src/telemetry.rs`.
 */
const CODE_KEYS = new Set([
  "command_verb",
  "error_category",
  "error_type",
  "failed_command",
  "format",
  "kind",
  "n_obs_bucket",
  "n_vars_bucket",
  "source",
  "surface",
  "theme",
]);
const CODE_RE = /^[A-Za-z0-9_+-]{1,64}$/;

const FORBIDDEN_KEYS = new Set([
  "email",
  "raw_email",
  "user_email",
  "code",
  "do_source",
  "source_text",
  "command_args",
  "command_text",
  "raw_command",
  "file_path",
  "filepath",
  "filename",
  "file_name",
  "varname",
  "var_name",
  "variable_name",
  "column_name",
  "cell_value",
  "stdout",
  "stderr",
  "console_text",
  "output_text",
  "token",
  "api_key",
  "password",
  "secret",
]);

/**
 * `quietly`, `capture` and `noisily`; and `by varlist:` and `xi:` with their options, which without
 * the colon are commands themselves. A colon in brackets of any kind does not end them.
 */
const PREFIX_RE =
  /^(?:(?:qui|quie|quiet|quietl|quietly|cap|capt|captu|captur|capture|noi|nois|noisi|noisil|noisily)(?=[\s:]|$)\s*:?|(?:by|bys|byso|bysor|bysort|xi(?=\s*[,:]))\b[^:()[{]*(?:\([^:()]*\)[^:()[{]*)*:)\s*/i;
/** A name in the place of a command. In `income = 5` it is a variable, and a comment can hide the `=`. */
const VERB_RE = /^[a-z_][a-z0-9_]{0,31}(?=[\s,:;]|$)(?!\s*(?:=|\/\*))/i;
/** `#delimit ;`, which starts with a sign like `!`, the other spelling of `shell`. */
const DELIMIT_RE = /^#\s*d(?:e|el|eli|elim|elimi|elimit)?(?=[\s;]|$)/i;

/** Public commands of Stata and its add-ons, also those that Rustata lacks, and their short forms. */
const COMMAND_NAMES = new Set(commandNames.names);
const FULL_NAMES = new Map(Object.entries(commandNames.fullNames));

/**
 * The full name of the command (e.g., `"regress"` for `reg`), or `"other"` if the word in its place
 * is not a public command name: it can be a variable or the user's own program. Several lines are a
 * `"script"`, because a comment can continue on the next line, and nothing but comment lines is
 * `"empty"`. Never returns text from arguments, comments or strings.
 */
export function extractCommandVerb(code: string): string {
  const lines = code
    .split(/\r\n?|\n/)
    .map((line) => line.trim())
    .filter((line) => line !== "");
  if (lines.every((line) => /^(?:\*|\/\/)/.test(line))) return "empty";
  if (lines.length > 1) return "script";

  // Comments nest, and strings and macros hold colons, so nothing after the first of them counts.
  let stmt = lines[0].replace(/(\/[*/]|["`])[^]*/, "$1");
  for (let prefix; (prefix = PREFIX_RE.exec(stmt)); ) stmt = stmt.slice(prefix[0].length);
  if (stmt.startsWith("!")) return "shell";
  if (DELIMIT_RE.test(stmt)) return "delimit";
  const verb = VERB_RE.exec(stmt)?.[0].toLowerCase() ?? "other";
  return FULL_NAMES.get(verb) ?? (COMMAND_NAMES.has(verb) ? verb : "other");
}

/** Runs of several commands, for which `command_verb` doesn't say which one stopped them. */
const RUNS_OF_COMMANDS = new Set(["script", "do", "run", "include"]);

/**
 * The commands a report names: the one that `code` runs, and for several lines or a do-file that
 * stopped with an error also the one that stopped them. `failed` is that command as the engine
 * read it. Both go through {@link extractCommandVerb}.
 */
export function reportedCommands(
  code: string,
  failed?: { command?: string | null } | null,
): { command_verb: string; failed_command?: string } {
  const command_verb = extractCommandVerb(code);
  if (!failed || !RUNS_OF_COMMANDS.has(command_verb)) return { command_verb };
  return { command_verb, failed_command: failed.command ? extractCommandVerb(failed.command) : "other" };
}

/** Bucket dataset observation or variable counts so exact dataset fingerprints are never sent. */
export function bucketCount(n: number | null | undefined): string {
  if (typeof n !== "number" || !Number.isFinite(n) || n <= 0) return "0";
  if (n <= 100) return "1-100";
  if (n <= 1_000) return "101-1k";
  if (n <= 10_000) return "1k-10k";
  if (n <= 100_000) return "10k-100k";
  if (n <= 1_000_000) return "100k-1m";
  return "1m+";
}

/**
 * Reduce an error message to the words in `DIAGNOSTIC_WORDS`; each run of other words becomes
 * `<redacted>`. A file name can hold spaces and quotes or be a plain word, so nothing in the text
 * tells where one starts or ends: `file Smith Family.dta not found` is sent as
 * `file <redacted> not found`. The number in `Minified React error #185` is kept too.
 *
 * `scrub_text` in `crates/rustata-app/src/telemetry.rs` follows the same rules.
 */
export function scrubErrorText(message: string, maxLen = 160): string {
  const kept: string[] = [];
  let length = -1;
  for (const word of message.split(/[\s\u0085]+/)) {
    if (word === "") continue;
    const known =
      DIAGNOSTIC_WORDS.has(WORD_RE.exec(word)?.[1].toLowerCase() ?? "") ||
      (REACT_CODE_RE.test(word) && kept.slice(-3).join(" ") === "Minified React error");
    if (!known && kept.at(-1) === REDACTED) continue;
    const next = known ? word : REDACTED;
    length += 1 + next.length;
    if (length > maxLen) break;
    kept.push(next);
  }
  return kept.join(" ");
}

export function sanitizeTelemetryProps(props: TelemetryProps = {}): Record<string, TelemetryPrimitive> {
  const out: Record<string, TelemetryPrimitive> = {};
  for (const [rawKey, rawValue] of Object.entries(props)) {
    if (rawValue === undefined) continue;
    const key = rawKey.trim();
    const lower = key.toLowerCase();
    if (!key || FORBIDDEN_KEYS.has(lower)) continue;
    if (/email|password|secret|token|stdout|stderr|do_source|file_path|cell_value/.test(lower)) {
      continue;
    }
    if (typeof rawValue === "string") {
      const isCode = CODE_KEYS.has(key) && CODE_RE.test(rawValue);
      out[key] = isCode ? rawValue : scrubErrorText(rawValue);
    } else if (typeof rawValue === "number") {
      out[key] = Number.isFinite(rawValue) ? rawValue : null;
    } else if (typeof rawValue === "boolean" || rawValue === null) {
      out[key] = rawValue;
    }
  }
  return out;
}

function getWasmMetaPostHogKey(): string {
  if (typeof document === "undefined") return "";
  const el = document.querySelector<HTMLMetaElement>('meta[name="rustata-posthog-key"]');
  const val = el?.content?.trim() ?? "";
  return /^phc_[A-Za-z0-9_-]{8,128}$/.test(val) ? val : "";
}

function randomAnonId(): string {
  return typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? `anon_${crypto.randomUUID()}`
    : `anon_${Math.random().toString(36).slice(2)}${Date.now().toString(36)}`;
}

/** The ID for as long as the page is open, where the browser mustn't or can't keep it. */
let pageAnonId: string | undefined;

/**
 * Removes an ID that an earlier visit to the playground or the website left, where the browser
 * mustn't keep one. Both use the same key and the same rule.
 */
function dropAnonIdInEurope(): void {
  if (!maybeInEurope()) return;
  try {
    window.localStorage.removeItem(ANON_STORAGE_KEY);
  } catch {
    // Storage is blocked. An ID in it can't be removed, but it isn't read or sent either.
  }
}

function getOrCreateAnonId(): string {
  if (maybeInEurope()) return (pageAnonId ??= randomAnonId());
  try {
    const existing = window.localStorage.getItem(ANON_STORAGE_KEY);
    if (existing && /^anon_[A-Za-z0-9_-]{8,64}$/.test(existing)) {
      return existing;
    }
    const created = randomAnonId();
    window.localStorage.setItem(ANON_STORAGE_KEY, created);
    return created;
  } catch {
    return (pageAnonId ??= randomAnonId());
  }
}

async function invokeTauri<T>(command: string, args?: Record<string, unknown>): Promise<T | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<T>(command, args);
  } catch {
    return null;
  }
}

export async function getDesktopTelemetryState(): Promise<DesktopTelemetryState | null> {
  return invokeTauri<DesktopTelemetryState>("rustata_telemetry_state");
}

export async function setDesktopTelemetryState(patch: {
  enabled?: boolean;
  noticeDismissed?: boolean;
}): Promise<DesktopTelemetryState | null> {
  return invokeTauri<DesktopTelemetryState>("rustata_telemetry_set", {
    enabled: patch.enabled,
    noticeDismissed: patch.noticeDismissed,
  });
}

export function emitWorkbenchTelemetry(
  event: WorkbenchTelemetryEvent,
  surface: "wasm" | "desktop" | "serve",
  props: TelemetryProps = {},
  opts: { wasmKeyOverride?: string; fetchImpl?: typeof fetch } = {},
): void {
  const cleanProps = {
    surface,
    app_version: APP_VERSION,
    $process_person_profile: false,
    ...sanitizeTelemetryProps(props),
  };

  if (surface === "desktop" && isTauriRuntime()) {
    void invokeTauri("rustata_telemetry_emit", {
      event,
      properties: cleanProps,
    });
    return;
  }

  if (surface !== "wasm") {
    // `rustata-cli serve` and test runs stay 100% offline.
    return;
  }

  // First done for `workbench_loaded`, when the playground starts, and also without a key.
  dropAnonIdInEurope();

  const apiKey = opts.wasmKeyOverride ?? getWasmMetaPostHogKey();
  if (!apiKey) return;
  const fetchImpl = opts.fetchImpl ?? (typeof fetch === "function" ? fetch : undefined);
  if (!fetchImpl) return;

  try {
    void fetchImpl("/ingest/capture/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        api_key: apiKey,
        event,
        distinct_id: getOrCreateAnonId(),
        properties: cleanProps,
        timestamp: new Date().toISOString(),
      }),
      keepalive: true,
    }).catch(() => {});
  } catch {
    // Telemetry must never interrupt interactive work.
  }
}
