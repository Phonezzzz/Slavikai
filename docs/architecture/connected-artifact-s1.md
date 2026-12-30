# Connected S1 qualified artifact lane

Optional operator-only device process configuration: `process.artifact` has
`script`, `script_sha256`, exact `argv` (starts `python <script>`), one
`input_path`, one root-level hidden non-secret `output_path` (.jsonl/.json/.txt)
and `timeout_seconds` 30..45. The default has no artifact capability. This is
not an extension installer, generic shell, arbitrary model script, or general
append service.

Observe uses no arguments, returns the exact profile digest, command, script
digest, paths, input digest, output digest (null if absent) and at most 4096
bytes of declared non-secret output. Execute accepts exact repeated
`profile_sha256`, `command`, `input_path`, `output_path`,
`expected_input_sha256`, `expected_output_sha256: null`; no other fields.
Approval must bind the same immutable intent. Device verifies script bytes at
admission and projects only script and input into the qualified rootless
bounded stage. A script may generate only the declared output. The original
project inode remains stable. The stage must be settled, the input/source
snapshot unchanged, output non-executable bounded UTF-8, and output absent.
Publication uses a private, fsynced temporary inode and fd-relative no-clobber
link, then directory fsync and independent re-capture. Cancellation before
publication denies it; uncertainty after link remains unknown. Ordinary writes
and Git staging cannot target the hidden output. Tests project that output out;
fixed Git metadata commands may observe it, never publish regular file changes.

Device operation ledger reserves the exact UUID/digest before work and persists
the verified result before sending it. An ACK lost after published link is
recovered by exact receipt lookup, never automatic retry. Crash between link
and durable receipt stays unknown and fenced, even if output can be observed
locally by the operator. Existing output refuses a new UUID too. This slice
does not authorize replacement or append to an existing artifact. The
private-root model does not protect against a malicious same-UID local owner;
detected concurrent changes after publication remain unknown. No production
or live rootless qualification is implied by fd-level unit tests.
