# Handoff (2026-12-15)

Read `MAP.md` first, then `DECISIONS.md`.

## Where the port stands
- The Python original was deleted on the user's instruction (ADR-012). The tracked files are
  in git history; `.venv/` and `model/` exist only in the sibling folder `OCR Development (KTP)`.
- `rust/app` (binary `ktp-ocr`) is a standalone Rust server: no fallback, no Python.
- `rust/ktp-text` is a plain Rust library. What the Python functions returned for 6,647 inputs
  is kept in `cases.jsonl` and checked by `cargo test`: 6,646 match, one is the original's own
  run-to-run difference (ADR-011).
- `rust/app-cases/` holds what the Python server answered to 45 requests (not in git). The Rust
  server matches 37; the eight others differ by an OCR character
  (`research/ocr-fidelity.md`, `app-cases/replay-report.md`).
- The last `gate` on the text unit failed three checks, and `obligations --check` listed 104
  blockers, none waived, attested or bound. Neither can be run again.
- An independent review found 14 differences; ADR-013 lists the ones fixed, ADR-011 the rest.
- No decision of ADR-001 to ADR-011 has been confirmed by the user.

## Commands
```sh
cd rust/ktp-text && cargo test
cd rust/app && cargo build --release && cargo test --release
# from the repository root; needs model_onnx/ and, for replay, rust/app-cases/
KTP_API_KEY=<32+ characters> rust/app/target/release/ktp-ocr      # listens on PORT, default 8000
rust/app/target/release/ktp-ocr detect <image>                    # the detector's boxes
rust/app/target/release/ktp-ocr ocr <image>                       # the OCR's lines of one crop
rust-anything app replay . --build 'sh -c "KTP_API_KEY=kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk KTP_API_KEY_NEXT=nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn exec rust/app/target/release/ktp-ocr"'
```

## Measured (macOS arm64, three sample photos, warm, before Python was removed)
- Python: 1.23 s a request, 1.14 GB resident. Rust: 0.26 s a request, 0.67 GB resident.

## Docker (2026-12-15)
- `docker build --platform linux/amd64 -t ktp-ocr .` builds: 96 MB. On `rust:1-bookworm` the
  link fails (`undefined symbol: __isoc23_strtoull`): ONNX Runtime's binaries need glibc 2.38,
  so both stages are Debian trixie.
- Run under emulation on this Mac: `/health` 200, no key 401, the healthcheck `healthy`, user
  `app`, 586 MiB. On the three sample photos it answers as the native build does: `ktp2` and
  `ktp3` match the Python recording, `ktp1` differs in the same two fields.
- Not run on real amd64 hardware.

## Not done
- Nothing is committed.
- The fixes of ADR-013 to the HTTP layer and the settings have unit tests and hand checks with
  `curl`, but no recorded case: the original was gone when they were made.
