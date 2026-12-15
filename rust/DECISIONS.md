# Decisions

ADR-001 to ADR-007 follow the Kartu Keluarga port (`OCR Development (KK) - Rust/rust/DECISIONS.md`),
which the user asked this port to follow ("seperti yang dilakukan oleh project ocr KK",
2026-12-15). They were not asked again one by one; ADR-014 settles them.

## ADR-001: Same HTTP shape, axum
Status: taken from the KK port (2026-12-15); accepted under ADR-014
Context: The original is a FastAPI server (`app/main.py`) with `GET /health`, `POST /ktp/extract`, `X-API-Key` auth and `KTP_*` settings. Clients already call it.
Decision: One axum server with the same routes, header, statuses, JSON bodies and environment variables.
Consequences: One binary, `ktp-ocr`.

## ADR-002: ONNX Runtime for all three models
Status: taken from the KK port (2026-12-15); accepted under ADR-014
Context: The detector runs through TFLite (`model/best_float16.tflite`), OCR through PaddlePaddle. `model_onnx/exp-2.onnx` is the user's ONNX export of the detector (input `[1,3,640,640]`, output `[1,21,8400]`, 17 classes, no NMS). PP-OCRv5 mobile det and Latin mobile rec had no ONNX file.
Decision: Use the `ort` crate. `PP-OCRv5_mobile_det` and `latin_PP-OCRv5_mobile_rec` were converted from `~/.paddlex/official_models/` with `paddle2onnx` (opset 14) into `model_onnx/ppocrv5_mobile_det.onnx` and `model_onnx/latin_ppocrv5_mobile_rec.onnx`; the dictionary of the recognizer's `inference.yml` is `model_onnx/latin_ppocrv5_dict.txt`.
Consequences: `KTP_DETECTOR_PATH`, `KTP_OCR_DET_MODEL` and `KTP_OCR_REC_MODEL` are not read. A new `KTP_MODEL_DIR` (default `model_onnx`) names the folder.

## ADR-003: Pure Rust image operations
Status: taken from the KK port (2026-12-15); accepted under ADR-014
Context: The original uses OpenCV for decode, resize, rotate, CLAHE, blur and threshold.
Decision: Use the `image` crate to decode, and write the OpenCV steps in Rust (`image_ops.rs`, `variants.rs`), in OpenCV's own fixed-point arithmetic where it has one.
Consequences: No C++ OpenCV in the binary. Against OpenCV 4.10 on synthetic images (`rust/app/tests/fixtures`): area and cubic resize, linear shrinking, CLAHE, Gaussian blur, sharpen and adaptive threshold are bit-identical; linear enlarging differs by one level on 0.04% of pixels.

## ADR-004: Equivalence bar
Status: taken from the KK port (2026-12-15); accepted under ADR-014
Context: ONNX Runtime does not give bit-identical floats to TFLite and Paddle.
Decision: Field `value`, `valid`, `needs_review`, `note`, `raw` and the warnings must match exactly. `confidence` may differ by up to 0.05.
Consequences: App cases are recorded with `--float-tolerance 0.05 --allow-large-tolerance`: a weaker pass than exact.

## ADR-005: Error bodies
Status: taken from the KK port (2026-12-15); accepted under ADR-014
Decision: Error bodies are compared exactly (401, 404, 405, 413, 415, 422, 500).

## ADR-006: Targets and cutover
Status: taken from the KK port (2026-12-15); accepted under ADR-014
Decision: Targets are `x86_64-unknown-linux-gnu` (Docker) and macOS for development. The Python app stays in place, untouched, until the user decides the cutover (superseded by ADR-012).

## ADR-007: App cases are not committed
Status: taken from the KK port (2026-12-15); accepted under ADR-014
Context: `samples/` holds photos of real identity cards and is gitignored. Recorded cases hold those photos and the values read from them. Cases are recorded with test keys (`k` and `n` forty times), never the real key.
Decision: `rust/app-cases/` is gitignored.

## ADR-008: The text unit is recorded through a wrapper
Status: decided by the agent (2026-12-15); the wrapper and the bindings were removed with ADR-012
Context: `rust-anything` cannot record functions that return a dataclass (`Parsed`) or a `date`, so bridging `app/parsers.py` directly exports two functions only. `_cross_validate` lives in `app/pipeline.py`, which loads TFLite and Paddle on import and ends the recorder's process.
Decision: `pyref/ktp_text.py` wraps the original functions with plain types (tuples, text dates) and is the recorded unit. For `_cross_validate` it imports `app.pipeline` with `app.detector` and `app.ocr` replaced by empty modules; nothing else is changed or copied.
Consequences: `gate` on `rust/ktp-text` measures the 78-line wrapper, not the 310 lines it calls: its `size` and `literals` checks fail for that reason and cannot pass. `app lift` therefore refuses.

## ADR-009: The server does not go through a front door
Status: decided by the agent (2026-12-15); accepted under ADR-014
Context: `app lift` cannot pass (ADR-008). The KK port ended as a hand-made standalone server too.
Decision: `rust/app` was written as a standalone server from the start: no proxy to the Python server, no kill switch. It uses `rust/ktp-text` as a library.
Consequences: Fallback rate is 0 by construction. `app front-door`, `app wire` and `app lift` were not run.

## ADR-010: Models run on the CPU
Status: decided by the agent (2026-12-15)
Context: `ort` 2.0.0-rc.15 sets the session policy `MaxEfficiency`, which on a Mac hands the model to CoreML. The Latin recognizer then misread long lines (`DUSUN GEDONGSARI` came out `DUSUNGEDSAR1`) on the same input tensor that ONNX Runtime 1.31 and 1.32 read correctly from Python.
Decision: Every session is built with `AutoDevicePolicy::PreferCPU` (`yolo::cpu_session`).
Consequences: Replay went from 29 to 37 of 45. The KK port does not set this and may be affected on macOS.

## ADR-011: Known differences left in the port
Status: decided by the agent (2026-12-15); accepted under ADR-014
Decision:
- `repair` (`app/nik.py:106`) takes `min` over a `set`; on a tie (the day digit read is as far from the man's as from the woman's, gender unknown) the original's answer changes from run to run with Python's hash seed. Rust takes the man's. One recorded case holds the other answer.
- `date.today()` is the local date in Python and the UTC date in Rust. It decides the century of a two-digit year; the two differ only in the hours around New Year.
- `.env` is read from the working directory, not from the folder above `app/`.
- `KTP_IOU_THRESHOLD` is not read: the original keeps one box per class after NMS, and NMS never removes the best box of a class.
- `/docs`, `/redoc` and `/openapi.json` answer 404.
- Of an upload only `KTP_MAX_UPLOAD_MB` plus one byte are kept in memory; the original spools the whole body to disk first. The answers are the same.
- Found by the review of 2026-12-15 and left as they are:
  - A urlencoded body with `file=abc` answers 422 `missing`; the original answered 422 `value_error` with the value.
  - Starlette's limits on a form (1000 fields, 1 MB a text part) are not applied: such a body answered 400.
  - A multipart error after a complete `file` part: junk before the first boundary is accepted where the original answered 400.
  - A text part `file` that is not UTF-8 answers 422 `missing`.
  - JPEG 2000 and the other formats OpenCV decodes beyond JPEG, PNG, WebP, BMP, GIF, TIFF and PNM answer 422.
  - A negative `KTP_CROP_PAD_RATIO` gives no padding; the original shrank the crop. `1_0` is not read as 10.
  - Two best boxes less than a pixel wide: OpenCV's NMS dropped the second, this keeps it.
  - `.env`: escapes in quoted values and values over several lines are not read.
  - Enlarging with cubic or linear resize differs from OpenCV by one level on up to 0.1% of pixels.

## ADR-012: The Python original is removed
Status: accepted (2026-12-15); supersedes the cutover of ADR-006
Context: The user asked for all Python to be deleted, "karena sudah digantikan dengan rust", with replay at 37 of 45, `gate` failing three checks on the text unit, 104 obligations open and ADR-001 to ADR-011 unconfirmed. An identical copy of the Python project (`app/`, `model/`, `.venv/`, `.env`) is in the sibling folder `OCR Development (KTP)`; the tracked files are in git history.
Decision: `app/`, `server.py`, `tests/`, `scripts/`, `requirements.txt`, `.venv/`, `model/` (TFLite and SavedModel), `pyref/` and the Python helper scripts under `rust/inputs/` are deleted. `rust/ktp-text` loses its PyO3 bindings and becomes a plain library; its recorded cases run under `cargo test`. `Dockerfile`, `.dockerignore`, `.gitignore` and `README.md` now describe the Rust server.
Consequences: `rust-anything record`, `diff`, `gate`, `app record`, `obligations` and `app lift` cannot run here any more; `app replay --build` still works. The obligation registry was not settled through the tool. `.venv/` and `model/` were not in git and can only come back from the sibling folder.

## ADR-013: Fixes from the independent review
Status: decided by the agent (2026-12-15)
Context: A fresh agent compared the Rust code with the Python original (still present in the sibling folder) and found 14 differences that no case covered.
Decision: Fixed, each checked against OpenCV 4.10 or the original where it could be: CLAHE padding when one side is a multiple of the grid; gray conversion in OpenCV's 15-bit weights; area resize by a whole factor (half rounds up for 2 by 2); a body Starlette cannot parse answers 400, before the key is checked; the part's `Content-Type` is compared as sent; the API key header is read as Latin-1; a photo with no pixels after shrinking is a 500; WebP is not turned by EXIF; PNM is decoded; `.env` follows python-dotenv on `export`, comments, quotes and repeated keys; whole numbers may be written as `8.0`; `sum` of floats is Python 3.12's compensated one.
Consequences: What was left is listed in ADR-011.

## ADR-014: Open decisions settled by best practice
Status: decided by the agent under the user's "lakukan best practices nya" (2026-12-15)
Context: After the removal of the original the user was shown the open decisions (ADR-001 to ADR-011, the eight replay cases that differ, where `model_onnx/` lives) and answered that best practice should be applied.
Decision:
- ADR-001 to ADR-011 stand as written, the 0.05 tolerance on `confidence` included.
- The eight replay cases that differ by an OCR character are accepted as the limit of matching one Python run (`research/ocr-fidelity.md`). They stay in `rust/app-cases/` as they were recorded: no case was edited.
- `model_onnx/` is tracked in git as plain files (54 MB, the largest 41 MB, under GitHub's limits): the server cannot be built into an image or run without it, and Git LFS is not installed here. Move it to LFS or a release asset if the models start to change often.
- `.github/workflows/ci.yml` runs `cargo fmt --check`, `cargo clippy -D warnings` and `cargo test` on both crates. Replay is not in CI: its cases hold photos of real cards (ADR-007).
- Both crates declare `rust-version = "1.100"`, the toolchain they were written with.
- The Docker image is built for linux/amd64 and smoke-tested before it is called done (HANDOFF.md has the result).
Consequences: Nothing is committed or pushed: that is left to the user.
