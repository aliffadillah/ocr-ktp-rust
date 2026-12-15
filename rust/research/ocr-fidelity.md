# How close the Rust reader is to the Python one

Measured on 2026-12-15, macOS arm64. Python: PaddleOCR 3.8.0, PaddlePaddle 3.3.1, OpenCV 4.10.0
(what `.venv` holds; `requirements.txt` names 5.1), ai-edge-litert 2.4.1. Rust: ONNX Runtime
1.31.0 through `ort` 2.0.0-rc.15. The OCR code and its notes come from the KK port
(`OCR Development (KK) - Rust/rust/research/ocr-fidelity.md`); this file adds what is new here.

## Stage by stage

| Stage | Check | Result |
|---|---|---|
| ONNX conversion (rec) | the same input tensor through Paddle inference and `latin_ppocrv5_mobile_rec.onnx`, widths 320 to 800 | largest difference 1.1e-5, same text |
| Execution device | `ort`'s default policy against the CPU | CoreML misreads long lines; fixed (ADR-010) |
| Detector | `ktp-ocr detect samples/ktp1.png` against `FieldDetector.detect` | 17 of 17 fields found by both; 6 of 68 box corners differ by one pixel; scores within 0.0002 |
| Recognition | Paddle's recognizer on a line crop the Rust code made | same text as Rust reads |
| Text boxes | Rust against PaddleOCR on the same field crop, tilted lines | corners differ by one to three pixels |
| OpenCV steps | `rust/app/tests/fixtures` | bit-identical except enlarging (ADR-003, ADR-011) |

## What still differs

Replay matches 37 of 45 recorded answers. The eight others (`extract-ktp1`, `-ktp1-jpeg`,
`-ktp1-rot270`, `-ktp1-half-nik`, `-ktp2-big`, `-ktp2-gray`, `-ktp2-jpeg`, `-ktp3-small`) differ
in one to five fields by a character or a space of the OCR text (`LABRUKKIDUL` against
`LABRUK KIDUI`, `': WNI'` against `':WNI'`), in both directions: on some the Rust text is the
right one. `app-cases/replay-report.md` lists them.

Where they come from:

- The detector is the ONNX export in 32-bit floats, the original the TFLite export in 16-bit:
  a box corner moves by a pixel, and the crop is cut at whole pixels.
- The card in `ktp1` is tilted. For a tilted line PaddleOCR crops along `cv2.minAreaRect`,
  whose result depends on float rounding and point order; the Rust boxes differ by a few pixels.
- JPEG and WebP are decoded by the `image` crate, not by OpenCV's libjpeg-turbo and libwebp.

The KK port measured that one intensity level of noise already changes 13% of the text pixels
of PaddleOCR's detection map on such photos: the Python server's own reading of these characters
is not stable across OpenCV versions or CPU types.

## Traps found

- `ort` chooses CoreML on a Mac unless told otherwise (ADR-010).
- `cv2.resize(img, None, fx=f, fy=f)` rounds the new size but samples `1 / f` apart; with an
  explicit size it samples `old / new` apart.
- OpenCV resizes 8-bit images in fixed point (weights in 1/2048ths); float arithmetic differs
  by one level on 6% of pixels.
- `cv2.imdecode` raises on an empty buffer: an empty upload is a 500, not a 422.
- `cv2.dnn.NMSBoxesBatched` drops a score equal to the threshold.
