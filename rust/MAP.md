# Port map

Goal: the KTP reader (`app/`, FastAPI, TFLite YOLO, PaddleOCR) as one Rust axum server running
the same models through ONNX Runtime, as the Kartu Keluarga port did.

## Decisions (see DECISIONS.md)
- ADR-001 same HTTP shape, axum
- ADR-002 ONNX Runtime for all three models
- ADR-003 pure Rust image operations
- ADR-004 equivalence bar (text exact, confidence within 0.05)
- ADR-005 error bodies exact
- ADR-006 targets and cutover (Python stays)
- ADR-007 app cases are not committed
- ADR-008 the text unit is recorded through a wrapper
- ADR-009 the server does not go through a front door
- ADR-010 models run on the CPU
- ADR-011 known differences left in the port
- ADR-012 the Python original is removed
- ADR-013 fixes from the independent review
- ADR-014 open decisions settled by best practice

## Units
| Unit | What | Where | State |
|---|---|---|---|
| text functions | parsers of the 17 fields, NIK structure, voting, repair, cross-validation | `rust/ktp-text` | 6646 of 6647 recorded cases match under `cargo test`; the last `gate` before the original was removed failed on `size`, `literals` (ADR-008) and on the one case of ADR-011 |
| HTTP + pipeline | routes, auth, settings, detector, rotation, crops, NIK variants | `rust/app/src/{http,config,pipeline,yolo,variants,image_ops}.rs` | done; replay 37 of 45 (HANDOFF.md) |
| OCR | text detection + recognition | `rust/app/src/{ocr,geometry}.rs`, taken from the KK port | done; see `research/ocr-fidelity.md` |

The Python original was deleted on 2026-12-15 (ADR-012). `ktp-ocr` is standalone.

## Open questions
None: ADR-014 settled them. Committing and pushing are the user's.

## Out of scope
- FastAPI's `/docs`, `/redoc` and `/openapi.json`.
- `scripts/evaluate.py` and the Python tests (deleted with the original).
