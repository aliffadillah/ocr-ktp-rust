# KTP OCR

Server HTTP (Rust, axum) yang membaca 17 field KTP dari foto. YOLO mendeteksi tiap field,
PP-OCRv5 membaca tiap crop, lalu hasilnya divalidasi (regex, daftar pilihan, struktur NIK) dan
dicek silang dengan NIK. Ketiga model berjalan lewat ONNX Runtime di CPU. Jawaban berupa JSON
dengan confidence per field.

Ini penulisan ulang server Python (FastAPI, TFLite, PaddleOCR) yang sudah dihapus dari repo;
kodenya masih ada di riwayat git. Keadaan port: `rust/HANDOFF.md`.

## Isi repo

| Path | Isi |
|---|---|
| `rust/app` | server `ktp-ocr` |
| `rust/ktp-text` | parser dan validasi teks, dengan 6.647 jawaban Python asli sebagai tes |
| `model_onnx/` | `exp-2.onnx` (detektor field), `ppocrv5_mobile_det.onnx`, `latin_ppocrv5_mobile_rec.onnx`, `latin_ppocrv5_dict.txt` |
| `rust/DECISIONS.md`, `rust/MAP.md`, `rust/research/` | keputusan, peta, dan catatan ketelitian port |

## Jalankan
```sh
cd rust/app && cargo build --release && cd ../..
# key ada di file .env (KTP_API_KEY); ganti dengan: openssl rand -hex 32
rust/app/target/release/ktp-ocr                       # dari akar repo; port dari PORT, default 8000
curl -H "X-API-Key: <key>" -F "file=@foto.png;type=image/png" localhost:8000/ktp/extract
```
Server menolak start bila `KTP_API_KEY` kosong atau kurang dari 32 karakter. `/health` tetap
terbuka. `.env` dibaca dari folder kerja; variabel lingkungan menang atas `.env`.

## Konfigurasi

| Variabel | Default | Arti |
|---|---|---|
| `KTP_API_KEY` | wajib | key untuk header `X-API-Key` |
| `KTP_API_KEY_NEXT` | kosong | key kedua, dipakai saat rotasi |
| `KTP_MODEL_DIR` | `model_onnx` | folder model ONNX |
| `KTP_DETECTOR_THREADS` | `4` | thread detektor |
| `KTP_CONF_THRESHOLD` | `0.25` | ambang deteksi field |
| `KTP_MAX_UPLOAD_MB` | `8` | ukuran file maksimal |
| `KTP_CROP_PAD_RATIO` | `0.15` | bantalan crop tiap field |
| `KTP_REVIEW_CONFIDENCE` | `0.80` | di bawah ini field ditandai `needs_review` |
| `PORT` | `8000` | port server |

## Autentikasi
Header `X-API-Key` wajib di `/ktp/extract` (salah/kosong = 401). Key hanya boleh ada di backend
Anda, jangan di aplikasi mobile/web. Rotasi tanpa downtime: set `KTP_API_KEY_NEXT` = key baru,
update backend ke key baru, lalu tukar `KTP_API_KEY` = key baru dan kosongkan `KTP_API_KEY_NEXT`.

## Respons
`POST /ktp/extract` (multipart, field `file`, tipe `image/jpeg`, `image/png` atau `image/webp`):
`{"fields": {...}, "warnings": [...]}`. Tiap field: `value`, `confidence`, `valid`,
`needs_review`, `note`, `raw`. `needs_review=true` bila tidak valid, confidence di bawah
`KTP_REVIEW_CONFIDENCE`, atau bertentangan dengan NIK.

Status lain: 401 key salah, 413 file terlalu besar, 415 tipe file bukan gambar yang diizinkan,
422 bukan gambar atau field `file` tidak ada, 400 body multipart rusak.

Data KTP adalah data pribadi: jangan simpan gambar atau log nilai field.

## Log
Tiap request ke `/ktp/extract` menulis satu baris ke stdout:
```
extract id=1 status=200 total_ms=347 bytes=3346899 image=1820x1146 turned=0 detected=17/17 valid=17 needs_review=1 warnings=0 detector_runs=1 ocr_runs=17 nik_reads=1 decode_ms=19 detect_ms=146 ocr_ms=179
extract id=3 status=401 total_ms=0 reason=bad_key
```
`turned` = derajat foto diputar, `detector_runs` = 4 bila rotasi dicoba, `nik_reads` > 1 bila NIK
dibaca ulang dari varian gambar. Log hanya berisi jumlah dan waktu, tidak pernah nilai field.

## Tes
```sh
cd rust/ktp-text && cargo test      # 6.647 kasus rekaman Python
cd rust/app && cargo test --release
```

## Docker
```sh
docker build --platform linux/amd64 -t ktp-ocr .
docker run -d --name ktp-ocr -p 8000:8000 --restart unless-stopped --env-file .env ktp-ocr
```

Image linux/amd64 sekitar 96 MB, jalan sebagai user non-root, dengan healthcheck ke `/health`.
Base image harus Debian trixie atau lebih baru: ONNX Runtime butuh glibc 2.38.

## Lisensi
Model YOLO dilatih dengan Ultralytics (AGPL-3.0). Periksa ketentuan lisensi untuk pemakaian
komersial.
# ocr-ktp-rust
# ocr-ktp-rust
# ocr-ktp-rust
