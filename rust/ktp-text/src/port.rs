//! The text functions of the KTP reader in the shapes `cases.jsonl` holds (a Python tuple is
//! `{"$tuple": [...]}`), under the names they were recorded by. The functions themselves
//! are in `port/text.rs`, ported from `app/parsers.py`, `app/nik.py` and `_cross_validate`
//! of `app/pipeline.py` of the Python original.

#![forbid(unsafe_code)]

mod pinned;
pub mod text;

use serde_json::{Value, json};
use text::{Checked, Parsed};

fn tuple(items: Vec<Value>) -> Value {
    json!({ "$tuple": items })
}

/// A Python float: JSON has no NaN, infinity or -0, which cross as `{"$num": ...}`.
fn float(x: f64) -> Value {
    if x.is_nan() {
        json!({ "$num": "NaN" })
    } else if x.is_infinite() {
        json!({ "$num": if x > 0.0 { "Infinity" } else { "-Infinity" } })
    } else if x == 0.0 && x.is_sign_negative() {
        json!({ "$num": "-0" })
    } else {
        json!(x)
    }
}

fn parsed(p: Parsed) -> Value {
    tuple(vec![json!(p.value), json!(p.valid), json!(p.note)])
}

/// One of `PARSERS` by its field name.
fn field(name: &str, s: &str) -> Result<Value, String> {
    match text::parse_field(name, s) {
        Some(result) => result.map(parsed),
        None => Err(format!("KeyError: '{name}'")),
    }
}

/// Port of `nik_digits` (`app/parsers.py:65`).
pub fn nik_digits(s: String) -> Result<String, String> {
    Ok(text::nik_digits(&s))
}

/// Port of `parse_nik` (`app/parsers.py:74`).
pub fn parse_nik(s: String) -> Result<Value, String> {
    field("nik", &s)
}

/// Port of `parse_text` (`app/parsers.py:135`), which reads `nama`.
pub fn parse_nama(s: String) -> Result<Value, String> {
    field("nama", &s)
}

/// Port of `parse_tempat_lahir` (`app/parsers.py:111`).
pub fn parse_tempat_lahir(s: String) -> Result<Value, String> {
    field("tempat_lahir", &s)
}

/// Port of `parse_tanggal` (`app/parsers.py:99`).
pub fn parse_tanggal_lahir(s: String) -> Result<Value, String> {
    field("tanggal_lahir", &s)
}

/// Port of `_choice` (`app/parsers.py:54`) over `JK`.
pub fn parse_jenis_kelamin(s: String) -> Result<Value, String> {
    field("jenis_kelamin", &s)
}

/// Port of `parse_gol_darah` (`app/parsers.py:118`).
pub fn parse_gol_darah(s: String) -> Result<Value, String> {
    field("gol_darah", &s)
}

/// Port of `parse_rt_rw` (`app/parsers.py:125`).
pub fn parse_rt(s: String) -> Result<Value, String> {
    field("rt", &s)
}

/// Port of `parse_kabupaten` (`app/parsers.py:153`).
pub fn parse_kabupaten(s: String) -> Result<Value, String> {
    field("kabupaten", &s)
}

/// Port of `parse_provinsi` (`app/parsers.py:140`).
pub fn parse_provinsi(s: String) -> Result<Value, String> {
    field("provinsi", &s)
}

/// Port of `_choice` (`app/parsers.py:54`) over `AGAMA`.
pub fn parse_agama(s: String) -> Result<Value, String> {
    field("agama", &s)
}

/// Port of `_choice` (`app/parsers.py:54`) over `STATUS`.
pub fn parse_status_perkawinan(s: String) -> Result<Value, String> {
    field("status_perkawinan", &s)
}

/// Port of `_choice` (`app/parsers.py:54`) over `WN`.
pub fn parse_kewarganegaraan(s: String) -> Result<Value, String> {
    field("kewarganegaraan", &s)
}

/// Port of `nik_birth` (`app/parsers.py:86`); the date as `DD-MM-YYYY`.
pub fn nik_birth(nik: Option<String>) -> Result<Value, String> {
    let (born, gender) = text::nik_birth(nik.as_deref())?;
    Ok(tuple(vec![json!(born), json!(gender)]))
}

/// Port of `structure_ok` (`app/nik.py:32`).
pub fn structure_ok(nik: String) -> Result<bool, String> {
    text::structure_ok(&nik)
}

/// Port of `pick_best` (`app/nik.py:60`) over the pairs of `digits` and `weights`.
pub fn pick_best(digits: Vec<String>, weights: Vec<f64>) -> Result<Value, String> {
    let cands: Vec<(String, f64)> = digits.into_iter().zip(weights).collect();
    let (best, weight) = text::pick_best(&cands)?;
    Ok(tuple(vec![json!(best), float(weight)]))
}

/// Port of `repair` (`app/nik.py:82`).
pub fn repair(
    digits: String,
    ddmmyyyy: Option<String>,
    female: Option<bool>,
) -> Result<Option<Value>, String> {
    let fixed = text::repair(&digits, ddmmyyyy.as_deref(), female)?;
    Ok(fixed.map(|(nik, note)| tuple(vec![json!(nik), json!(note)])))
}

/// Port of `KTPPipeline._cross_validate` (`app/pipeline.py:108`) on the three fields it
/// reads: `(value, valid, needs_review, note)` of each, then the warnings.
pub fn cross_validate(
    nik: Option<String>,
    nik_valid: bool,
    tgl: Option<String>,
    tgl_valid: bool,
    jk: Option<String>,
    jk_valid: bool,
) -> Result<Value, String> {
    let read = |value, valid: bool| Checked {
        value,
        valid,
        needs_review: !valid,
        note: None,
    };
    let (mut nik, mut tgl, mut jk) = (
        read(nik, nik_valid),
        read(tgl, tgl_valid),
        read(jk, jk_valid),
    );
    let warnings = text::cross_validate(&mut nik, &mut tgl, &mut jk)?;
    let out = |f: Checked| {
        tuple(vec![
            json!(f.value),
            json!(f.valid),
            json!(f.needs_review),
            json!(f.note),
        ])
    };
    Ok(tuple(vec![
        json!([out(nik), out(tgl), out(jk)]),
        json!(warnings),
    ]))
}

#[cfg(test)]
#[path = "port/tests.rs"]
mod tests;
