//! `cases.jsonl` holds what the Python original returned (or raised) for 6,647 inputs,
//! recorded before it was removed. Every one must still give the same answer, except the
//! one where the original's own answer changed from run to run.

use ktp_text::port;
use serde_json::{Value, json};

/// A recorded value with its markers resolved: `{"$float": "0.0"}` and `{"$num": "NaN"}`
/// are numbers, `{"$undefined": ...}` is an argument left out.
fn plain(value: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 => {
            let (key, inner) = map.iter().next().expect("one entry");
            match key.as_str() {
                "$float" | "$num" => number(inner.as_str().expect("a number as text")),
                "$undefined" => Value::Null,
                _ => json!({ key.as_str(): plain(inner) }),
            }
        }
        Value::Array(items) => Value::Array(items.iter().map(plain).collect()),
        Value::Number(n) => number(&n.to_string()),
        other => other.clone(),
    }
}

/// Numbers are compared as the bits of a float, so that 1 and 1.0 are equal, NaN equals
/// NaN and -0 differs from 0.
fn number(text: &str) -> Value {
    let value: f64 = match text {
        "Infinity" => f64::INFINITY,
        "-Infinity" => f64::NEG_INFINITY,
        other => other.parse().expect("a number"),
    };
    json!({ "bits": value.to_bits().to_string() })
}

fn float(value: &Value) -> f64 {
    let bits = plain(value)["bits"]
        .as_str()
        .expect("a number")
        .parse::<u64>();
    f64::from_bits(bits.expect("float bits"))
}

fn text(value: &Value) -> String {
    value.as_str().expect("a string argument").to_owned()
}

fn optional<T>(value: &Value, read: impl Fn(&Value) -> T) -> Option<T> {
    (!plain(value).is_null()).then(|| read(value))
}

fn flag(value: &Value) -> bool {
    value.as_bool().expect("a boolean argument")
}

fn call(name: &str, a: &[Value]) -> Result<Value, String> {
    let list = |value: &Value| value.as_array().expect("a list argument").clone();
    Ok(match name {
        "nik_digits" => json!(port::nik_digits(text(&a[0]))?),
        "parse_nik" => port::parse_nik(text(&a[0]))?,
        "parse_nama" => port::parse_nama(text(&a[0]))?,
        "parse_tempat_lahir" => port::parse_tempat_lahir(text(&a[0]))?,
        "parse_tanggal_lahir" => port::parse_tanggal_lahir(text(&a[0]))?,
        "parse_jenis_kelamin" => port::parse_jenis_kelamin(text(&a[0]))?,
        "parse_gol_darah" => port::parse_gol_darah(text(&a[0]))?,
        "parse_rt" => port::parse_rt(text(&a[0]))?,
        "parse_kabupaten" => port::parse_kabupaten(text(&a[0]))?,
        "parse_provinsi" => port::parse_provinsi(text(&a[0]))?,
        "parse_agama" => port::parse_agama(text(&a[0]))?,
        "parse_status_perkawinan" => port::parse_status_perkawinan(text(&a[0]))?,
        "parse_kewarganegaraan" => port::parse_kewarganegaraan(text(&a[0]))?,
        "nik_birth" => port::nik_birth(optional(&a[0], text))?,
        "structure_ok" => json!(port::structure_ok(text(&a[0]))?),
        "pick_best" => port::pick_best(
            list(&a[0]).iter().map(text).collect(),
            list(&a[1]).iter().map(float).collect(),
        )?,
        "repair" => json!(port::repair(
            text(&a[0]),
            optional(&a[1], text),
            optional(&a[2], flag)
        )?),
        "cross_validate" => port::cross_validate(
            optional(&a[0], text),
            flag(&a[1]),
            optional(&a[2], text),
            flag(&a[3]),
            optional(&a[4], text),
            flag(&a[5]),
        )?,
        other => panic!("unknown function {other}"),
    })
}

/// The exception class of a recorded or returned error: the text before the first colon.
fn class(error: &str) -> &str {
    error.split(':').next().unwrap_or(error)
}

#[test]
fn recorded_cases_still_match() {
    let recorded = include_str!("../cases.jsonl");
    let (mut checked, mut differing) = (0, Vec::new());
    for line in recorded.lines() {
        let case: Value = serde_json::from_str(line).expect("a JSON line");
        let name = case["fn"].as_str().expect("a function name");
        let args = case["args"].as_array().expect("arguments");
        let same = match (call(name, args), case.get("error")) {
            (Ok(value), None) => plain(&value) == plain(&case["ok"]),
            (Err(error), Some(expected)) => class(&error) == class(&text(expected)),
            _ => false,
        };
        if !same {
            differing.push(format!("{name}{}", case["args"]));
        }
        checked += 1;
    }
    assert_eq!(checked, 6647);
    // `repair` with the gender unknown and the day digit read as far from the man's as
    // from the woman's: the original took whichever its `set` gave first, which changed
    // with every start of Python. The recording holds the woman's; this takes the man's.
    assert_eq!(
        differing,
        [r#"cross_validate["1219452785203215",false,"01-01-1990",true,null,true]"#]
    );
}
