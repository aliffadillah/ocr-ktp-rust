//! Settings from `KTP_*` environment variables, with `.env` in the working directory as
//! the fallback (a real environment variable wins, even an empty one), as `app/config.py`
//! reads them. Names are matched without regard to case.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};

/// `MIN_KEY_LEN` in `app/auth.py`.
const MIN_KEY_LEN: usize = 32;

pub struct Config {
    /// Folder holding the ONNX models and the OCR dictionary.
    pub model_dir: PathBuf,
    pub detector_threads: usize,
    pub conf_threshold: f32,
    /// `KTP_API_KEY` and, during a rotation, `KTP_API_KEY_NEXT`.
    pub api_keys: Vec<String>,
    pub max_upload_mb: i64,
    pub crop_pad_ratio: f64,
    /// Below this a field is marked `needs_review`.
    pub review_confidence: f64,
}

/// The `KEY=value` lines of a `.env` file as python-dotenv reads them, short of escapes
/// and values over several lines: `export` may come first, a quoted value ends at its
/// closing quote, an unquoted one at a ` #` comment, and the last line for a key wins.
/// Keys are lower-cased.
fn parse_env_file(text: &str) -> HashMap<String, String> {
    let mut found = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        let line = line.strip_prefix("export ").unwrap_or(line).trim_start();
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.starts_with('#') {
            continue;
        }
        let value = value.trim();
        let quoted = value.chars().next().filter(|c| *c == '"' || *c == '\'');
        let value = match quoted.and_then(|quote| value[1..].split_once(quote)) {
            Some((inside, _)) => inside,
            None => {
                let end = value.find(" #").or_else(|| value.find("\t#"));
                value[..end.unwrap_or(value.len())].trim_end()
            }
        };
        found.insert(key.trim().to_lowercase(), value.to_owned());
    }
    found
}

/// A whole number as pydantic reads it from text: digits, or a float with no fraction.
fn parse_whole(text: &str) -> Option<i64> {
    let text = text.trim();
    text.parse().ok().or_else(|| {
        let float: f64 = text.parse().ok()?;
        (float.fract() == 0.0 && float.abs() < 9e18).then_some(float as i64)
    })
}

/// `validate_config`: the server does not start without a key, or with a short one.
fn check_keys(keys: &[String]) -> Result<()> {
    if keys.is_empty() {
        bail!("KTP_API_KEY belum diset. Buat dengan: openssl rand -hex 32");
    }
    if keys.iter().any(|k| k.chars().count() < MIN_KEY_LEN) {
        bail!("API key minimal {MIN_KEY_LEN} karakter. Buat dengan: openssl rand -hex 32");
    }
    Ok(())
}

impl Config {
    pub fn load() -> Result<Self> {
        let file = std::fs::read_to_string(".env")
            .map(|text| parse_env_file(&text))
            .unwrap_or_default();
        let env: HashMap<String, String> = std::env::vars()
            .map(|(key, value)| (key.to_lowercase(), value))
            .collect();
        let get = |name: &str| {
            let name = format!("ktp_{name}");
            env.get(&name).or_else(|| file.get(&name)).cloned()
        };
        let number = |name: &str| format!("KTP_{} is not a valid number", name.to_uppercase());
        let whole = |name: &str, default: i64| match get(name) {
            Some(text) => parse_whole(&text).with_context(|| number(name)),
            None => Ok(default),
        };
        let real = |name: &str, default: f64| match get(name) {
            Some(text) => text.trim().parse().ok().with_context(|| number(name)),
            None => Ok(default),
        };
        let api_keys: Vec<String> = [get("api_key"), get("api_key_next")]
            .into_iter()
            .flatten()
            .filter(|key| !key.is_empty())
            .collect();
        check_keys(&api_keys)?;
        Ok(Self {
            model_dir: get("model_dir")
                .unwrap_or_else(|| "model_onnx".to_owned())
                .into(),
            detector_threads: usize::try_from(whole("detector_threads", 4)?)
                .context("KTP_DETECTOR_THREADS is negative")?,
            conf_threshold: real("conf_threshold", 0.25)? as f32,
            api_keys,
            max_upload_mb: whole("max_upload_mb", 8)?,
            crop_pad_ratio: real("crop_pad_ratio", 0.15)?,
            review_confidence: real("review_confidence", 0.80)?,
        })
    }

    /// Whether `key` is one of the API keys. Every key is compared, and each comparison
    /// reads every byte, so the time taken says nothing about the keys.
    pub fn key_is_valid(&self, key: &str) -> bool {
        let mut valid = false;
        for known in &self.api_keys {
            let (a, b) = (known.as_bytes(), key.as_bytes());
            let differs = a
                .iter()
                .zip(b)
                .fold(a.len() ^ b.len(), |acc, (x, y)| acc | usize::from(x ^ y));
            valid |= differs == 0;
        }
        valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_file_lines_are_parsed_as_dotenv_does() {
        let found = parse_env_file(
            "# note\nKTP_API_KEY = \"abc\" # the key\n#OFF=1\nKtp_Next=\nnoequals\nexport KTP_A=1 # one\nKTP_Q=\"'q'\"\nKTP_A=2\n",
        );
        let get = |key: &str| found.get(key).map(String::as_str);
        assert_eq!(get("ktp_api_key"), Some("abc"));
        assert_eq!(get("ktp_next"), Some(""));
        assert_eq!(get("ktp_a"), Some("2")); // the last line for a key wins
        assert_eq!(get("ktp_q"), Some("'q'"));
        assert_eq!(found.len(), 4);
    }

    #[test]
    fn whole_numbers_may_be_written_as_floats() {
        assert_eq!(parse_whole(" 8 "), Some(8));
        assert_eq!(parse_whole("8.0"), Some(8));
        assert_eq!(parse_whole("-1"), Some(-1));
        assert_eq!(parse_whole("8.5"), None);
        assert_eq!(parse_whole(""), None);
    }

    #[test]
    fn a_missing_or_short_key_stops_the_start() {
        let long = "k".repeat(32);
        assert!(check_keys(std::slice::from_ref(&long)).is_ok());
        let missing = check_keys(&[]).unwrap_err().to_string();
        assert!(missing.contains("KTP_API_KEY belum diset"));
        let short = check_keys(&[long, "pendek".to_owned()])
            .unwrap_err()
            .to_string();
        assert!(short.contains("minimal 32 karakter"));
    }

    #[test]
    fn only_a_whole_key_is_valid() {
        let config = Config {
            model_dir: "m".into(),
            detector_threads: 4,
            conf_threshold: 0.25,
            api_keys: vec!["secret".into(), "other".into()],
            max_upload_mb: 8,
            crop_pad_ratio: 0.15,
            review_confidence: 0.8,
        };
        assert!(config.key_is_valid("secret"));
        assert!(config.key_is_valid("other"));
        assert!(!config.key_is_valid("secre"));
        assert!(!config.key_is_valid("secret1"));
        assert!(!config.key_is_valid(""));
    }
}
