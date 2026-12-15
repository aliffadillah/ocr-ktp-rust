//! The text functions of `app/parsers.py` and `app/nik.py`, and `_cross_validate` of
//! `app/pipeline.py`, with Rust types. `port.rs` exports them in the shapes the recording
//! holds; `rust/app` calls them directly.
//!
//! Strings are handled by code point, as Python does. An `Err` is the exception the
//! original raises there.

use std::sync::LazyLock;

use regex::Regex;

use super::pinned;

/// `Parsed` in `app/parsers.py`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parsed {
    pub value: Option<String>,
    pub valid: bool,
    pub note: Option<String>,
}

impl Parsed {
    fn new(value: Option<String>, valid: bool, note: Option<&str>) -> Self {
        let note = note.map(str::to_owned);
        Self { value, valid, note }
    }

    /// `Parsed(v or None, bool(v), None if v else "kosong")`.
    fn text(v: String) -> Self {
        if v.is_empty() {
            Self::new(None, false, Some("kosong"))
        } else {
            Self::new(Some(v), true, None)
        }
    }
}

pub const AGAMA: &[&str] = &["ISLAM", "KRISTEN", "KATOLIK", "HINDU", "BUDHA", "KONGHUCU"];
pub const STATUS: &[&str] = &["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"];
pub const JK: &[&str] = &["LAKI-LAKI", "PEREMPUAN"];
pub const WN: &[&str] = &["WNI", "WNA"];
const GOL_DARAH: &[&str] = &["A", "B", "AB", "O"];
const PROVINSI: &[&str] = &[
    "ACEH",
    "SUMATERA UTARA",
    "SUMATERA BARAT",
    "RIAU",
    "JAMBI",
    "SUMATERA SELATAN",
    "BENGKULU",
    "LAMPUNG",
    "KEPULAUAN BANGKA BELITUNG",
    "KEPULAUAN RIAU",
    "DKI JAKARTA",
    "JAWA BARAT",
    "JAWA TENGAH",
    "DAERAH ISTIMEWA YOGYAKARTA",
    "JAWA TIMUR",
    "BANTEN",
    "BALI",
    "NUSA TENGGARA BARAT",
    "NUSA TENGGARA TIMUR",
    "KALIMANTAN BARAT",
    "KALIMANTAN TENGAH",
    "KALIMANTAN SELATAN",
    "KALIMANTAN TIMUR",
    "KALIMANTAN UTARA",
    "SULAWESI UTARA",
    "SULAWESI TENGAH",
    "SULAWESI SELATAN",
    "SULAWESI TENGGARA",
    "GORONTALO",
    "SULAWESI BARAT",
    "MALUKU",
    "MALUKU UTARA",
    "PAPUA",
    "PAPUA BARAT",
    "PAPUA BARAT DAYA",
    "PAPUA SELATAN",
    "PAPUA TENGAH",
    "PAPUA PEGUNUNGAN",
];
/// The first two digits of a NIK that Dukcapil uses.
const PROVINCE_CODES: &[&str] = &[
    "11", "12", "13", "14", "15", "16", "17", "18", "19", "21", "31", "32", "33", "34", "35", "36",
    "51", "52", "53", "61", "62", "63", "64", "65", "71", "72", "73", "74", "75", "76", "81", "82",
    "91", "92", "93", "94", "95", "96",
];
/// `_TO_DIGIT`: letters the OCR confuses with digits, and the digit for each.
const TO_DIGIT_FROM: &str = "OoDQIliL|!ZzEASsGbTBgq";
const TO_DIGIT_TO: &[u8] = b"0000111111223455667899";
/// Characters `str.isdigit` accepts that are not decimal digits (superscripts, circled
/// digits and the like), from Python 3.12's Unicode 15 tables.
const DIGIT_NOT_DECIMAL: &[(u32, u32)] = &[
    (0xB2, 0xB3),
    (0xB9, 0xB9),
    (0x1369, 0x1371),
    (0x19DA, 0x19DA),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247C),
    (0x2488, 0x2490),
    (0x24EA, 0x24EA),
    (0x24F5, 0x24FD),
    (0x24FF, 0x24FF),
    (0x2776, 0x277E),
    (0x2780, 0x2788),
    (0x278A, 0x2792),
    (0x10A40, 0x10A43),
    (0x10E60, 0x10E68),
    (0x11052, 0x1105A),
    (0x1F100, 0x1F10A),
];

static NON_DIGIT: LazyLock<Regex> = LazyLock::new(|| compile(r"\D"));
static ONE_DIGIT: LazyLock<Regex> = LazyLock::new(|| compile(r"^\d$"));
static DATE: LazyLock<Regex> = LazyLock::new(|| compile(r"(\d{2})\D?(\d{2})\D?(\d{4})"));
/// `^\s*N\s*I\s*K\s*[:.]?` with `re.I`: Python's `\s` also takes U+001C to U+001F, and
/// its ignore-case pairs `I` with both dotted and dotless Turkish i, `K` with the Kelvin sign.
static NIK_LABEL: LazyLock<Regex> = LazyLock::new(|| {
    let s = r"[\s\x1c-\x1f]*";
    compile(&format!(
        "^{s}[Nn]{s}[Ii\u{130}\u{131}]{s}[Kk\u{212a}]{s}[:.]?"
    ))
});
static DATE_START: LazyLock<Regex> = LazyLock::new(|| compile(r"[0-9]{2}[-/ ]?[0-9]{2}"));
static PROVINCE_LABEL: LazyLock<Regex> = LazyLock::new(|| compile(r"^(PROVINSI|PROPINSI) *"));

fn compile(pattern: &str) -> Regex {
    // INFALLIBLE: the patterns are literals in this file, checked by the tests.
    Regex::new(pattern).expect("literal pattern")
}

fn value_error(what: &str) -> String {
    format!("ValueError: {what}")
}

fn len(text: &str) -> usize {
    text.chars().count()
}

/// `text[start:end]` by code point.
fn slice(text: &str, start: usize, end: usize) -> String {
    text.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .collect()
}

fn is_decimal(c: char) -> bool {
    let mut buf = [0u8; 4];
    ONE_DIGIT.is_match(c.encode_utf8(&mut buf))
}

/// `str.isdigit` for one character.
fn is_py_digit(c: char) -> bool {
    let code = u32::from(c);
    is_decimal(c)
        || DIGIT_NOT_DECIMAL
            .iter()
            .any(|&(a, b)| (a..=b).contains(&code))
}

/// The value of a Unicode decimal digit. Such digits come in runs of ten starting at
/// zero, so the value is the distance from the start of the run, modulo ten.
fn digit_value(c: char) -> Option<i128> {
    if !is_decimal(c) {
        return None;
    }
    let run = (0..u32::from(c))
        .rev()
        .map_while(char::from_u32)
        .take_while(|&p| is_decimal(p));
    i128::try_from(run.count() % 10).ok()
}

/// `int(text)`: surrounding whitespace, an optional sign, decimal digits of any script
/// with single underscores between them. `None` where Python raises `ValueError` (and for
/// a number past 38 digits, which no caller passes).
fn py_int(text: &str) -> Option<i128> {
    // `int()` skips `White_Space` only: unlike `str.strip()`, not U+001C to U+001F.
    let body = text.trim();
    let (negative, digits) = match body.chars().next()? {
        '-' => (true, &body[1..]),
        '+' => (false, &body[1..]),
        _ => (false, body),
    };
    let (mut value, mut after_digit) = (0i128, false);
    for c in digits.chars() {
        if c == '_' && after_digit {
            after_digit = false;
            continue;
        }
        value = value.checked_mul(10)?.checked_add(digit_value(c)?)?;
        after_digit = true;
    }
    after_digit.then_some(if negative { -value } else { value })
}

fn int(text: &str) -> Result<i128, String> {
    py_int(text)
        .ok_or_else(|| value_error(&format!("invalid literal for int() with base 10: {text:?}")))
}

fn translate(text: &str) -> String {
    let fix = |c| {
        TO_DIGIT_FROM
            .chars()
            .position(|from| from == c)
            .map(|i| char::from(TO_DIGIT_TO[i]))
    };
    text.chars().map(|c| fix(c).unwrap_or(c)).collect()
}

/// `_digits`: the digits left after turning look-alike letters into digits.
fn digits(text: &str) -> String {
    NON_DIGIT.replace_all(&translate(text), "").into_owned()
}

/// `_upper`: everything outside `A-Za-z0-9 .,'/-` becomes a space, runs of spaces become
/// one, the ends are trimmed, letters are upper-cased.
fn upper(text: &str) -> String {
    let kept = text.chars().map(|c| {
        if c.is_ascii_alphanumeric() || " .,'/-".contains(c) {
            c.to_ascii_uppercase()
        } else {
            ' '
        }
    });
    let mut out = String::new();
    for c in kept {
        if c != ' ' || !(out.is_empty() || out.ends_with(' ')) {
            out.push(c);
        }
    }
    out.truncate(out.trim_end_matches(' ').len());
    out
}

/// The Indel distance of two strings: insertions and deletions to turn one into the other.
fn indel(a: &[char], b: &[char]) -> usize {
    let mut row = vec![0usize; b.len() + 1];
    for &ca in a {
        let mut diagonal = 0;
        for (j, &cb) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = if ca == cb {
                diagonal + 1
            } else {
                above.max(row[j])
            };
            diagonal = above;
        }
    }
    a.len() + b.len() - 2 * row[b.len()]
}

/// `rapidfuzz.fuzz.ratio`, 0 below `cutoff`.
fn ratio(a: &str, b: &str, cutoff: f64) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let total = a.len() + b.len();
    let similarity = if total == 0 {
        1.0
    } else {
        1.0 - indel(&a, &b) as f64 / total as f64
    };
    if similarity >= cutoff / 100.0 {
        similarity * 100.0
    } else {
        0.0
    }
}

/// `rapidfuzz.fuzz.token_set_ratio`, 0 below `cutoff`.
fn token_set_ratio(a: &str, b: &str, cutoff: f64) -> f64 {
    fn tokens(text: &str) -> Vec<&str> {
        let mut found: Vec<&str> = text.split(' ').filter(|t| !t.is_empty()).collect();
        found.sort_unstable();
        found.dedup();
        found
    }
    let (ta, tb) = (tokens(a), tokens(b));
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let joined = |keep: &dyn Fn(&&str) -> bool, from: &[&str]| -> Vec<char> {
        let kept: Vec<&str> = from.iter().copied().filter(keep).collect();
        kept.join(" ").chars().collect()
    };
    let common = joined(&|t| tb.contains(t), &ta);
    let only_a = joined(&|t| !tb.contains(t), &ta);
    let only_b = joined(&|t| !ta.contains(t), &tb);
    if !common.is_empty() && (only_a.is_empty() || only_b.is_empty()) {
        return 100.0;
    }
    let norm = |dist: usize, total: usize| {
        let score = if total > 0 {
            100.0 - 100.0 * dist as f64 / total as f64
        } else {
            100.0
        };
        if score >= cutoff { score } else { 0.0 }
    };
    let gap = usize::from(!common.is_empty());
    let (ab, ba) = (
        common.len() + gap + only_a.len(),
        common.len() + gap + only_b.len(),
    );
    let limit = ((ab + ba) as f64 * (1.0 - cutoff / 100.0)).ceil();
    let dist = indel(&only_a, &only_b);
    let mut best = if dist as f64 <= limit {
        norm(dist, ab + ba)
    } else {
        0.0
    };
    if !common.is_empty() {
        best = best
            .max(norm(gap + only_a.len(), common.len() + ab))
            .max(norm(gap + only_b.len(), common.len() + ba));
    }
    best
}

/// `_choice`: the option closest to the text, when its `ratio` reaches `cutoff`.
fn choice(text: &str, options: &[&str], cutoff: f64) -> Parsed {
    let s = upper(text);
    if s.is_empty() {
        return Parsed::new(None, false, Some("kosong"));
    }
    // `extractOne`: the best score wins, the earlier option on a tie.
    let mut best: Option<(&str, f64)> = None;
    for option in options {
        let score = ratio(&s, option, cutoff);
        if score >= cutoff && best.is_none_or(|(_, top)| score > top) {
            best = Some((option, score));
        }
    }
    match best {
        Some((option, _)) if option == s => Parsed::new(Some(s), true, None),
        Some((option, _)) => Parsed {
            value: Some(option.to_owned()),
            valid: true,
            note: Some(format!("dikoreksi dari '{s}'")),
        },
        None => Parsed::new(Some(s), false, Some("tidak ada di daftar")),
    }
}

/// `nik_digits`: the digits of a NIK in OCR text. Real digits come first; look-alike
/// letters count only when the real digits are not sixteen, after dropping a `NIK` label.
pub fn nik_digits(text: &str) -> String {
    let real = NON_DIGIT.replace_all(text, "").into_owned();
    if len(&real) == 16 {
        real
    } else {
        digits(&NIK_LABEL.replace(text, ""))
    }
}

fn is_leap(year: i128) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Whether `datetime.date(year, month, day)` exists.
fn date_exists(year: i128, month: i128, day: i128) -> bool {
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => return false,
    };
    (1..=9999).contains(&year) && (1..=days).contains(&day)
}

/// `date.today().year % 100`. The date is UTC's, where Python takes the local one: they
/// differ only in the hours around New Year.
fn this_year_2_digits() -> i128 {
    // Days since 1970-01-01 to a civil year (Howard Hinnant's `civil_from_days`).
    let days = (pinned::now_secs() / 86400.0).floor() as i128 + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let january_or_february = day_of_year >= 306;
    (year_of_era + era * 400 + i128::from(january_or_february)) % 100
}

/// Digits 7 to 12 of a NIK: day (plus 40 for women), month, two-digit year.
struct Birth {
    day: i128,
    month: i128,
    year: i128,
    female: bool,
}

fn birth(nik: &str) -> Result<Birth, String> {
    let day = int(&slice(nik, 6, 8))?;
    let month = int(&slice(nik, 8, 10))?;
    let yy = int(&slice(nik, 10, 12))?;
    let female = day > 40;
    let century = if yy <= this_year_2_digits() {
        2000
    } else {
        1900
    };
    Ok(Birth {
        day: if female { day - 40 } else { day },
        month,
        year: century + yy,
        female,
    })
}

impl Birth {
    fn exists(&self) -> bool {
        date_exists(self.year, self.month, self.day)
    }
}

/// `structure_ok`: sixteen digits, a known province, a district, a possible birth date.
pub fn structure_ok(nik: &str) -> Result<bool, String> {
    Ok(len(nik) == 16
        && nik.chars().all(is_py_digit)
        && PROVINCE_CODES.contains(&slice(nik, 0, 2).as_str())
        && slice(nik, 2, 6) != "0000"
        && birth(nik)?.exists())
}

pub fn parse_nik(text: &str) -> Result<Parsed, String> {
    let d = nik_digits(text);
    if len(&d) != 16 {
        let note = format!("panjang {}, harus 16", len(&d));
        return Ok(Parsed {
            value: (!d.is_empty()).then_some(d),
            valid: false,
            note: Some(note),
        });
    }
    if structure_ok(&d)? {
        return Ok(Parsed::new(Some(d), true, None));
    }
    let code = slice(&d, 0, 2);
    let note = if PROVINCE_CODES.contains(&code.as_str()) {
        "tanggal pada NIK tidak valid".to_owned()
    } else {
        format!("kode provinsi '{code}' tidak dikenal")
    };
    Ok(Parsed {
        value: Some(d),
        valid: false,
        note: Some(note),
    })
}

/// `nik_birth`: the birth date (`DD-MM-YYYY`) and gender a NIK encodes.
pub fn nik_birth(nik: Option<&str>) -> Result<(Option<String>, Option<&'static str>), String> {
    let Some(nik) = nik.filter(|n| len(n) == 16) else {
        return Ok((None, None));
    };
    let b = birth(nik)?;
    let gender = if b.female { "PEREMPUAN" } else { "LAKI-LAKI" };
    let born = b
        .exists()
        .then(|| format!("{:02}-{:02}-{:04}", b.day, b.month, b.year));
    Ok((born, Some(gender)))
}

pub fn parse_tanggal(text: &str) -> Result<Parsed, String> {
    let translated = translate(text);
    let Some(found) = DATE.captures(&translated) else {
        return Ok(Parsed::new(
            None,
            false,
            Some("format tanggal tidak ditemukan"),
        ));
    };
    let (d, mo, y) = (int(&found[1])?, int(&found[2])?, int(&found[3])?);
    let value = Some(format!("{d:02}-{mo:02}-{y}"));
    Ok(if date_exists(y, mo, d) {
        Parsed::new(value, true, None)
    } else {
        Parsed::new(value, false, Some("tanggal tidak valid"))
    })
}

/// The crop sometimes holds `KEDIRI, 09-01-1984`: the place is what comes before the date.
pub fn parse_tempat_lahir(text: &str) -> Parsed {
    let s = upper(text);
    let before = DATE_START.find(&s).map_or(s.as_str(), |m| &s[..m.start()]);
    let kept: String = before
        .chars()
        .filter(|c| c.is_ascii_uppercase() || " .'-".contains(*c))
        .collect();
    Parsed::text(kept.trim_matches([' ', ',', '.', '-']).to_owned())
}

pub fn parse_gol_darah(text: &str) -> Parsed {
    let s: String = text
        .chars()
        .filter(char::is_ascii_alphabetic)
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if s.is_empty() {
        return Parsed::new(Some("-".to_owned()), true, Some("tidak diisi"));
    }
    choice(&s, GOL_DARAH, 50.0)
}

pub fn parse_rt_rw(text: &str) -> Parsed {
    let d = digits(text);
    if d.is_empty() {
        return Parsed::new(None, false, Some("kosong"));
    }
    let last = slice(&d, len(&d).saturating_sub(3), len(&d));
    let zeros = "0".repeat(3usize.saturating_sub(len(&last)));
    Parsed::new(Some(zeros + &last), true, None)
}

pub fn parse_text(text: &str) -> Parsed {
    Parsed::text(upper(text))
}

pub fn parse_provinsi(text: &str) -> Parsed {
    let s = upper(text);
    let v = PROVINCE_LABEL.replace(&s, "").into_owned();
    if PROVINSI.contains(&v.as_str()) {
        return Parsed::new(Some(v), true, None);
    }
    // `token_set_ratio` survives a cut-off start ("SI JAWA TIMUR") but gives 100 to every
    // subset ("PAPUA" against "PAPUA BARAT"): it filters, plain `ratio` picks. `extract`
    // lists the best `token_set_ratio` first, and `max` keeps the first of equal ratios.
    let mut candidates: Vec<(&str, f64)> = PROVINSI
        .iter()
        .map(|name| (*name, token_set_ratio(&v, name, 80.0)))
        .filter(|&(_, score)| score >= 80.0)
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut best: Option<(&str, f64)> = None;
    for (name, _) in candidates {
        let score = ratio(&v, name, 0.0);
        if best.is_none_or(|(_, top)| score > top) {
            best = Some((name, score));
        }
    }
    match best {
        Some((name, _)) => Parsed {
            value: Some(name.to_owned()),
            valid: true,
            note: Some(format!("dikoreksi dari '{v}'")),
        },
        None if v.is_empty() => Parsed::new(None, false, Some("kosong")),
        None => Parsed::new(Some(v), false, Some("tidak ada di daftar")),
    }
}

/// `PARSERS[name](text)`. `None` for a name that is not a field.
pub fn parse_field(name: &str, text: &str) -> Option<Result<Parsed, String>> {
    Some(match name {
        "nik" => parse_nik(text),
        "tanggal_lahir" => parse_tanggal(text),
        "nama" | "alamat" | "kelurahan" | "kecamatan" | "kabupaten" | "pekerjaan" => {
            Ok(parse_text(text))
        }
        "tempat_lahir" => Ok(parse_tempat_lahir(text)),
        "jenis_kelamin" => Ok(choice(text, JK, 70.0)),
        "gol_darah" => Ok(parse_gol_darah(text)),
        "rt" | "rw" => Ok(parse_rt_rw(text)),
        "provinsi" => Ok(parse_provinsi(text)),
        "agama" => Ok(choice(text, AGAMA, 70.0)),
        "status_perkawinan" => Ok(choice(text, STATUS, 70.0)),
        "kewarganegaraan" => Ok(choice(text, WN, 60.0)),
        _ => return None,
    })
}

/// `sum(floats)` as Python 3.12 computes it: with the rounding error of each addition
/// carried along and added at the end (Neumaier's summation).
fn py_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut total, mut carried) = (0.0f64, 0.0f64);
    for x in values {
        let t = total + x;
        carried += if total.abs() >= x.abs() {
            (total - t) + x
        } else {
            (x - t) + total
        };
        total = t;
    }
    // Python adds the correction only when it is a number: an infinite sum stays infinite.
    if carried.is_finite() && carried != 0.0 {
        total + carried
    } else {
        total
    }
}

/// `vote`: each position decided among the sixteen-digit candidates, weighted by their
/// confidence. The result's confidence is the best candidate's times the weakest agreement.
fn vote(cands: &[(String, f64)]) -> Result<Option<(String, f64)>, String> {
    let sixteen: Vec<(Vec<char>, f64)> = cands
        .iter()
        .filter(|(d, _)| len(d) == 16)
        .map(|(d, w)| (d.chars().collect(), *w))
        .collect();
    let Some(&(_, first_weight)) = sixteen.first() else {
        return Ok(None);
    };
    let (mut out, mut weakest) = (String::new(), None::<f64>);
    for i in 0..16 {
        let mut tally: Vec<(char, f64)> = Vec::new();
        for (d, w) in &sixteen {
            match tally.iter_mut().find(|(c, _)| *c == d[i]) {
                Some(entry) => entry.1 += w,
                None => tally.push((d[i], 0.0 + w)),
            }
        }
        let mut top = tally[0];
        for &entry in &tally {
            if entry.1 > top.1 {
                top = entry;
            }
        }
        let total = py_sum(tally.iter().map(|entry| entry.1));
        if total == 0.0 {
            return Err("ZeroDivisionError: float division by zero".to_owned());
        }
        let agreement = top.1 / total;
        out.push(top.0);
        weakest = Some(weakest.map_or(agreement, |w| if agreement < w { agreement } else { w }));
    }
    let best = sixteen.iter().fold(
        first_weight,
        |best, &(_, w)| if w > best { w } else { best },
    );
    Ok(Some((out, best * weakest.unwrap_or(1.0))))
}

/// `pick_best`: the vote among sixteen-digit candidates when there is one, else the
/// candidate whose length is nearest sixteen.
pub fn pick_best(cands: &[(String, f64)]) -> Result<(String, f64), String> {
    let cands: Vec<(String, f64)> = cands
        .iter()
        .filter(|(d, _)| !d.is_empty())
        .cloned()
        .collect();
    let Some(first) = cands.first() else {
        return Ok((String::new(), 0.0));
    };
    if let Some(voted) = vote(&cands)? {
        let mut valid: Option<&(String, f64)> = None;
        for cand in &cands {
            if structure_ok(&cand.0)? && valid.is_none_or(|best| cand.1 > best.1) {
                valid = Some(cand);
            }
        }
        // A structurally valid candidate beats a vote that is not.
        return Ok(match valid {
            Some(cand) if !structure_ok(&voted.0)? => cand.clone(),
            _ => voted,
        });
    }
    let off = |d: &str| len(d).abs_diff(16);
    let mut best = first;
    for cand in &cands[1..] {
        // Python compares the keys `(off, -weight)` as tuples.
        let (a, b) = (off(&cand.0), off(&best.0));
        if a < b || (a == b && -cand.1 < -best.1) {
            best = cand;
        }
    }
    Ok(best.clone())
}

/// `birth_targets`: digits 7 to 12 a NIK may hold for a `DD-MM-YYYY` date, for a man and
/// for a woman.
fn birth_targets(date: &str) -> Result<[String; 2], String> {
    let parts: Vec<&str> = date.split('-').collect();
    let &[d, m, y] = parts.as_slice() else {
        return Err(value_error("wrong number of values to unpack (expected 3)"));
    };
    let (day, year) = (int(d)?, slice(y, 2, usize::MAX));
    Ok([
        format!("{day:02}{m}{year}"),
        format!("{:02}{m}{year}", day + 40),
    ])
}

/// `repair`: a NIK that is not valid, corrected with the birth date: the fixed NIK and a
/// note, or `None` when there is no single answer.
pub fn repair(
    digits: &str,
    date: Option<&str>,
    female: Option<bool>,
) -> Result<Option<(String, &'static str)>, String> {
    let Some(date) = date.filter(|d| !d.is_empty() && !digits.is_empty()) else {
        return Ok(None);
    };
    let mut targets = birth_targets(date)?.to_vec();
    if let Some(female) = female {
        // The gender read from the card fixes the day (plus 40 for women).
        let mut kept = Vec::new();
        for t in targets {
            if (int(&slice(&t, 0, 2))? > 40) == female {
                kept.push(t);
            }
        }
        targets = kept;
    }
    // The candidates that are valid and hold the birth date, without repeats.
    let unique = |cands: Vec<String>| -> Result<Vec<String>, String> {
        let mut found: Vec<String> = Vec::new();
        for c in cands {
            if structure_ok(&c)? && targets.contains(&slice(&c, 6, 12)) && !found.contains(&c) {
                found.push(c);
            }
        }
        Ok(found)
    };
    let single = |mut found: Vec<String>, note| (found.len() == 1).then(|| (found.remove(0), note));
    match len(digits) {
        // The date part was misread: overwrite digits 7 to 12 from the birth date.
        16 => {
            if structure_ok(digits)? {
                return Ok(None); // already valid; a differing date becomes a warning
            }
            let mut found = Vec::new();
            for t in &targets {
                let c = slice(digits, 0, 6) + t + &slice(digits, 12, 16);
                if structure_ok(&c)? {
                    found.push(c);
                }
            }
            // The one whose first day digit is nearest the one read. On a tie the original
            // takes whichever its set yields first, which changes from run to run: this
            // takes the man's.
            let read = slice(digits, 6, 7);
            let mut best: Option<(String, i128)> = None;
            for c in found {
                let gap = (int(&slice(&c, 6, 7))? - int(&read)?).abs();
                if best.as_ref().is_none_or(|(_, top)| gap < *top) {
                    best = Some((c, gap));
                }
            }
            Ok(best.map(|(c, _)| (c, "digit 7-12 dikoreksi dari tanggal lahir")))
        }
        // One digit too many: drop one, accepted only when the answer is unique.
        17 => {
            let cands = (0..17).map(|i| slice(digits, 0, i) + &slice(digits, i + 1, 17));
            Ok(single(
                unique(cands.collect())?,
                "kelebihan 1 digit, dikoreksi dengan tanggal lahir",
            ))
        }
        // One digit missing: insert one, accepted only when the answer is unique.
        15 => {
            let cands = (0..16).flat_map(|i| {
                (0..10).map(move |n| format!("{}{n}{}", slice(digits, 0, i), slice(digits, i, 15)))
            });
            Ok(single(
                unique(cands.collect())?,
                "kurang 1 digit, disisipkan dengan tanggal lahir",
            ))
        }
        _ => Ok(None),
    }
}

/// What `_cross_validate` reads and changes of a field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    pub value: Option<String>,
    pub valid: bool,
    pub needs_review: bool,
    pub note: Option<String>,
}

/// `_cross_validate`: repairs a NIK that is not valid with the birth date as anchor, then
/// checks birth date and gender against the NIK. Returns the warnings.
pub fn cross_validate(
    nik: &mut Checked,
    tgl: &mut Checked,
    jk: &mut Checked,
) -> Result<Vec<String>, String> {
    let filled = |v: &Option<String>| v.clone().filter(|s| !s.is_empty());
    let mut warnings = Vec::new();
    if let (false, Some(read)) = (nik.valid, filled(&nik.value)) {
        let date = tgl.value.as_deref().filter(|_| tgl.valid);
        let female = jk
            .value
            .as_deref()
            .filter(|_| jk.valid)
            .map(|j| j == "PEREMPUAN");
        if let Some((fixed, note)) = repair(&read, date, female)? {
            *nik = Checked {
                value: Some(fixed),
                valid: true,
                needs_review: true,
                note: Some(note.to_owned()),
            };
            warnings.push(format!("nik diperbaiki: {note}"));
        }
    }
    let (born, gender) = nik_birth(nik.value.as_deref().filter(|_| nik.valid))?;
    if let Some(expected) = born {
        if let Some(read) = filled(&tgl.value).filter(|read| *read != expected) {
            warnings.push(format!(
                "tanggal_lahir '{read}' beda dengan NIK '{expected}'"
            ));
            tgl.needs_review = true;
        }
        if !tgl.valid {
            *tgl = Checked {
                value: Some(expected),
                valid: true,
                needs_review: true,
                note: Some("diisi dari NIK".to_owned()),
            };
        }
        let gender = gender.unwrap_or_default();
        if let Some(read) = filled(&jk.value).filter(|read| read != gender) {
            warnings.push(format!("jenis_kelamin '{read}' beda dengan NIK '{gender}'"));
            jk.needs_review = true;
        }
    }
    Ok(warnings)
}
