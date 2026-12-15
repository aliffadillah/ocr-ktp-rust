use super::text::*;
use super::*;

fn p(value: Option<&str>, valid: bool, note: Option<&str>) -> Parsed {
    Parsed {
        value: value.map(str::to_owned),
        valid,
        note: note.map(str::to_owned),
    }
}

fn field(name: &str, text: &str) -> Parsed {
    parse_field(name, text).unwrap().unwrap()
}

#[test]
fn nik_keeps_real_digits_and_drops_the_label() {
    assert_eq!(
        text::nik_digits("NIK : 3508210901840002"),
        "3508210901840002"
    );
    // Fifteen real digits: look-alike letters count, the label does not.
    assert_eq!(text::nik_digits("NIK 35O8210901840002"), "3508210901840002");
    assert_eq!(text::nik_digits("N\u{131}\u{212a}: 35O821"), "350821");
    assert_eq!(text::nik_digits("KIN 1"), "11"); // not the label: `I` reads as 1
}

#[test]
fn nik_structure_is_checked() {
    assert_eq!(text::structure_ok("3508210901840002"), Ok(true));
    assert_eq!(text::structure_ok("3508214901840002"), Ok(true)); // a woman: day + 40
    assert_eq!(text::structure_ok("0008210901840002"), Ok(false)); // province
    assert_eq!(text::structure_ok("3500000901840002"), Ok(false)); // district
    assert_eq!(text::structure_ok("3508213102840002"), Ok(false)); // 31 February
    assert_eq!(text::structure_ok("350821090184000"), Ok(false));
    // `str.isdigit` takes a superscript two, `int` does not.
    assert!(text::structure_ok("350821\u{b2}901840002").is_err());
}

#[test]
fn nik_is_parsed_with_a_reason_when_it_is_not_valid() {
    assert_eq!(
        field("nik", "3508210901840002"),
        p(Some("3508210901840002"), true, None)
    );
    assert_eq!(
        field("nik", "350821090184"),
        p(Some("350821090184"), false, Some("panjang 12, harus 16"))
    );
    assert_eq!(
        field("nik", "x"),
        p(None, false, Some("panjang 0, harus 16"))
    );
    assert_eq!(
        field("nik", "9908210901840002"),
        p(
            Some("9908210901840002"),
            false,
            Some("kode provinsi '99' tidak dikenal")
        )
    );
    assert_eq!(
        field("nik", "3508213102840002"),
        p(
            Some("3508213102840002"),
            false,
            Some("tanggal pada NIK tidak valid")
        )
    );
}

#[test]
fn birth_date_and_gender_come_from_the_nik() {
    assert_eq!(
        text::nik_birth(Some("3508210901840002")),
        Ok((Some("09-01-1984".to_owned()), Some("LAKI-LAKI")))
    );
    assert_eq!(
        text::nik_birth(Some("3508214901050002")),
        Ok((Some("09-01-2005".to_owned()), Some("PEREMPUAN")))
    );
    assert_eq!(
        text::nik_birth(Some("3508213102840002")),
        Ok((None, Some("LAKI-LAKI")))
    );
    assert_eq!(text::nik_birth(Some("123")), Ok((None, None)));
    assert_eq!(text::nik_birth(None), Ok((None, None)));
    assert!(text::nik_birth(Some("350821xx01840002")).is_err());
}

#[test]
fn dates_are_found_and_checked() {
    assert_eq!(
        field("tanggal_lahir", "KEDIRI, 09-01-1984"),
        p(Some("09-01-1984"), true, None)
    );
    assert_eq!(
        field("tanggal_lahir", "O9 0l 1984"),
        p(Some("09-01-1984"), true, None)
    );
    assert_eq!(
        field("tanggal_lahir", "31-02-1990"),
        p(Some("31-02-1990"), false, Some("tanggal tidak valid"))
    );
    assert_eq!(
        field("tanggal_lahir", "01-01-0984"),
        p(Some("01-01-984"), true, None)
    );
    assert_eq!(
        field("tanggal_lahir", "9-1-84"),
        p(None, false, Some("format tanggal tidak ditemukan"))
    );
}

#[test]
fn text_fields_are_cleaned() {
    assert_eq!(
        field("nama", "  budi\tsantoso_ "),
        p(Some("BUDI SANTOSO"), true, None)
    );
    assert_eq!(field("alamat", "\u{e9}"), p(None, false, Some("kosong")));
    assert_eq!(
        field("tempat_lahir", "Kediri, 09-01-1984"),
        p(Some("KEDIRI"), true, None)
    );
    assert_eq!(
        field("tempat_lahir", "12-12-2000"),
        p(None, false, Some("kosong"))
    );
    assert_eq!(field("rt", "RT 7"), p(Some("077"), true, None));
    assert_eq!(field("rw", "0O1/0l2"), p(Some("012"), true, None));
    assert_eq!(field("rt", "-"), p(None, false, Some("kosong")));
    assert!(parse_field("foto", "x").is_none());
}

#[test]
fn choices_are_corrected_to_the_list() {
    assert_eq!(
        field("jenis_kelamin", "laki-laki"),
        p(Some("LAKI-LAKI"), true, None)
    );
    assert_eq!(
        field("agama", "1SLAM"),
        p(Some("ISLAM"), true, Some("dikoreksi dari '1SLAM'"))
    );
    assert_eq!(
        field("agama", "ZZZ"),
        p(Some("ZZZ"), false, Some("tidak ada di daftar"))
    );
    assert_eq!(
        field("status_perkawinan", ""),
        p(None, false, Some("kosong"))
    );
    assert_eq!(
        field("gol_darah", "-"),
        p(Some("-"), true, Some("tidak diisi"))
    );
    assert_eq!(
        field("gol_darah", "Gol. Darah : O"),
        p(Some("GOLDARAHO"), false, Some("tidak ada di daftar"))
    );
    assert_eq!(
        field("kewarganegaraan", "WN1"),
        p(Some("WNI"), true, Some("dikoreksi dari 'WN1'"))
    );
}

#[test]
fn provinces_survive_a_cut_off_label() {
    assert_eq!(
        field("provinsi", "PROVINSI JAWA TIMUR"),
        p(Some("JAWA TIMUR"), true, None)
    );
    assert_eq!(
        field("provinsi", "SI JAWA TIMUR"),
        p(
            Some("JAWA TIMUR"),
            true,
            Some("dikoreksi dari 'SI JAWA TIMUR'")
        )
    );
    // Every province holding the word passes the filter; the closest by `ratio` wins.
    assert_eq!(
        field("provinsi", "PAPUA BARAT"),
        p(Some("PAPUA BARAT"), true, None)
    );
    assert_eq!(
        field("provinsi", "PAPUA BARAT BARAT"),
        p(
            Some("PAPUA BARAT DAYA"),
            true,
            Some("dikoreksi dari 'PAPUA BARAT BARAT'")
        )
    );
    assert_eq!(
        field("provinsi", "X"),
        p(Some("X"), false, Some("tidak ada di daftar"))
    );
    assert_eq!(
        field("provinsi", "PROVINSI"),
        p(None, false, Some("kosong"))
    );
}

#[test]
fn best_candidate_is_voted_by_position() {
    let c = |d: &str, w: f64| (d.to_owned(), w);
    // Two agree on the last digit against one.
    let voted = text::pick_best(&[
        c("3508210901840002", 0.9),
        c("3508210901840003", 0.8),
        c("3508210901840002", 0.5),
    ])
    .unwrap();
    assert_eq!(voted.0, "3508210901840002");
    assert!((voted.1 - 0.9 * (1.4 / 2.2)).abs() < 1e-12);
    // No sixteen-digit candidate: the length nearest sixteen, then the surer one.
    assert_eq!(
        text::pick_best(&[
            c("35082109018400", 0.9),
            c("350821090184000", 0.4),
            c("35082109018400021", 0.6)
        ]),
        Ok(c("35082109018400021", 0.6))
    );
    assert_eq!(text::pick_best(&[c("", 0.9)]), Ok(c("", 0.0)));
    // A valid candidate beats a vote that is not valid.
    assert_eq!(
        text::pick_best(&[c("3508213101840002", 0.5), c("3508210002840002", 0.6)])
            .unwrap()
            .0,
        "3508213101840002"
    );
    assert!(text::pick_best(&[c("3508210901840002", 0.0)]).is_err());
    assert_eq!(float(f64::NAN), json!({ "$num": "NaN" }));
}

#[test]
fn a_nik_is_repaired_from_the_birth_date() {
    let fixed = |nik: &str, note| Ok(Some((nik.to_owned(), note)));
    assert_eq!(
        text::repair("3508217777770002", Some("09-01-1984"), Some(false)),
        fixed(
            "3508210901840002",
            "digit 7-12 dikoreksi dari tanggal lahir"
        )
    );
    assert_eq!(
        text::repair("35082109901840002", Some("09-01-1984"), None),
        fixed(
            "3508210901840002",
            "kelebihan 1 digit, dikoreksi dengan tanggal lahir"
        )
    );
    assert_eq!(
        text::repair("350821090184002", Some("09-01-1984"), None),
        Ok(None) // more than one digit could be the missing one
    );
    assert_eq!(
        text::repair("350821091840002", Some("09-01-1984"), None),
        fixed(
            "3508210901840002",
            "kurang 1 digit, disisipkan dengan tanggal lahir"
        )
    );
    assert_eq!(
        text::repair("3508210901840002", Some("10-01-1984"), None),
        Ok(None)
    );
    assert_eq!(text::repair("3508210901840002", None, None), Ok(None));
    assert_eq!(text::repair("", Some("09-01-1984"), None), Ok(None));
    assert!(text::repair("350821", Some("09011984"), None).is_err());
}

#[test]
fn fields_are_checked_against_the_nik() {
    let read = |value: Option<&str>, valid: bool| Checked {
        value: value.map(str::to_owned),
        valid,
        needs_review: !valid,
        note: None,
    };
    let (mut nik, mut tgl, mut jk) = (
        read(Some("3508210901840002"), true),
        read(Some("10-01-1984"), true),
        read(Some("PEREMPUAN"), true),
    );
    let warnings = text::cross_validate(&mut nik, &mut tgl, &mut jk).unwrap();
    assert_eq!(
        warnings,
        [
            "tanggal_lahir '10-01-1984' beda dengan NIK '09-01-1984'",
            "jenis_kelamin 'PEREMPUAN' beda dengan NIK 'LAKI-LAKI'"
        ]
    );
    assert!(tgl.needs_review && jk.needs_review && !nik.needs_review);

    // A date that could not be read is filled from the NIK.
    let (mut nik, mut tgl, mut jk) = (
        read(Some("3508210901840002"), true),
        read(None, false),
        read(None, false),
    );
    assert_eq!(
        text::cross_validate(&mut nik, &mut tgl, &mut jk),
        Ok(vec![])
    );
    assert_eq!(tgl.value.as_deref(), Some("09-01-1984"));
    assert_eq!(tgl.note.as_deref(), Some("diisi dari NIK"));
    assert!(tgl.valid && tgl.needs_review);

    // A NIK with one digit too many is repaired, and says so.
    let (mut nik, mut tgl, mut jk) = (
        read(Some("35082109901840002"), false),
        read(Some("09-01-1984"), true),
        read(Some("LAKI-LAKI"), true),
    );
    let warnings = text::cross_validate(&mut nik, &mut tgl, &mut jk).unwrap();
    assert_eq!(
        warnings,
        ["nik diperbaiki: kelebihan 1 digit, dikoreksi dengan tanggal lahir"]
    );
    assert_eq!(nik.value.as_deref(), Some("3508210901840002"));
    assert!(nik.valid && nik.needs_review);
}
