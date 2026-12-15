//! What `/ktp/extract` does with a photo (`app/pipeline.py`): decode, find the fields,
//! read each one, parse it, check the fields against each other.

use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use image::ImageDecoder;
use serde::Serialize;

use crate::config::Config;
use crate::image_ops::Rgb;
use crate::ocr::Ocr;
use crate::text::{self, Checked};
use crate::variants::Variants;
use crate::yolo::{Detection, Yolo};

/// A photo larger than this on its long side is shrunk first.
const MAX_SIDE: usize = 2000;
/// A crop lower than this is enlarged, so that text detection does not miss it.
const MIN_OCR_HEIGHT: usize = 64;
/// With this many fields found, the photo is taken as upright.
const ENOUGH_FIELDS: usize = 10;

pub struct Models {
    yolo: Mutex<Yolo>,
    ocr: Mutex<Ocr>,
    /// The field names, in the detector's class order.
    names: Vec<String>,
    /// The ONNX Runtime environment the sessions run in, kept for as long as they are.
    _env: ort::environment::Environment,
}

/// One field of the card, in the key order of the original's JSON.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Field {
    pub value: Option<String>,
    pub confidence: f64,
    pub valid: bool,
    pub needs_review: bool,
    pub note: Option<String>,
    pub raw: Option<String>,
}

/// The fields by name, in the detector's class order, and the warnings.
#[derive(Debug, PartialEq)]
pub struct Extracted {
    pub fields: Vec<(String, Field)>,
    pub warnings: Vec<String>,
    pub stats: Stats,
}

/// What one extraction did and how long each model took, for the log. It holds counts and
/// times only, never what was read: that is personal data.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// The photo's size as the detector saw it, after shrinking.
    pub width: usize,
    pub height: usize,
    /// Degrees the photo was turned clockwise to find its fields.
    pub turned: u16,
    pub detector_runs: u32,
    pub detected: usize,
    /// OCR runs: one for each field found, more for a NIK that had to be read again.
    pub ocr_runs: u32,
    pub nik_reads: u32,
    pub detect_ms: f64,
    pub ocr_ms: f64,
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// `cv2.imdecode(..., cv2.IMREAD_COLOR)`: the upload as RGB, turned as its EXIF
/// orientation says. `None` for bytes that are not an image.
fn decode(data: &[u8]) -> Option<Rgb> {
    let reader = image::ImageReader::new(std::io::Cursor::new(data))
        .with_guessed_format()
        .ok()?;
    // OpenCV turns JPEG, PNG and TIFF by their EXIF orientation, but not WebP.
    let turned = reader.format() != Some(image::ImageFormat::WebP);
    let mut decoder = reader.into_decoder().ok()?;
    let orientation = decoder.orientation().ok()?;
    let mut img = image::DynamicImage::from_decoder(decoder).ok()?;
    if turned {
        img.apply_orientation(orientation);
    }
    let img = img.into_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Rgb::from_raw(w, h, img.into_raw()).filter(|img| img.w > 0 && img.h > 0)
}

/// `KTPPipeline.decode`: the photo, shrunk when its long side is over `MAX_SIDE`.
pub fn decode_image(data: &[u8]) -> Option<Rgb> {
    let img = decode(data)?;
    let scale = MAX_SIDE as f64 / img.w.max(img.h) as f64;
    Some(if scale < 1.0 {
        img.resize_area_by(scale)
    } else {
        img
    })
}

/// `round(value, 4)`: Python rounds the decimal expansion of the float, as formatting does.
fn round4(value: f64) -> f64 {
    format!("{value:.4}").parse().unwrap_or(value)
}

/// `img[y1 - pad_y : y2 + pad_y, x1 - pad_x : x2 + pad_x]`, cut at the photo's edges, with
/// the padding a share of the box's width and height.
fn padded_crop(img: &Rgb, bbox: [usize; 4], pad_x: f64, pad_y: f64) -> Rgb {
    let [x1, y1, x2, y2] = bbox;
    let px = (x2.saturating_sub(x1) as f64 * pad_x) as usize;
    let py = (y2.saturating_sub(y1) as f64 * pad_y) as usize;
    img.crop(
        x1.saturating_sub(px),
        y1.saturating_sub(py),
        (x2 + px).min(img.w),
        (y2 + py).min(img.h),
    )
}

/// `str.strip()`: Python's whitespace also takes U+001C to U+001F.
fn py_strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// `ktp-ocr ocr <image>`: prints the text lines the OCR finds in an image file, with their
/// scores and boxes. For comparing the OCR with PaddleOCR on one crop; it prints what it
/// reads, so it is not for photos of real cards on a shared machine.
pub fn print_lines(path: &std::path::Path) -> Result<()> {
    let dir = std::env::var("KTP_MODEL_DIR").unwrap_or_else(|_| "model_onnx".to_owned());
    let dir = std::path::Path::new(&dir);
    let env = ort::init().build()?;
    let mut ocr = Ocr::load(
        &env,
        &dir.join("ppocrv5_mobile_det.onnx"),
        &dir.join("latin_ppocrv5_mobile_rec.onnx"),
        &dir.join("latin_ppocrv5_dict.txt"),
    )?;
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let img = decode(&data).context("not an image")?;
    for line in ocr.read(&img)? {
        println!("{:.4} {:?} {:?}", line.score, line.text, line.quad);
    }
    Ok(())
}

/// `ktp-ocr detect <image>`: prints the box and score of each field the detector finds in
/// an image file, as it is (no turning). For comparing the detector with the original's.
pub fn print_boxes(path: &std::path::Path) -> Result<()> {
    let dir = std::env::var("KTP_MODEL_DIR").unwrap_or_else(|_| "model_onnx".to_owned());
    let env = ort::init().build()?;
    let mut yolo = Yolo::load(&env, &std::path::Path::new(&dir).join("exp-2.onnx"), 4)?;
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let img = decode_image(&data).context("not an image")?;
    let found = yolo.detect(&img, 0.25)?;
    for (name, detection) in yolo.names.iter().zip(found) {
        match detection {
            Some(d) => println!("{name} {:?} {:.4}", d.bbox, d.conf),
            None => println!("{name} -"),
        }
    }
    Ok(())
}

impl Models {
    pub fn load(config: &Config) -> Result<Self> {
        let dir = &config.model_dir;
        let env = ort::init().build()?;
        let yolo = Yolo::load(&env, &dir.join("exp-2.onnx"), config.detector_threads)?;
        let ocr = Ocr::load(
            &env,
            &dir.join("ppocrv5_mobile_det.onnx"),
            &dir.join("latin_ppocrv5_mobile_rec.onnx"),
            &dir.join("latin_ppocrv5_dict.txt"),
        )?;
        let names = yolo.names.clone();
        if let Some(unknown) = names.iter().find(|n| text::parse_field(n, "").is_none()) {
            bail!("the detector has a class `{unknown}` that is not a KTP field");
        }
        Ok(Self {
            yolo: Mutex::new(yolo),
            ocr: Mutex::new(ocr),
            names,
            _env: env,
        })
    }

    fn detect(&self, img: &Rgb, conf: f32) -> Result<Vec<Option<Detection>>> {
        self.yolo
            .lock()
            .map_err(|_| anyhow!("the detector is poisoned"))?
            .detect(img, conf)
    }

    /// `_detect_best_rotation`: phone photos are sometimes turned by 90 or 180 degrees.
    /// The photo as it is when it shows enough fields, else the turn that shows the most.
    /// Also the degrees it was turned clockwise, and how often the detector ran.
    fn detect_best_rotation(
        &self,
        img: Rgb,
        conf: f32,
    ) -> Result<(Rgb, Vec<Option<Detection>>, u16, u32)> {
        let count = |found: &[Option<Detection>]| found.iter().flatten().count();
        let found = self.detect(&img, conf)?;
        if count(&found) >= ENOUGH_FIELDS {
            return Ok((img, found, 0, 1));
        }
        let turns = [
            (90, img.rotate_cw()),
            (180, img.rotate_180()),
            (270, img.rot90()),
        ];
        let mut best = (img, found, 0);
        for (degrees, turned) in turns {
            let found = self.detect(&turned, conf)?;
            if count(&found) > count(&best.1) {
                best = (turned, found, degrees);
            }
        }
        Ok((best.0, best.1, best.2, 4))
    }

    /// `FieldOCR.read`: the text of a crop, its lines top to bottom joined by spaces, and
    /// the mean confidence of the lines.
    fn read(&self, crop: &Rgb) -> Result<(String, f64)> {
        if crop.w == 0 || crop.h == 0 {
            bail!("the detected field is empty");
        }
        let enlarged;
        let crop = if crop.h < MIN_OCR_HEIGHT {
            enlarged = crop.resize_cubic_by(MIN_OCR_HEIGHT as f64 / crop.h as f64);
            &enlarged
        } else {
            crop
        };
        let mut lines = self
            .ocr
            .lock()
            .map_err(|_| anyhow!("the OCR models are poisoned"))?
            .read(crop)?;
        if lines.is_empty() {
            return Ok((String::new(), 0.0));
        }
        lines.sort_by(|a, b| a.bbox[1].total_cmp(&b.bbox[1]));
        let texts: Vec<&str> = lines.iter().map(|line| py_strip(&line.text)).collect();
        let total: f64 = lines.iter().map(|line| f64::from(line.score)).sum();
        Ok((texts.join(" "), total / lines.len() as f64))
    }

    /// `_read_nik`: the NIK read from versions of its crop, stopping at the first reading
    /// that can be trusted.
    /// Also how many versions were read.
    fn read_nik(&self, img: &Rgb, bbox: [usize; 4]) -> Result<((String, f64), u32)> {
        // The NIK is often cut at the edges of its box: more room above and below.
        let crop = padded_crop(img, bbox, 0.08, 0.25);
        let mut variants = None::<Variants>;
        let mut cands: Vec<(String, f64)> = Vec::new();
        let mut reads = 0;
        for step in 0..4 {
            reads += 1;
            let (raw, conf) = if step == 0 {
                self.read(&crop)?
            } else {
                if crop.w == 0 || crop.h == 0 {
                    bail!("the detected field is empty");
                }
                let made = variants.get_or_insert_with(|| Variants::new(&crop));
                self.read(&match step {
                    1 => made.clahe(),
                    2 => made.sharpened(),
                    _ => made.binarized(),
                })?
            };
            let digits = text::nik_digits(&raw);
            let ok = text::structure_ok(&digits).map_err(|e| anyhow!(e))?;
            if !digits.is_empty() {
                cands.push((digits, conf));
            }
            if cands.len() == 1 && ok && conf >= 0.95 {
                break; // this reading is convincing on its own
            }
            let best = text::pick_best(&cands).map_err(|e| anyhow!(e))?.0;
            let agree = cands.iter().filter(|(d, _)| *d == best).count();
            if agree >= 2 && text::structure_ok(&best).map_err(|e| anyhow!(e))? {
                break; // two versions agree
            }
        }
        let best = text::pick_best(&cands).map_err(|e| anyhow!(e))?;
        Ok((best, reads))
    }

    /// `KTPPipeline.extract` on a decoded photo.
    pub fn extract(&self, img: Rgb, config: &Config) -> Result<Extracted> {
        if img.w == 0 || img.h == 0 {
            // A photo so thin that shrinking it leaves nothing: `cv2.resize` raises.
            bail!("the photo has no pixels after shrinking");
        }
        let started = Instant::now();
        let (img, found, turned, detector_runs) =
            self.detect_best_rotation(img, config.conf_threshold)?;
        let mut stats = Stats {
            width: img.w,
            height: img.h,
            turned,
            detector_runs,
            detected: found.iter().flatten().count(),
            detect_ms: ms(started),
            ..Stats::default()
        };
        let started = Instant::now();
        let pad = config.crop_pad_ratio;
        let mut fields = Vec::with_capacity(self.names.len());
        for (name, detection) in self.names.iter().zip(found) {
            let Some(detection) = detection else {
                fields.push(Field {
                    value: None,
                    confidence: 0.0,
                    valid: false,
                    needs_review: true,
                    note: Some("field tidak terdeteksi".to_owned()),
                    raw: None,
                });
                continue;
            };
            let (raw, ocr_conf) = if name == "nik" {
                let (read, reads) = self.read_nik(&img, detection.bbox)?;
                stats.nik_reads = reads;
                stats.ocr_runs += reads;
                read
            } else {
                stats.ocr_runs += 1;
                self.read(&padded_crop(&img, detection.bbox, pad, pad))?
            };
            let parsed = text::parse_field(name, &raw)
                .with_context(|| format!("no parser for `{name}`"))?
                .map_err(|e| anyhow!(e))?;
            let confidence = if raw.is_empty() {
                0.0
            } else {
                round4(f64::from(detection.conf).min(ocr_conf))
            };
            fields.push(Field {
                needs_review: !parsed.valid || confidence < config.review_confidence,
                value: parsed.value,
                confidence,
                valid: parsed.valid,
                note: parsed.note,
                raw: Some(raw),
            });
        }
        stats.ocr_ms = ms(started);
        let warnings = cross_validate(&self.names, &mut fields)?;
        let fields = self.names.iter().cloned().zip(fields).collect();
        Ok(Extracted {
            fields,
            warnings,
            stats,
        })
    }
}

/// `_cross_validate` on the fields it reads: `nik`, `tanggal_lahir`, `jenis_kelamin`.
fn cross_validate(names: &[String], fields: &mut [Field]) -> Result<Vec<String>> {
    let mut at = [0usize; 3];
    for (slot, name) in at.iter_mut().zip(["nik", "tanggal_lahir", "jenis_kelamin"]) {
        *slot = names
            .iter()
            .position(|n| n == name)
            .with_context(|| format!("the detector has no class `{name}`"))?;
    }
    let mut checked = at.map(|i| {
        let f = &fields[i];
        Checked {
            value: f.value.clone(),
            valid: f.valid,
            needs_review: f.needs_review,
            note: f.note.clone(),
        }
    });
    let [nik, tgl, jk] = &mut checked;
    let warnings = text::cross_validate(nik, tgl, jk).map_err(|e| anyhow!(e))?;
    for (i, done) in at.into_iter().zip(checked) {
        let f = &mut fields[i];
        (f.value, f.valid, f.needs_review, f.note) =
            (done.value, done.valid, done.needs_review, done.note);
    }
    Ok(warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_to_four_places_is_pythons() {
        assert_eq!(round4(0.930_949_9), 0.9309);
        assert_eq!(round4(0.93095), 0.931); // 0.93095 is just above the half in binary
        assert_eq!(round4(0.5), 0.5);
        assert_eq!(round4(0.0), 0.0);
    }

    #[test]
    fn crops_are_padded_and_cut_at_the_edges() {
        let img = Rgb::new(100, 50, 7);
        let crop = padded_crop(&img, [10, 10, 50, 30], 0.15, 0.15);
        assert_eq!((crop.w, crop.h), (52, 26)); // 6 on each side, 3 above and below
        let edge = padded_crop(&img, [0, 40, 100, 50], 0.08, 0.25);
        assert_eq!((edge.w, edge.h), (100, 12));
        let empty = padded_crop(&img, [20, 20, 20, 20], 0.15, 0.15);
        assert_eq!((empty.w, empty.h), (0, 0));
    }

    #[test]
    fn bytes_that_are_no_image_are_refused() {
        assert!(decode_image(b"notimage").is_none());
        assert!(decode_image(b"").is_none());
    }

    #[test]
    fn a_large_photo_is_shrunk_to_the_limit() {
        let big = image::RgbImage::from_pixel(2500, 1000, image::Rgb([9, 9, 9]));
        let mut png = Vec::new();
        big.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let img = decode_image(&png).unwrap();
        assert_eq!((img.w, img.h), (2000, 800));
        assert_eq!(img.pixel(1999, 799), [9, 9, 9]);
    }

    #[test]
    fn python_whitespace_is_stripped() {
        assert_eq!(py_strip(" \u{1c}NAMA\u{a0}\n"), "NAMA");
    }

    #[test]
    fn the_nik_fills_a_date_that_was_not_read() {
        let names: Vec<String> = ["jenis_kelamin", "nik", "tanggal_lahir"]
            .map(str::to_owned)
            .into();
        let field = |value: Option<&str>, valid: bool| Field {
            value: value.map(str::to_owned),
            confidence: 0.9,
            valid,
            needs_review: !valid,
            note: None,
            raw: value.map(str::to_owned),
        };
        let mut fields = [
            field(Some("PEREMPUAN"), true),
            field(Some("3508210901840002"), true),
            field(None, false),
        ];
        let warnings = cross_validate(&names, &mut fields).unwrap();
        assert_eq!(
            warnings,
            ["jenis_kelamin 'PEREMPUAN' beda dengan NIK 'LAKI-LAKI'"]
        );
        assert!(fields[0].needs_review);
        assert_eq!(fields[2].value.as_deref(), Some("09-01-1984"));
        assert_eq!(fields[2].note.as_deref(), Some("diisi dari NIK"));
        assert_eq!(fields[2].raw, None);
    }
}
