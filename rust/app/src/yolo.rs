//! The field detector (`model_onnx/exp-2.onnx`, a YOLO export without NMS), with the pre-
//! and postprocessing of `app/detector.py`: letterbox to the model's square input, keep
//! the best box of each class, map it back to the photo.

use anyhow::{Context, Result, bail};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::image_ops::{Rgb, round_half_even};

/// The letterbox is padded with this gray.
const PAD: u8 = 114;

pub struct Yolo {
    session: Session,
    size: usize,
    pub names: Vec<String>,
}

/// The best box of one class: its score and `x1, y1, x2, y2` in the photo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub conf: f32,
    pub bbox: [usize; 4],
}

/// How a photo was fitted into the model's square: the scale, the size it was resized to,
/// and the padding on the left and on top.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    gain: f64,
    w: usize,
    h: usize,
    pad_x: usize,
    pad_y: usize,
}

fn fit(w: usize, h: usize, size: usize) -> Fit {
    let gain = size as f64 / w.max(h) as f64;
    let new_w = (round_half_even(w as f64 * gain) as usize).min(size);
    let new_h = (round_half_even(h as f64 * gain) as usize).min(size);
    Fit {
        gain,
        w: new_w,
        h: new_h,
        pad_x: (size - new_w) / 2,
        pad_y: (size - new_h) / 2,
    }
}

/// The class names Ultralytics writes into the model's metadata, as the text of a Python
/// dict: `{0: 'agama', 1: 'alamat', ...}`.
fn parse_names(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(['\'', '"']) {
        let quote = rest[start..].chars().next().unwrap_or('\'');
        let Some(len) = rest[start + 1..].find(quote) else {
            break;
        };
        names.push(rest[start + 1..start + 1 + len].to_owned());
        rest = &rest[start + len + 2..];
    }
    names
}

/// The best box of each class from the model's output: `4 + classes` rows of `anchors`
/// values, a box as center, width and height.
///
/// The original runs OpenCV's class-aware NMS and then keeps the highest score of each
/// class. NMS never removes the best box of a class, and drops scores equal to the
/// threshold, so that box is the first anchor with the highest score above the threshold.
fn best_per_class(
    data: &[f32],
    classes: usize,
    anchors: usize,
    conf: f32,
    fit: Fit,
    (w, h): (usize, usize),
    size: usize,
) -> Vec<Option<Detection>> {
    let at = |row: usize, a: usize| data[row * anchors + a];
    let mut best: Vec<Option<(f32, usize)>> = vec![None; classes];
    let mut largest = f32::MIN;
    for a in 0..anchors {
        let (mut top, mut top_class) = (f32::MIN, 0);
        for c in 0..classes {
            let score = at(4 + c, a);
            if score > top {
                (top, top_class) = (score, c);
            }
        }
        if top < conf {
            continue;
        }
        largest = (0..4).fold(largest, |m, row| m.max(at(row, a)));
        if top > conf && best[top_class].is_none_or(|(score, _)| top > score) {
            best[top_class] = Some((top, a));
        }
    }
    // A TFLite export gives boxes as fractions of the input, an ONNX one in pixels.
    let unit = if largest <= 2.0 { size as f32 } else { 1.0 };
    let (gain, pad_x, pad_y) = (fit.gain as f32, fit.pad_x as f32, fit.pad_y as f32);
    best.into_iter()
        .map(|found| {
            let (conf, a) = found?;
            let [cx, cy, bw, bh] = [0, 1, 2, 3].map(|row| at(row, a) * unit);
            let x = |v: f32| ((v - pad_x) / gain).clamp(0.0, w as f32) as usize;
            let y = |v: f32| ((v - pad_y) / gain).clamp(0.0, h as f32) as usize;
            Some(Detection {
                conf,
                bbox: [
                    x(cx - bw / 2.0),
                    y(cy - bh / 2.0),
                    x(cx + bw / 2.0),
                    y(cy + bh / 2.0),
                ],
            })
        })
        .collect()
}

/// A session builder that runs on the CPU, as the original's runtimes do.
///
/// `ort` otherwise picks the most efficient device, which on a Mac is CoreML: it computes
/// in lower precision, and the text recognizer then misreads long lines.
pub fn cpu_session(env: &Environment) -> Result<ort::session::builder::SessionBuilder> {
    Session::builder(env)?
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(|error| anyhow::anyhow!("choosing the CPU: {error}"))
}

impl Yolo {
    pub fn load(env: &Environment, path: &std::path::Path, threads: usize) -> Result<Self> {
        let session = cpu_session(env)?
            .with_intra_threads(threads)
            .map_err(|error| anyhow::anyhow!("setting the detector's threads: {error}"))?
            .commit_from_file(path)
            .with_context(|| format!("loading {}", path.display()))?;
        let names = session
            .metadata()?
            .custom("names")
            .map(|text| parse_names(&text))
            .unwrap_or_default();
        if names.is_empty() {
            bail!("{} has no class names in its metadata", path.display());
        }
        let size = session.inputs()[0]
            .dtype()
            .tensor_shape()
            .and_then(|shape| shape.last().copied())
            .and_then(|side| usize::try_from(side).ok())
            .unwrap_or(640);
        Ok(Self {
            session,
            size,
            names,
        })
    }

    /// The best detection of each class, in the order of `names`, with a score above `conf`.
    pub fn detect(&mut self, img: &Rgb, conf: f32) -> Result<Vec<Option<Detection>>> {
        let size = self.size;
        let fit = fit(img.w, img.h, size);
        let mut boxed = Rgb::new(size, size, PAD);
        let resized = if (fit.w, fit.h) == (img.w, img.h) {
            img.clone()
        } else {
            img.resize_linear(fit.w, fit.h)
        };
        boxed.paste(&resized, fit.pad_x, fit.pad_y);

        let plane = size * size;
        let mut input = vec![0f32; 3 * plane];
        for (i, px) in boxed.data.as_chunks::<3>().0.iter().enumerate() {
            for (c, value) in px.iter().enumerate() {
                input[c * plane + i] = f32::from(*value) / 255.0;
            }
        }
        let tensor = Tensor::from_array(([1, 3, size, size], input))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let (rows, anchors) = (shape[1] as usize, shape[2] as usize);
        let classes = rows.checked_sub(4).context("unexpected YOLO output")?;
        Ok(best_per_class(
            data,
            classes,
            anchors,
            conf,
            fit,
            (img.w, img.h),
            size,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_read_from_the_metadata_text() {
        let names = parse_names("{0: 'agama', 1: 'alamat', 9: 'nik', 15: \"tanggal_lahir\"}");
        assert_eq!(names, ["agama", "alamat", "nik", "tanggal_lahir"]);
        assert!(parse_names("{}").is_empty());
    }

    #[test]
    fn a_wide_photo_is_padded_above_and_below() {
        let fit = fit(1280, 720, 640);
        assert_eq!((fit.w, fit.h, fit.pad_x, fit.pad_y), (640, 360, 0, 140));
        assert_eq!(fit.gain, 0.5);
        // An odd gap leaves the extra pixel below, as `(640 - nh) // 2` does.
        assert_eq!(super::fit(1820, 1146, 640).pad_y, 118);
    }

    /// Two classes, three anchors, in a 640 square that holds a 1280 by 720 photo.
    fn output(boxes: [[f32; 4]; 3], scores: [[f32; 2]; 3]) -> Vec<f32> {
        let mut data = vec![0f32; 6 * 3];
        for a in 0..3 {
            for row in 0..4 {
                data[row * 3 + a] = boxes[a][row];
            }
            for c in 0..2 {
                data[(4 + c) * 3 + a] = scores[a][c];
            }
        }
        data
    }

    #[test]
    fn the_best_box_of_each_class_is_mapped_back() {
        let fit = fit(1280, 720, 640);
        let boxes = [
            [320.0, 320.0, 100.0, 40.0],
            [100.0, 200.0, 50.0, 20.0],
            [0.0; 4],
        ];
        let scores = [[0.9, 0.1], [0.6, 0.2], [0.1, 0.25]];
        let found = best_per_class(&output(boxes, scores), 2, 3, 0.25, fit, (1280, 720), 640);
        assert_eq!(
            found[0],
            Some(Detection {
                conf: 0.9,
                bbox: [540, 320, 740, 400]
            })
        );
        // A score equal to the threshold is not a detection.
        assert_eq!(found[1], None);
    }

    #[test]
    fn fractional_boxes_are_scaled_to_pixels_and_clipped() {
        let fit = fit(1280, 720, 640);
        let boxes = [[0.5, 0.5, 0.25, 0.125], [0.95, 0.2, 0.2, 0.2], [0.0; 4]];
        let scores = [[0.9, 0.1], [0.2, 0.8], [0.0, 0.0]];
        let found = best_per_class(&output(boxes, scores), 2, 3, 0.25, fit, (1280, 720), 640);
        assert_eq!(found[0].map(|d| d.bbox), Some([480, 280, 800, 440]));
        // The right edge is past the photo, the top is in the padding.
        assert_eq!(found[1].map(|d| d.bbox), Some([1088, 0, 1280, 104]));
    }
}
