//! The versions of a NIK crop that `variants` in `app/nik.py` makes for the OCR to read
//! again: contrast-equalized, sharpened, black and white. Each follows what the OpenCV
//! call it replaces computes.

use crate::image_ops::{Rgb, round_half_even};

/// An 8-bit gray image, rows top to bottom.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

fn to_byte(v: f64) -> u8 {
    round_half_even(v).clamp(0.0, 255.0) as u8
}

/// The index of `i` in a side of `len` pixels, mirrored at the ends without repeating the
/// end pixel (`BORDER_REFLECT_101`).
fn reflect(i: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let (mut i, last) = (i, len as isize - 1);
    while i < 0 || i > last {
        i = if i < 0 { -i } else { 2 * last - i };
    }
    i as usize
}

fn replicate(i: isize, len: usize) -> usize {
    i.clamp(0, len as isize - 1) as usize
}

/// `cv2.getGaussianKernel(size, sigma)` for a positive sigma.
fn gaussian_kernel(size: usize, sigma: f64) -> Vec<f64> {
    let middle = (size as f64 - 1.0) / 2.0;
    let raw: Vec<f64> = (0..size)
        .map(|i| (-(i as f64 - middle).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = raw.iter().sum();
    raw.into_iter().map(|v| v / sum).collect()
}

/// The kernel in 1/256ths, as OpenCV's bit-exact blur of 8-bit images uses it: each half
/// is rounded with the error carried to the next tap, and the middle takes what is left.
fn fixed_kernel(kernel: &[f64]) -> Vec<i64> {
    let (n, half) = (kernel.len(), kernel.len() / 2);
    let mut fixed = vec![0i64; n];
    let (mut carried, mut sum) = (0.0, 0);
    for i in 0..half {
        let wanted = kernel[i] * 256.0 + carried;
        let tap = round_half_even(wanted) as i64;
        carried = wanted - tap as f64;
        (fixed[i], fixed[n - 1 - i]) = (tap, tap);
        sum += 2 * tap;
    }
    fixed[half] = 256 - sum;
    fixed
}

impl Gray {
    /// `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`, in OpenCV's fixed-point weights.
    pub fn from_rgb(img: &Rgb) -> Self {
        let data = img
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                let sum = u32::from(p[0]) * 9798 + u32::from(p[1]) * 19235 + u32::from(p[2]) * 3735;
                ((sum + (1 << 14)) >> 15) as u8
            })
            .collect();
        Self {
            w: img.w,
            h: img.h,
            data,
        }
    }

    /// `cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)`.
    pub fn to_rgb(&self) -> Rgb {
        Rgb {
            w: self.w,
            h: self.h,
            data: self.data.iter().flat_map(|&v| [v, v, v]).collect(),
        }
    }

    /// `cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)`.
    pub fn doubled(&self) -> Self {
        let big = self.to_rgb().resize_cubic_by(2.0);
        Self {
            w: big.w,
            h: big.h,
            data: big.data.as_chunks::<3>().0.iter().map(|p| p[0]).collect(),
        }
    }

    /// `cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)`: the
    /// histogram of each tile is clipped and equalized, and a pixel takes the value its four
    /// nearest tiles give it, weighted by distance.
    pub fn clahe(&self, clip: f64, tiles: usize) -> Self {
        if self.w == 0 || self.h == 0 {
            return self.clone();
        }
        // Tiles are cut from the image widened to a multiple of the grid, mirrored. When
        // either side needs it OpenCV widens both, a side that already fits by a whole grid.
        let fits = self.w.is_multiple_of(tiles) && self.h.is_multiple_of(tiles);
        let pad = |v: usize| if fits { v } else { v + tiles - v % tiles };
        let (pw, ph) = (pad(self.w), pad(self.h));
        let (tw, th) = (pw / tiles, ph / tiles);
        let area = tw * th;
        let limit = ((clip * area as f64 / 256.0) as i64).max(1);
        let scale = 255.0f32 / area as f32;
        let mut luts = vec![[0u8; 256]; tiles * tiles];
        for (t, lut) in luts.iter_mut().enumerate() {
            let (tx, ty) = (t % tiles, t / tiles);
            let mut hist = [0i64; 256];
            for y in ty * th..(ty + 1) * th {
                for x in tx * tw..(tx + 1) * tw {
                    // Beyond the right and bottom edges the widened image mirrors.
                    let sx = if x < self.w { x } else { 2 * self.w - x - 2 };
                    let sy = if y < self.h { y } else { 2 * self.h - y - 2 };
                    let (sx, sy) = (sx.min(self.w - 1), sy.min(self.h - 1));
                    hist[usize::from(self.data[sy * self.w + sx])] += 1;
                }
            }
            let mut clipped = 0;
            for count in &mut hist {
                if *count > limit {
                    clipped += *count - limit;
                    *count = limit;
                }
            }
            let (batch, mut residual) = (clipped / 256, clipped % 256);
            for count in &mut hist {
                *count += batch;
            }
            if residual > 0 {
                let step = (256 / residual).max(1) as usize;
                let mut i = 0;
                while i < 256 && residual > 0 {
                    hist[i] += 1;
                    i += step;
                    residual -= 1;
                }
            }
            let mut sum = 0i64;
            for (value, count) in lut.iter_mut().zip(hist) {
                sum += count;
                *value = to_byte(f64::from(sum as f32 * scale));
            }
        }
        // The two tiles around a coordinate and the weight of the second.
        let around = |v: usize, tile: usize| {
            let at = v as f32 * (1.0 / tile as f32) - 0.5;
            let first = at.floor();
            let clamp = |t: f32| (t.max(0.0) as usize).min(tiles - 1);
            (clamp(first), clamp(first + 1.0), at - first)
        };
        let mut out = self.clone();
        for y in 0..self.h {
            let (ty1, ty2, ya) = around(y, th);
            for x in 0..self.w {
                let (tx1, tx2, xa) = around(x, tw);
                let v = usize::from(self.data[y * self.w + x]);
                let lut = |ty: usize, tx: usize| f32::from(luts[ty * tiles + tx][v]);
                let top = lut(ty1, tx1) * (1.0 - xa) + lut(ty1, tx2) * xa;
                let bottom = lut(ty2, tx1) * (1.0 - xa) + lut(ty2, tx2) * xa;
                out.data[y * self.w + x] = to_byte(f64::from(top * (1.0 - ya) + bottom * ya));
            }
        }
        out
    }

    /// `cv2.GaussianBlur(gray, (0, 0), sigma)`: the kernel size follows from sigma, the
    /// arithmetic is OpenCV's fixed-point one for 8-bit images, edges mirror.
    pub fn blurred(&self, sigma: f64) -> Self {
        let size = (round_half_even(sigma * 6.0 + 1.0) as usize) | 1;
        let kernel = fixed_kernel(&gaussian_kernel(size, sigma));
        let half = (size / 2) as isize;
        let mut rows = vec![0i64; self.w * self.h];
        for y in 0..self.h {
            for x in 0..self.w {
                rows[y * self.w + x] = (0..size)
                    .map(|k| {
                        let sx = reflect(x as isize + k as isize - half, self.w);
                        i64::from(self.data[y * self.w + sx]) * kernel[k]
                    })
                    .sum();
            }
        }
        let mut out = self.clone();
        for y in 0..self.h {
            for x in 0..self.w {
                let sum: i64 = (0..size)
                    .map(|k| {
                        rows[reflect(y as isize + k as isize - half, self.h) * self.w + x]
                            * kernel[k]
                    })
                    .sum();
                out.data[y * self.w + x] = ((sum + (1 << 15)) >> 16).clamp(0, 255) as u8;
            }
        }
        out
    }

    /// `cv2.addWeighted(self, a, other, b, 0)`.
    pub fn weighted(&self, a: f64, other: &Self, b: f64) -> Self {
        let mix = |(&x, &y)| to_byte(f64::from(x) * a + f64::from(y) * b);
        Self {
            w: self.w,
            h: self.h,
            data: self.data.iter().zip(&other.data).map(mix).collect(),
        }
    }

    /// `cv2.adaptiveThreshold(gray, 255, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, block,
    /// delta)`: white where a pixel is more than `-delta` above the Gaussian mean of the
    /// `block` by `block` pixels around it, edges repeated.
    pub fn binarized(&self, block: usize, delta: i32) -> Self {
        let sigma = 0.3 * ((block as f64 - 1.0) * 0.5 - 1.0) + 0.8;
        let kernel: Vec<f32> = gaussian_kernel(block, sigma)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let half = (block / 2) as isize;
        let mut rows = vec![0f32; self.w * self.h];
        for y in 0..self.h {
            for x in 0..self.w {
                rows[y * self.w + x] = (0..block)
                    .map(|k| {
                        let sx = replicate(x as isize + k as isize - half, self.w);
                        f32::from(self.data[y * self.w + sx]) * kernel[k]
                    })
                    .sum();
            }
        }
        let mut out = self.clone();
        for y in 0..self.h {
            for x in 0..self.w {
                let mean: f32 = (0..block)
                    .map(|k| {
                        rows[replicate(y as isize + k as isize - half, self.h) * self.w + x]
                            * kernel[k]
                    })
                    .sum();
                let mean = i32::from(to_byte(f64::from(mean)));
                let above = i32::from(self.data[y * self.w + x]) - mean > -delta;
                out.data[y * self.w + x] = if above { 255 } else { 0 };
            }
        }
        out
    }
}

/// The steps of `variants` after the crop itself, each made only when asked for: the OCR
/// stops at the first reading it trusts.
pub struct Variants {
    clahe: Gray,
}

impl Variants {
    /// Gray, twice the size when the crop is under 120 pixels high, contrast-equalized.
    pub fn new(crop: &Rgb) -> Self {
        let gray = Gray::from_rgb(crop);
        let gray = if crop.h < 120 { gray.doubled() } else { gray };
        Self {
            clahe: gray.clahe(3.0, 4),
        }
    }

    pub fn clahe(&self) -> Rgb {
        self.clahe.to_rgb()
    }

    pub fn sharpened(&self) -> Rgb {
        let blur = self.clahe.blurred(1.2);
        self.clahe.weighted(1.8, &blur, -0.8).to_rgb()
    }

    pub fn binarized(&self) -> Rgb {
        self.clahe.binarized(31, 12).to_rgb()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Gray {
        let data = (0..w * h).map(|i| f(i % w, i / w)).collect();
        Gray { w, h, data }
    }

    #[test]
    fn gray_uses_opencv_weights() {
        let img = Rgb::from_raw(3, 1, vec![255, 0, 0, 0, 255, 0, 0, 0, 255]).unwrap();
        assert_eq!(Gray::from_rgb(&img).data, [76, 150, 29]);
        let wide = Rgb::from_raw(
            200,
            121,
            include_bytes!("../tests/fixtures/wide_200x121.rgb").to_vec(),
        );
        let theirs: &[u8] = include_bytes!("../tests/fixtures/wide_gray_200x121.gray");
        assert_eq!(Gray::from_rgb(&wide.unwrap()).data, theirs);
        assert_eq!(Gray::from_rgb(&Rgb::new(2, 2, 200)).data, [200; 4]);
    }

    #[test]
    fn borders_mirror_or_repeat() {
        assert_eq!(
            [-2, -1, 0, 4, 5, 6].map(|i| reflect(i, 5)),
            [2, 1, 0, 4, 3, 2]
        );
        assert_eq!([-2, 0, 4, 7].map(|i| replicate(i, 5)), [0, 0, 4, 4]);
        assert_eq!(reflect(-3, 1), 0);
    }

    #[test]
    fn the_blur_kernel_sums_to_one() {
        // cv2.getGaussianKernel(9, 1.2) starts 0.00128538, 0.0146086, 0.08290719.
        let kernel = gaussian_kernel(9, 1.2);
        assert!((kernel[0] - 0.001_285_38).abs() < 1e-7 && (kernel[2] - 0.082_907_19).abs() < 1e-7);
        let fixed = fixed_kernel(&kernel);
        assert_eq!(fixed.iter().sum::<i64>(), 256);
        assert_eq!(fixed[0], fixed[8]);
        assert!(fixed[4] > fixed[3]);
    }

    #[test]
    fn a_flat_image_stays_flat_when_blurred_and_sharpened() {
        let flat = gray(12, 9, |_, _| 90);
        assert_eq!(flat.blurred(1.2), flat);
        assert_eq!(flat.weighted(1.8, &flat.blurred(1.2), -0.8), flat);
        // Nothing is 12 below the local mean, so everything is white.
        assert_eq!(flat.binarized(31, 12).data, vec![255; 12 * 9]);
    }

    #[test]
    fn a_dark_stroke_on_a_light_ground_turns_black() {
        let img = gray(40, 40, |x, _| if (18..22).contains(&x) { 20 } else { 220 });
        let out = img.binarized(31, 12);
        assert_eq!(out.data[20 * 40 + 20], 0);
        assert_eq!(out.data[20 * 40 + 5], 255);
    }

    #[test]
    fn clahe_spreads_a_narrow_range_and_keeps_order() {
        let img = gray(64, 64, |x, _| 100 + (x / 8) as u8);
        let out = img.clahe(3.0, 4);
        let (min, max) = (
            out.data.iter().min().unwrap(),
            out.data.iter().max().unwrap(),
        );
        assert!(max - min > 7, "contrast was not raised: {min}..{max}");
        // A size that is not a multiple of the grid is handled by mirroring.
        assert_eq!(
            gray(30, 21, |x, y| (x * y) as u8).clahe(3.0, 4).data.len(),
            30 * 21
        );
    }

    /// How far `ours` is from what OpenCV 4.10 computed: the share of pixels that differ,
    /// and the largest difference.
    fn distance(ours: &[u8], theirs: &[u8]) -> (f64, u8) {
        assert_eq!(ours.len(), theirs.len());
        let differing = ours.iter().zip(theirs).filter(|(a, b)| a != b).count();
        let largest = ours.iter().zip(theirs).map(|(a, b)| a.abs_diff(*b)).max();
        (differing as f64 / ours.len() as f64, largest.unwrap_or(0))
    }

    /// `tests/fixtures` holds what `variants` in `app/nik.py` made of two synthetic crops
    /// (OpenCV 4.10, arm64): one low enough to be doubled, one not.
    #[test]
    fn variants_are_opencvs_bit_for_bit() {
        let low = Rgb::from_raw(
            46,
            30,
            include_bytes!("../tests/fixtures/low_46x30.rgb").to_vec(),
        );
        let high = Rgb::from_raw(
            50,
            130,
            include_bytes!("../tests/fixtures/high_50x130.rgb").to_vec(),
        );
        let odd = Rgb::from_raw(
            47,
            30,
            include_bytes!("../tests/fixtures/odd_47x30.rgb").to_vec(),
        );
        let wide = Rgb::from_raw(
            200,
            121,
            include_bytes!("../tests/fixtures/wide_200x121.rgb").to_vec(),
        );
        let cases: [(Variants, [&[u8]; 3]); 4] = [
            // Colour crops where only one side is a multiple of the grid.
            (
                Variants::new(&odd.unwrap()),
                [
                    include_bytes!("../tests/fixtures/odd_clahe_94x60.gray"),
                    include_bytes!("../tests/fixtures/odd_sharp_94x60.gray"),
                    include_bytes!("../tests/fixtures/odd_binar_94x60.gray"),
                ],
            ),
            (
                Variants::new(&wide.unwrap()),
                [
                    include_bytes!("../tests/fixtures/wide_clahe_200x121.gray"),
                    include_bytes!("../tests/fixtures/wide_sharp_200x121.gray"),
                    include_bytes!("../tests/fixtures/wide_binar_200x121.gray"),
                ],
            ),
            (
                Variants::new(&low.unwrap()),
                [
                    include_bytes!("../tests/fixtures/low_clahe_92x60.gray"),
                    include_bytes!("../tests/fixtures/low_sharp_92x60.gray"),
                    include_bytes!("../tests/fixtures/low_binar_92x60.gray"),
                ],
            ),
            (
                Variants::new(&high.unwrap()),
                [
                    include_bytes!("../tests/fixtures/high_clahe_50x130.gray"),
                    include_bytes!("../tests/fixtures/high_sharp_50x130.gray"),
                    include_bytes!("../tests/fixtures/high_binar_50x130.gray"),
                ],
            ),
        ];
        for (made, [clahe, sharp, binar]) in cases {
            let gray = |img: Rgb| {
                img.data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|p| p[0])
                    .collect::<Vec<u8>>()
            };
            let found = [
                distance(&gray(made.clahe()), clahe),
                distance(&gray(made.sharpened()), sharp),
                distance(&gray(made.binarized()), binar),
            ];
            assert_eq!(found, [(0.0, 0); 3]);
        }
    }

    #[test]
    fn a_low_crop_is_doubled_before_equalizing() {
        let low = Variants::new(&Rgb::new(50, 30, 128));
        assert_eq!((low.clahe().w, low.clahe().h), (100, 60));
        let high = Variants::new(&Rgb::new(50, 130, 128));
        assert_eq!((high.sharpened().w, high.binarized().h), (50, 130));
    }
}
