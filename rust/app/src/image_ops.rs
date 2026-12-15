//! The image operations the original takes from OpenCV and NumPy, on an 8-bit RGB image:
//! crop, `cv2.resize` (linear, cubic and area), a cubic warp of a quadrilateral,
//! `cv2.rotate`.
//!
//! The resizes follow OpenCV's sampling (pixel centers at half coordinates, no smoothing
//! when shrinking, edges repeated, cubic with a = -0.75), not the `image` crate's filters,
//! because the models were tuned on OpenCV's output.

/// An RGB image, rows top to bottom, three bytes a pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// OpenCV's cubic coefficient.
const CUBIC_A: f32 = -0.75;

/// The four cubic weights for the pixels at offsets -1, 0, 1, 2 around a sample that lies
/// `t` past the second one.
fn cubic_weights(t: f32) -> [f32; 4] {
    let a = CUBIC_A;
    let w0 = ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a;
    let w1 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let s = 1.0 - t;
    let w2 = ((a + 2.0) * s - (a + 3.0)) * s * s + 1.0;
    [w0, w1, w2, 1.0 - w0 - w1 - w2]
}

fn to_byte(v: f32) -> u8 {
    // The value is clamped to the byte range first, so the cast cannot truncate.
    v.round().clamp(0.0, 255.0) as u8
}

/// Rounds half to even, as Python's `round` and OpenCV's `cvRound` do.
pub fn round_half_even(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}

/// OpenCV's `computeResizeAreaTab`: for a side shrunk from `from` to `to` pixels, `scale`
/// old pixels to a new one, the `(new, old, weight)` triples to sum.
fn area_weights(from: usize, to: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut found = Vec::new();
    for d in 0..to {
        let start = d as f64 * scale;
        let end = start + scale;
        let cell = scale.min(from as f64 - start);
        let last = (end.floor() as usize).min(from - 1);
        let first = (start.ceil() as usize).min(last);
        if first as f64 - start > 1e-3 {
            found.push((d, first - 1, ((first as f64 - start) / cell) as f32));
        }
        for s in first..last {
            found.push((d, s, (1.0 / cell) as f32));
        }
        if end - last as f64 > 1e-3 {
            let part = (end - last as f64).min(1.0).min(cell);
            found.push((d, last, (part / cell) as f32));
        }
    }
    found
}

/// The old pixels one new pixel is made of along one axis: the index of the first (it may
/// lie outside the image, where the edge repeats) and a weight for each, in 1/2048ths.
struct Taps<const N: usize> {
    first: isize,
    weights: [i32; N],
}

/// A weight as OpenCV stores it: a 16-bit count of 1/2048ths.
fn fixed_weight(weight: f32) -> i32 {
    round_half_even(f64::from(weight) * 2048.0).clamp(-32768.0, 32767.0) as i32
}

/// Where new pixel `d` falls among the old ones: the pixel before it and how far past it.
fn source(d: usize, scale: f64) -> (isize, f32) {
    let at = ((d as f64 + 0.5) * scale - 0.5) as f32;
    (at.floor() as isize, at - at.floor())
}

fn linear_taps(from: usize, to: usize, scale: f64) -> Vec<Taps<2>> {
    (0..to)
        .map(|d| {
            let (mut first, mut t) = source(d, scale);
            if first < 0 {
                (first, t) = (0, 0.0);
            }
            if first >= from as isize - 1 {
                (first, t) = (from as isize - 1, 0.0);
            }
            Taps {
                first,
                weights: [fixed_weight(1.0 - t), fixed_weight(t)],
            }
        })
        .collect()
}

fn cubic_taps(to: usize, scale: f64) -> Vec<Taps<4>> {
    (0..to)
        .map(|d| {
            let (first, t) = source(d, scale);
            Taps {
                first: first - 1,
                weights: cubic_weights(t).map(fixed_weight),
            }
        })
        .collect()
}

/// OpenCV's last step of a linear resize, from two rows already weighted along x.
fn finish_linear(sums: [i32; 2], weights: [i32; 2]) -> u8 {
    let part = |k: usize| (weights[k] * (sums[k] >> 4)) >> 16;
    ((part(0) + part(1) + 2) >> 2).clamp(0, 255) as u8
}

/// OpenCV's last step of a cubic resize, from four rows already weighted along x.
fn finish_cubic(sums: [i32; 4], weights: [i32; 4]) -> u8 {
    let total: i32 = sums.iter().zip(weights).map(|(s, w)| s * w).sum();
    ((total + (1 << 21)) >> 22).clamp(0, 255) as u8
}

impl Rgb {
    pub fn new(w: usize, h: usize, fill: u8) -> Self {
        Self {
            w,
            h,
            data: vec![fill; w * h * 3],
        }
    }

    pub fn from_raw(w: usize, h: usize, data: Vec<u8>) -> Option<Self> {
        (data.len() == w * h * 3).then_some(Self { w, h, data })
    }

    /// The pixel at `(x, y)`, with coordinates outside the image moved to its edge.
    fn at(&self, x: isize, y: isize) -> [u8; 3] {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        self.at(x as isize, y as isize)
    }

    pub fn set(&mut self, x: usize, y: usize, px: [u8; 3]) {
        if x < self.w && y < self.h {
            let i = (y * self.w + x) * 3;
            self.data[i..i + 3].copy_from_slice(&px);
        }
    }

    /// `img[y1:y2, x1:x2]` for bounds already inside the image.
    pub fn crop(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> Self {
        let (x2, y2) = (x2.min(self.w), y2.min(self.h));
        let (x1, y1) = (x1.min(x2), y1.min(y2));
        let mut out = Self::new(x2 - x1, y2 - y1, 0);
        for y in y1..y2 {
            let src = &self.data[(y * self.w + x1) * 3..(y * self.w + x2) * 3];
            let row = (y - y1) * out.w * 3;
            out.data[row..row + src.len()].copy_from_slice(src);
        }
        out
    }

    /// Copies `other` into this image with its top-left corner at `(left, top)`.
    pub fn paste(&mut self, other: &Self, left: usize, top: usize) {
        for y in 0..other.h.min(self.h.saturating_sub(top)) {
            let n = other.w.min(self.w.saturating_sub(left)) * 3;
            let src = y * other.w * 3;
            let dst = ((y + top) * self.w + left) * 3;
            self.data[dst..dst + n].copy_from_slice(&other.data[src..src + n]);
        }
    }

    /// One sample at the real position `(sx, sy)`, cubic over the sixteen pixels around it.
    fn sample_cubic(&self, sx: f32, sy: f32) -> [u8; 3] {
        let (x0, y0) = (sx.floor(), sy.floor());
        let (wx, wy) = (cubic_weights(sx - x0), cubic_weights(sy - y0));
        let (x0, y0) = (x0 as isize, y0 as isize);
        let mut acc = [0f32; 3];
        for (j, wyj) in wy.iter().enumerate() {
            for (i, wxi) in wx.iter().enumerate() {
                let px = self.at(x0 + i as isize - 1, y0 + j as isize - 1);
                for k in 0..3 {
                    acc[k] += f32::from(px[k]) * wxi * wyj;
                }
            }
        }
        acc.map(to_byte)
    }

    /// `cv2.resize` on 8-bit pixels: each new pixel is a weighted sum of `N` old ones along
    /// each axis, in OpenCV's fixed-point arithmetic (weights in 1/2048ths, rows first).
    fn resize_fixed<const N: usize>(
        &self,
        w: usize,
        h: usize,
        (xs, ys): (&[Taps<N>], &[Taps<N>]),
        finish: impl Fn([i32; N], [i32; N]) -> u8,
    ) -> Self {
        let mut out = Self::new(w, h, 0);
        if w == 0 || h == 0 || self.w == 0 || self.h == 0 {
            return out;
        }
        // Every old row at the new width.
        let mut rows = vec![0i32; self.h * w * 3];
        for y in 0..self.h {
            for (x, taps) in xs.iter().enumerate() {
                for (k, weight) in taps.weights.iter().enumerate() {
                    let px = self.at(taps.first + k as isize, y as isize);
                    for c in 0..3 {
                        rows[(y * w + x) * 3 + c] += i32::from(px[c]) * weight;
                    }
                }
            }
        }
        let last = self.h as isize - 1;
        for (y, taps) in ys.iter().enumerate() {
            let from: [usize; N] =
                std::array::from_fn(|k| (taps.first + k as isize).clamp(0, last) as usize * w * 3);
            for i in 0..w * 3 {
                let sums = from.map(|row| rows[row + i]);
                out.data[y * w * 3 + i] = finish(sums, taps.weights);
            }
        }
        out
    }

    /// `cv2.resize(img, (w, h))` with the default `INTER_LINEAR`.
    pub fn resize_linear(&self, w: usize, h: usize) -> Self {
        let scale = |from: usize, to: usize| 1.0 / (to as f64 / from as f64);
        let xs = linear_taps(self.w, w, scale(self.w, w));
        let ys = linear_taps(self.h, h, scale(self.h, h));
        self.resize_fixed(w, h, (&xs, &ys), finish_linear)
    }

    /// The size `cv2.resize(img, None, fx=f, fy=f)` gives.
    fn scaled_size(&self, f: f64) -> (usize, usize) {
        let side = |v: usize| round_half_even(v as f64 * f).max(0.0) as usize;
        (side(self.w), side(self.h))
    }

    /// `cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)`: the size is
    /// rounded, and samples are taken `1 / f` apart whatever the rounding did.
    pub fn resize_cubic_by(&self, f: f64) -> Self {
        let (w, h) = self.scaled_size(f);
        let xs = cubic_taps(w, 1.0 / f);
        let ys = cubic_taps(h, 1.0 / f);
        self.resize_fixed(w, h, (&xs, &ys), finish_cubic)
    }

    /// `cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)` for `f` below 1:
    /// each new pixel is the mean of the `1 / f` by `1 / f` old pixels it covers, the ones
    /// on its border counted by the part covered.
    pub fn resize_area_by(&self, f: f64) -> Self {
        let (w, h) = self.scaled_size(f);
        let mut out = Self::new(w, h, 0);
        if w == 0 || h == 0 {
            return out;
        }
        let n = (1.0 / f).round() as usize;
        if 1.0 / f == n as f64 && w * n <= self.w && h * n <= self.h {
            return self.shrunk_by(n, w, h);
        }
        let (xs, ys) = (
            area_weights(self.w, w, 1.0 / f),
            area_weights(self.h, h, 1.0 / f),
        );
        // Every old row shrunk to the new width.
        let mut rows = vec![0f32; self.h * w * 3];
        for y in 0..self.h {
            for &(dx, sx, weight) in &xs {
                for k in 0..3 {
                    rows[(y * w + dx) * 3 + k] +=
                        f32::from(self.data[(y * self.w + sx) * 3 + k]) * weight;
                }
            }
        }
        let mut sums = vec![0f32; w * h * 3];
        for &(dy, sy, weight) in &ys {
            let (from, to) = (sy * w * 3, dy * w * 3);
            for i in 0..w * 3 {
                sums[to + i] += rows[from + i] * weight;
            }
        }
        for (px, sum) in out.data.iter_mut().zip(sums) {
            *px = round_half_even(f64::from(sum)).clamp(0.0, 255.0) as u8;
        }
        out
    }

    /// The quadrilateral `quad` (top-left, top-right, bottom-right, bottom-left) straightened
    /// into a `w` by `h` image, cubic, with the image's edge repeated outside it. For the
    /// near-rectangles text detection returns this is `cv2.warpPerspective`.
    pub fn warp_quad(&self, quad: [[f32; 2]; 4], w: usize, h: usize) -> Self {
        let mut out = Self::new(w, h, 0);
        let [p0, p1, p2, p3] = quad;
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let along = |k: usize| {
                    let top = p0[k] + (p1[k] - p0[k]) * u;
                    let bottom = p3[k] + (p2[k] - p3[k]) * u;
                    top + (bottom - top) * v
                };
                out.set(x, y, self.sample_cubic(along(0), along(1)));
            }
        }
        out
    }

    /// OpenCV's fast path of an area resize by a whole factor: the mean of each `n` by `n`
    /// block, a half rounded up for 2 by 2 blocks and to even for larger ones.
    fn shrunk_by(&self, n: usize, w: usize, h: usize) -> Self {
        let mut out = Self::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                let mut sums = [0u32; 3];
                for by in 0..n {
                    for bx in 0..n {
                        let px = self.pixel(x * n + bx, y * n + by);
                        for c in 0..3 {
                            sums[c] += u32::from(px[c]);
                        }
                    }
                }
                let mean = |sum: u32| {
                    if n == 2 {
                        ((sum + 2) >> 2) as u8
                    } else {
                        let scaled = sum as f32 * (1.0 / (n * n) as f32);
                        round_half_even(f64::from(scaled)).clamp(0.0, 255.0) as u8
                    }
                };
                out.set(x, y, sums.map(mean));
            }
        }
        out
    }

    /// `cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)`.
    pub fn rotate_cw(&self) -> Self {
        let mut out = Self::new(self.h, self.w, 0);
        for y in 0..self.h {
            for x in 0..self.w {
                out.set(self.h - 1 - y, x, self.pixel(x, y));
            }
        }
        out
    }

    /// `cv2.rotate(img, cv2.ROTATE_180)`.
    pub fn rotate_180(&self) -> Self {
        let mut out = self.clone();
        let pixels = out.data.as_chunks_mut::<3>().0.iter_mut();
        for (to, from) in pixels.zip(self.data.as_chunks::<3>().0.iter().rev()) {
            *to = *from;
        }
        out
    }

    /// `np.rot90(img)` and `cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)`: a quarter
    /// turn counterclockwise.
    pub fn rot90(&self) -> Self {
        let mut out = Self::new(self.h, self.w, 0);
        for y in 0..self.h {
            for x in 0..self.w {
                out.set(y, self.w - 1 - x, self.pixel(x, y));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: usize, h: usize) -> Rgb {
        let mut img = Rgb::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                img.set(x, y, [(x * 10) as u8, (y * 10) as u8, 7]);
            }
        }
        img
    }

    #[test]
    fn same_size_resize_is_identity() {
        let img = gradient(6, 5);
        assert_eq!(img.resize_linear(6, 5), img);
        assert_eq!(img.resize_cubic_by(1.0), img);
    }

    #[test]
    fn linear_doubling_matches_opencv() {
        // cv2.resize(np.array([[0, 100]], np.uint8), (4, 1)) is [[0, 25, 75, 100]].
        let mut img = Rgb::new(2, 1, 0);
        img.set(1, 0, [100, 100, 100]);
        let row: Vec<u8> = img
            .resize_linear(4, 1)
            .data
            .chunks(3)
            .map(|p| p[0])
            .collect();
        assert_eq!(row, [0, 25, 75, 100]);
    }

    #[test]
    fn cubic_weights_sum_to_one() {
        for t in [0.0, 0.25, 0.5, 0.9] {
            let w = cubic_weights(t);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        assert_eq!(cubic_weights(0.0), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn crop_paste_and_rot90() {
        let img = gradient(4, 3);
        let part = img.crop(1, 1, 3, 3);
        assert_eq!((part.w, part.h), (2, 2));
        assert_eq!(part.pixel(0, 0), img.pixel(1, 1));
        let mut canvas = Rgb::new(4, 3, 114);
        canvas.paste(&part, 2, 1);
        assert_eq!(canvas.pixel(3, 2), img.pixel(2, 2));
        assert_eq!(canvas.pixel(0, 0), [114; 3]);
        let turned = img.rot90();
        assert_eq!((turned.w, turned.h), (3, 4));
        assert_eq!(turned.pixel(0, 3), img.pixel(0, 0));
        assert_eq!(turned.pixel(0, 0), img.pixel(3, 0));
    }

    #[test]
    fn quarter_and_half_turns() {
        let img = gradient(4, 3);
        let cw = img.rotate_cw();
        assert_eq!((cw.w, cw.h), (3, 4));
        assert_eq!(cw.pixel(2, 0), img.pixel(0, 0));
        assert_eq!(cw.pixel(0, 0), img.pixel(0, 2));
        assert_eq!(cw.rot90(), img);
        let half = img.rotate_180();
        assert_eq!(half.pixel(0, 0), img.pixel(3, 2));
        assert_eq!(half.rotate_180(), img);
        assert_eq!(cw.rotate_cw(), half);
    }

    #[test]
    fn area_shrinking_averages_whole_and_part_pixels() {
        // cv2.resize(np.array([[0, 100, 200, 100]], np.uint8), None, fx=.5, fy=1, INTER_AREA)
        // is [[50, 150]].
        let row = |values: &[u8]| {
            let data = values.iter().flat_map(|&v| [v, v, v]).collect();
            Rgb::from_raw(values.len(), 1, data).unwrap()
        };
        let reds = |img: Rgb| img.data.chunks(3).map(|p| p[0]).collect::<Vec<u8>>();
        let mut square = row(&[0, 100, 200, 100]);
        square.data = square.data.repeat(2);
        square.h = 2;
        assert_eq!(reds(square.resize_area_by(0.5)), [50, 150]);
        // Three pixels into two: each new pixel covers one old pixel and half of the middle.
        assert_eq!(
            area_weights(3, 2, 1.5),
            [
                (0, 0, 1.0 / 1.5),
                (0, 1, 0.5 / 1.5),
                (1, 1, 0.5 / 1.5),
                (1, 2, 1.0 / 1.5)
            ]
        );
    }

    #[test]
    fn cubic_enlarging_by_a_factor_rounds_the_size() {
        let img = gradient(5, 3);
        let big = img.resize_cubic_by(64.0 / 3.0);
        assert_eq!((big.w, big.h), (107, 64));
        assert_eq!(img.resize_cubic_by(1.0), img);
    }

    /// `tests/fixtures` holds what OpenCV 4.10 (arm64) made of a synthetic photo.
    #[test]
    fn resizes_are_opencvs_bit_for_bit() {
        let photo = |w, h, bytes: &[u8]| Rgb::from_raw(w, h, bytes.to_vec()).unwrap();
        let big = photo(
            300,
            170,
            include_bytes!("../tests/fixtures/area_300x170.rgb"),
        );
        let low = photo(46, 30, include_bytes!("../tests/fixtures/low_46x30.rgb"));
        let same = |ours: Rgb, theirs: &[u8]| ours.data == theirs;
        assert!(same(
            big.resize_area_by(0.37),
            include_bytes!("../tests/fixtures/area_out_111x63.rgb")
        ));
        assert!(same(
            low.resize_cubic_by(64.0 / 30.0),
            include_bytes!("../tests/fixtures/cubic_out_98x64.rgb")
        ));
        assert!(same(
            big.resize_linear(105, 60),
            include_bytes!("../tests/fixtures/linear_out_105x60.rgb")
        ));
        assert!(same(
            big.resize_linear(431, 48),
            include_bytes!("../tests/fixtures/linear_out_431x48.rgb")
        ));
        let noise = photo(60, 36, include_bytes!("../tests/fixtures/half_60x36.rgb"));
        assert!(same(
            noise.resize_area_by(0.5),
            include_bytes!("../tests/fixtures/half_out_30x18.rgb")
        ));
        assert!(same(
            noise.resize_area_by(0.25),
            include_bytes!("../tests/fixtures/half_out_15x9.rgb")
        ));
        // Enlarging along both axes, OpenCV's NEON code rounds a few pixels the other way.
        let ours = big.resize_linear(640, 363);
        let theirs = include_bytes!("../tests/fixtures/linear_out_640x363.rgb");
        let off = ours.data.iter().zip(theirs).filter(|(a, b)| a != b);
        assert!(off.clone().count() * 1000 < theirs.len());
        assert!(off.into_iter().all(|(a, b)| a.abs_diff(*b) == 1));
    }

    #[test]
    fn warp_of_an_upright_rectangle_is_a_crop() {
        let img = gradient(8, 8);
        let quad = [[2.0, 1.0], [6.0, 1.0], [6.0, 4.0], [2.0, 4.0]];
        assert_eq!(img.warp_quad(quad, 4, 3), img.crop(2, 1, 6, 4));
    }

    #[test]
    fn rounding_is_half_to_even() {
        assert_eq!(round_half_even(0.5), 0.0);
        assert_eq!(round_half_even(1.5), 2.0);
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(-0.5), 0.0);
        assert_eq!(round_half_even(2.4), 2.0);
    }
}
