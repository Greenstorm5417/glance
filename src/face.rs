//! Face detection (YuNet), alignment and embedding (SFace) on 8-bit grey images.

use crate::nn::Model;
use std::io;
use std::path::Path;

pub const DIM: usize = 128;
pub const CROP: usize = 112;
pub type Embedding = [f32; DIM];

#[derive(Clone, Copy)]
pub struct Image<'a> {
    pub w: usize,
    pub h: usize,
    pub px: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    /// left, top, width, height
    pub rect: [f32; 4],
    pub score: f32,
    /// Eyes, nose tip, mouth corners, in SFace's order.
    pub pts: [[f32; 2]; 5],
}

pub struct Detector(Model);
pub struct Embedder(Model);

const SCORE_MIN: f32 = 0.7;
const NMS_IOU: f32 = 0.3;

impl Detector {
    pub fn open(path: &Path) -> io::Result<Detector> {
        let m = Model::open(path)?;
        if m.len() != 39 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not the detector model",
            ));
        }
        Ok(Detector(m))
    }

    /// Find faces, best first. The image is halved before detection.
    pub fn detect(&self, img: Image) -> Vec<Face> {
        let (hw, hh) = (img.w / 2, img.h / 2);
        let (w, h) = (hw.next_multiple_of(32), hh.next_multiple_of(32));
        let net = &self.0;
        let size = |s: usize| (w / s, h / s);
        let run = |r: std::ops::Range<usize>, s: usize, src: &[f32]| {
            let (w, h) = size(s);
            let mut out = vec![0.0; net.out_len(r.clone(), w, h)];
            let row = src.len() / h;
            net.run(
                r,
                (w, h),
                &mut |y, d| d.copy_from_slice(&src[y * row..][..row]),
                &mut out,
            );
            out
        };

        let mut p8 = vec![0.0; net.out_len(0..17, w, h)];
        let mut half = |y: usize, d: &mut [f32]| {
            d.fill(0.0);
            if y < hh {
                let (a, b) = img.px[2 * y * img.w..].split_at(img.w);
                for (x, d) in d[..hw].iter_mut().enumerate() {
                    let s = |r: &[u8]| r[2 * x] as u32 + r[2 * x + 1] as u32;
                    *d = (s(a) + s(b)) as f32 * 0.25;
                }
            }
        };
        net.run(0..17, (w, h), &mut half, &mut p8);
        let mut p16 = run(17..22, 8, &p8);
        let mut p32 = run(22..29, 16, &p16);

        let mut found = Vec::new();
        let up = |fine: &mut [f32], coarse: &[f32], s: usize| {
            let ((fw, fh), (cw, _)) = (size(s), size(2 * s));
            let c = fine.len() / (fw * fh);
            for y in 0..fh {
                for x in 0..fw {
                    let src = &coarse[(y / 2 * cw + x / 2) * c..][..c];
                    for (d, s) in fine[(y * fw + x) * c..][..c].iter_mut().zip(src) {
                        *d += s;
                    }
                }
            }
        };
        up(&mut p16, &p32, 16);
        net.run_in_place(29..31, size(16), &mut p16);
        up(&mut p8, &p16, 8);
        net.run_in_place(31..33, size(8), &mut p8);
        for (p, r, s) in [
            (&mut p8, 33..35, 8),
            (&mut p16, 35..37, 16),
            (&mut p32, 37..39, 32),
        ] {
            net.run_in_place(r, size(s), p);
            decode(p, size(s).0, s as f32, &mut found);
        }
        suppress(found)
    }
}

fn decode(head: &[f32], w: usize, s: f32, out: &mut Vec<Face>) {
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    for (i, v) in head.as_chunks::<16>().0.iter().enumerate() {
        let score = (sig(v[0]) * sig(v[1])).sqrt();
        if score.is_nan() || score < SCORE_MIN {
            continue;
        }
        let (c, r) = ((i % w) as f32, (i / w) as f32);
        // Back to full-resolution coordinates: detection ran at half size.
        let k = 2.0 * s;
        let (bw, bh) = (v[4].exp() * k, v[5].exp() * k);
        out.push(Face {
            rect: [(c + v[2]) * k - bw / 2.0, (r + v[3]) * k - bh / 2.0, bw, bh],
            score,
            pts: std::array::from_fn(|n| [(v[6 + 2 * n] + c) * k, (v[7 + 2 * n] + r) * k]),
        });
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let over = |i: usize| ((a[i] + a[i + 2]).min(b[i] + b[i + 2]) - a[i].max(b[i])).max(0.0);
    let inter = over(0) * over(1);
    inter / (a[2] * a[3] + b[2] * b[3] - inter)
}

fn suppress(mut v: Vec<Face>) -> Vec<Face> {
    v.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Face> = Vec::new();
    for f in v {
        if keep.iter().all(|k| iou(&k.rect, &f.rect) <= NMS_IOU) {
            keep.push(f);
        }
    }
    keep
}

impl Face {
    /// Distance between the eyes in pixels: the usable resolution of the face.
    pub fn eye_dist(&self) -> f32 {
        let [r, l] = [self.pts[0], self.pts[1]];
        (r[0] - l[0]).hypot(r[1] - l[1])
    }

    /// Rough check that the head faces the camera. Embeddings of strongly turned heads
    /// score low for everyone, so such a face must never count as a stranger.
    pub fn is_frontal(&self) -> bool {
        let [r, l, n, mr, ml] = self.pts;
        let d = self.eye_dist();
        if d < 1.0 {
            return false;
        }
        // Coordinates along and across the eye line, so head tilt does not matter.
        let u = [(l[0] - r[0]) / d, (l[1] - r[1]) / d];
        let along = |p: [f32; 2]| ((p[0] - r[0]) * u[0] + (p[1] - r[1]) * u[1]) / d;
        let down = |p: [f32; 2]| ((p[1] - r[1]) * u[0] - (p[0] - r[0]) * u[1]) / d;
        let mouth = (down(mr) + down(ml)) / 2.0;
        (0.25..=0.75).contains(&along(n))
            && u[0] > 0.7
            && mouth > 0.6
            && (0.2..=0.85).contains(&(down(n) / mouth))
    }

    pub fn inside(&self, img: Image) -> bool {
        self.pts
            .iter()
            .all(|p| p[0] >= 0.0 && p[1] >= 0.0 && p[0] < img.w as f32 && p[1] < img.h as f32)
    }
}

/// Where SFace expects the five points in its 112x112 input.
const TARGET: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Warp a face to the canonical crop (least-squares similarity transform, bilinear),
/// then normalise brightness and contrast: infrared exposure varies a lot by distance.
pub fn align(img: Image, face: &Face) -> Vec<f32> {
    let mean = |p: &[[f32; 2]; 5]| [0, 1].map(|i| p.iter().map(|q| q[i]).sum::<f32>() / 5.0);
    let (ms, mt) = (mean(&face.pts), mean(&TARGET));
    // Solve source = a * target + b directly, with a a complex number (scale, rotation).
    // Fitting is done target-from-source, as in the reference, then inverted.
    let (mut re, mut im, mut n) = (0.0, 0.0, 0.0);
    for (s, t) in face.pts.iter().zip(&TARGET) {
        let (sx, sy, tx, ty) = (s[0] - ms[0], s[1] - ms[1], t[0] - mt[0], t[1] - mt[1]);
        re += sx * tx + sy * ty;
        im += sx * ty - sy * tx;
        n += sx * sx + sy * sy;
    }
    let (re, im) = (re / n.max(1e-6), im / n.max(1e-6));
    let d = (re * re + im * im).max(1e-12);
    let (ia, ib) = (re / d, -im / d);

    let at = |x: isize, y: isize| {
        if x < 0 || y < 0 || x >= img.w as isize || y >= img.h as isize {
            0.0
        } else {
            img.px[y as usize * img.w + x as usize] as f32
        }
    };
    let mut out = Vec::with_capacity(CROP * CROP);
    for y in 0..CROP {
        for x in 0..CROP {
            let (tx, ty) = (x as f32 - mt[0], y as f32 - mt[1]);
            let sx = ia * tx - ib * ty + ms[0];
            let sy = ib * tx + ia * ty + ms[1];
            let (fx, fy) = (sx.floor(), sy.floor());
            let (dx, dy) = (sx - fx, sy - fy);
            let (ix, iy) = (fx as isize, fy as isize);
            let top = at(ix, iy) * (1.0 - dx) + at(ix + 1, iy) * dx;
            let bot = at(ix, iy + 1) * (1.0 - dx) + at(ix + 1, iy + 1) * dx;
            out.push(top * (1.0 - dy) + bot * dy);
        }
    }
    normalise(&mut out);
    out
}

/// Network input units are (pixel - 127.5) / 128.
fn normalise(px: &mut [f32]) {
    let n = px.len() as f32;
    let mean = px.iter().sum::<f32>() / n;
    let sd = (px.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n)
        .sqrt()
        .max(1.0);
    let k = CONTRAST / sd;
    for v in px {
        *v = ((*v - mean) * k + BRIGHTNESS).clamp(-1.0, 1.0);
    }
}
const CONTRAST: f32 = 0.42;
const BRIGHTNESS: f32 = -0.05;

impl Embedder {
    pub fn open(path: &Path) -> io::Result<Embedder> {
        let m = Model::open(path)?;
        if m.len() != 28 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not the recognition model",
            ));
        }
        Ok(Embedder(m))
    }

    /// Raw network output for a prepared crop, optionally mirrored left to right.
    pub fn forward(&self, crop: &[f32], mirror: bool) -> Embedding {
        assert_eq!(crop.len(), CROP * CROP);
        let net = &self.0;
        // Stream down to 14x14x512; from there feature maps only shrink.
        let mut buf = vec![0.0; net.out_len(0..13, CROP, CROP)];
        let mut fill = |y: usize, d: &mut [f32]| {
            d.copy_from_slice(&crop[y * CROP..][..CROP]);
            if mirror {
                d.reverse();
            }
        };
        net.run(0..13, (CROP, CROP), &mut fill, &mut buf);
        for i in (13..23).step_by(2) {
            net.run_in_place(i..i + 2, (14, 14), &mut buf);
        }
        net.run_in_place(23..25, (14, 14), &mut buf);
        net.run_in_place(25..27, (7, 7), &mut buf);
        let mut out = [0.0; DIM];
        net.run(
            27..28,
            (1, 1),
            &mut |_, d| d.copy_from_slice(&buf),
            &mut out,
        );
        out
    }

    /// Unit-length embedding.
    pub fn embed(&self, crop: &[f32]) -> Embedding {
        unit(self.forward(crop, false))
    }

    /// Average of the face and its mirror image: steadier, at twice the cost.
    pub fn embed_mirrored(&self, crop: &[f32], plain: &Embedding) -> Embedding {
        let m = unit(self.forward(crop, true));
        unit(std::array::from_fn(|i| plain[i] + m[i]))
    }
}

pub fn dot(a: &Embedding, b: &Embedding) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn unit(mut v: Embedding) -> Embedding {
    let n = dot(&v, &v).sqrt().max(1e-9);
    v.iter_mut().for_each(|x| *x /= n);
    v
}
