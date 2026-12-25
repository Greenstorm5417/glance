//! A small CPU inference engine for the two face networks.
//!
//! Memory is the design goal:
//! - The model file is mapped read-only and each layer's weights are dropped from RAM
//!   once the layer has run (`MADV_DONTNEED`), so at most one large layer is resident.
//! - A run of layers is evaluated row by row. Each layer keeps only the input rows it
//!   still needs (three for a 3x3 kernel), never a whole feature map.
//! - Weights are int8 with one scale per output channel, widened to float inside the
//!   kernel. Activations stay float, so there is no calibration to go wrong.

use std::arch::x86_64::*;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::path::Path;

const CONV1: u32 = 0;
const DW: u32 = 1;
const PW: u32 = 2;
const POOL: u32 = 3;
const RELU: u32 = 1;
const PRELU: u32 = 2;
const HEADER: usize = 4096;

#[derive(Clone, Copy)]
struct Layer {
    kind: u32,
    /// Channels per pixel in memory (padded to 16, except the single grey input).
    cin: usize,
    cout: usize,
    stride: usize,
    post: u32,
    w: usize,
    scale: usize,
    bias: usize,
    slope: usize,
}

pub struct Model {
    base: *const u8,
    len: usize,
    layers: Vec<Layer>,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

impl Model {
    pub fn open(path: &Path) -> io::Result<Model> {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return Err(io::Error::other("this CPU lacks AVX2/FMA"));
        }
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < HEADER {
            return Err(bad("model file is too short"));
        }
        // SAFETY: a fresh read-only private mapping of `len` bytes, unmapped in Drop.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mut m = Model {
            base: base.cast(),
            len,
            layers: Vec::new(),
        };
        m.parse()?;
        Ok(m)
    }

    fn parse(&mut self) -> io::Result<()> {
        // SAFETY: the mapping is `len` bytes long and lives as long as self.
        let file = unsafe { std::slice::from_raw_parts(self.base, self.len) };
        let u = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let n = u(4);
        if &file[..4] != b"FLM1" || n == 0 || 8 + n * 36 > HEADER {
            return Err(bad("not a glance model"));
        }
        for i in 0..n {
            let r: [usize; 9] = std::array::from_fn(|k| u(8 + i * 36 + k * 4));
            let (kind, post) = (r[0] as u32, r[4] as u32);
            let cin = if kind == CONV1 {
                1
            } else {
                r[1].next_multiple_of(16)
            };
            let cout = r[2].next_multiple_of(16);
            // The kernels use raw pointers, so every extent is checked here, once.
            let fits = |off: usize, bytes: usize, align: usize| {
                let at = HEADER + off;
                at.is_multiple_of(align) && at.checked_add(bytes).is_some_and(|e| e <= self.len)
            };
            let ok = r[1] > 0
                && r[1] <= 1 << 20
                && r[2] > 0
                && r[2] <= 1 << 12
                && matches!(r[3], 1 | 2)
                && post <= PRELU
                && match kind {
                    CONV1 => fits(r[5], 36 * cout, 32),
                    DW => cin == cout && fits(r[5], 36 * cout, 32),
                    PW => r[3] == 1 && fits(r[5], cin * cout, 4096) && fits(r[6], 4 * cout, 32),
                    POOL => cin == cout && r[3] == 2,
                    _ => false,
                }
                && (kind == POOL || fits(r[7], 4 * cout, 32))
                && (post != PRELU || fits(r[8], 4 * cout, 32));
            if !ok {
                return Err(bad("model file is damaged"));
            }
            let [w, scale, bias, slope] = [r[5], r[6], r[7], r[8]].map(|o| HEADER + o);
            self.layers.push(Layer {
                kind,
                cin,
                cout,
                stride: r[3],
                post,
                w,
                scale,
                bias,
                slope,
            });
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    fn f32s(&self, off: usize) -> *const f32 {
        // Offsets were bounds-checked in parse().
        unsafe { self.base.add(off).cast() }
    }

    /// Give a range of weights back to the kernel. They are clean file pages, so a
    /// later read simply maps them again from the page cache.
    fn release(&self, off: usize, bytes: usize) {
        let start = off.next_multiple_of(4096);
        let end = (off + bytes) & !4095;
        if end > start {
            // SAFETY: inside our own read-only file mapping.
            unsafe {
                libc::madvise(
                    self.base.add(start) as *mut _,
                    end - start,
                    libc::MADV_DONTNEED,
                )
            };
        }
    }

    /// Run `layers` over a `w` x `h` input whose rows come from `fill`.
    pub fn run(
        &self,
        layers: Range<usize>,
        (w, h): (usize, usize),
        fill: &mut dyn FnMut(usize, &mut [f32]),
        dst: &mut [f32],
    ) {
        let mut st = self.stages(layers.clone(), w, h, dst.len());
        let mut pos = 0;
        for y in 0..h {
            fill(y, st[0].slot());
            st[0].seen += 1;
            self.advance(&mut st, dst, &mut pos);
        }
        assert_eq!(pos, dst.len());
        self.done(layers);
    }

    /// Like `run`, but the output overwrites the input. The output rows must never be
    /// longer than the input consumed so far, which holds for every segment used here.
    pub fn run_in_place(&self, layers: Range<usize>, (w, h): (usize, usize), buf: &mut Vec<f32>) {
        let row = w * self.layers[layers.start].cin;
        assert_eq!(buf.len(), row * h);
        let out = self.out_len(layers.clone(), w, h);
        let mut st = self.stages(layers.clone(), w, h, out);
        let mut pos = 0;
        for y in 0..h {
            st[0].slot().copy_from_slice(&buf[y * row..][..row]);
            st[0].seen += 1;
            self.advance(&mut st, &mut buf[..(y + 1) * row], &mut pos);
        }
        assert_eq!(pos, out);
        buf.truncate(out);
        self.done(layers);
    }

    pub fn out_len(&self, layers: Range<usize>, mut w: usize, mut h: usize) -> usize {
        let mut c = 0;
        for l in &self.layers[layers] {
            (w, h, c) = (l.out(w), l.out(h), l.cout);
        }
        w * h * c
    }

    fn done(&self, layers: Range<usize>) {
        for l in &self.layers[layers] {
            if l.kind == PW {
                self.release(l.w, l.cin * l.cout);
            }
        }
    }

    fn stages(&self, layers: Range<usize>, mut w: usize, mut h: usize, out: usize) -> Vec<Stage> {
        let mut v: Vec<Stage> = Vec::with_capacity(layers.len());
        for l in &self.layers[layers.clone()] {
            if let Some(p) = v.last() {
                assert_eq!(p.l.cout, l.cin);
            }
            v.push(Stage::new(*l, w, h));
            (w, h) = (l.out(w), l.out(h));
        }
        assert_eq!(out, w * h * v.last().unwrap().l.cout);
        v
    }

    /// Emit every output row that the newest input row makes possible, straight into
    /// the next layer's input slot (or `dst` for the last layer).
    fn advance(&self, st: &mut [Stage], dst: &mut [f32], pos: &mut usize) {
        let (cur, rest) = st.split_first_mut().unwrap();
        while let Some(r) = cur.ready() {
            match rest.first_mut() {
                Some(next) => {
                    self.row(cur, r, next.slot());
                    next.seen += 1;
                    self.advance(rest, dst, pos);
                }
                None => {
                    let n = cur.l.out(cur.w) * cur.l.cout;
                    self.row(cur, r, &mut dst[*pos..*pos + n]);
                    *pos += n;
                }
            }
        }
    }

    fn row(&self, s: &Stage, r: usize, dst: &mut [f32]) {
        let l = &s.l;
        let wout = l.out(s.w);
        assert_eq!(dst.len(), wout * l.cout);
        // SAFETY: AVX2 and FMA were checked in open(); weight extents in parse(); dst and
        // the stage's rows have the lengths the kernels walk (asserted above, Stage::new).
        unsafe {
            let post = Post {
                scale: self.f32s(if l.kind == PW { l.scale } else { l.bias }),
                bias: self.f32s(l.bias),
                slope: self.f32s(l.slope),
                kind: l.post,
            };
            match l.kind {
                CONV1 => conv1(
                    s.window(r),
                    self.f32s(l.w),
                    &post,
                    l,
                    wout,
                    dst.as_mut_ptr(),
                ),
                DW => dwconv(
                    s.window(r),
                    self.f32s(l.w),
                    &post,
                    l,
                    wout,
                    dst.as_mut_ptr(),
                ),
                POOL => pool(
                    [s.row(2 * r), s.row(2 * r + 1)],
                    l.cin,
                    wout,
                    dst.as_mut_ptr(),
                ),
                _ => {
                    let src = s.row(r);
                    for p in 0..l.cout / 16 {
                        let off = l.w + p * l.cin * 16;
                        let w = self.base.add(off).cast();
                        let out = dst.as_mut_ptr().add(p * 16);
                        let mut x = 0;
                        while x + 6 <= wout {
                            panel::<6>(
                                src.add(x * l.cin),
                                l.cin,
                                w,
                                &post,
                                p * 16,
                                out.add(x * l.cout),
                                l.cout,
                            );
                            x += 6;
                        }
                        while x < wout {
                            panel::<1>(
                                src.add(x * l.cin),
                                l.cin,
                                w,
                                &post,
                                p * 16,
                                out.add(x * l.cout),
                                l.cout,
                            );
                            x += 1;
                        }
                        // The dense layer is two thirds of the file: drop it as we go.
                        if l.cin > 1 << 14 {
                            self.release(off, l.cin * 16);
                        }
                    }
                }
            }
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly what open() mapped.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

impl Layer {
    fn out(&self, n: usize) -> usize {
        match self.kind {
            POOL => n / 2,
            _ => (n - 1) / self.stride + 1,
        }
    }
}

/// One layer's input rows, in a ring. Rows of 3x3 layers carry a zero pixel on each
/// side, and the ring ends with one all-zero row for the top and bottom borders.
struct Stage {
    l: Layer,
    w: usize,
    h: usize,
    ring: usize,
    border: usize,
    len: usize,
    seen: usize,
    emitted: usize,
    buf: Vec<f32>,
}

impl Stage {
    fn new(l: Layer, w: usize, h: usize) -> Stage {
        let (ring, border) = match l.kind {
            PW => (1, 0),
            POOL => (2, 0),
            _ => (3, l.cin),
        };
        let len = w * l.cin + 2 * border;
        let rows = if border > 0 { ring + 1 } else { ring };
        Stage {
            l,
            w,
            h,
            ring,
            border,
            len,
            seen: 0,
            emitted: 0,
            buf: vec![0.0; rows * len],
        }
    }

    fn slot(&mut self) -> &mut [f32] {
        let at = (self.seen % self.ring) * self.len + self.border;
        &mut self.buf[at..at + self.w * self.l.cin]
    }

    /// The next output row, if all the input rows it needs have arrived.
    fn ready(&mut self) -> Option<usize> {
        let r = self.emitted;
        let need = match self.l.kind {
            PW => r + 1,
            POOL => 2 * r + 2,
            _ => (r * self.l.stride + 2).min(self.h),
        };
        if r >= self.l.out(self.h) || self.seen < need {
            return None;
        }
        self.emitted += 1;
        Some(r)
    }

    fn row(&self, y: usize) -> *const f32 {
        self.buf[(y % self.ring) * self.len..][..self.len].as_ptr()
    }

    fn window(&self, r: usize) -> [*const f32; 3] {
        let c = r * self.l.stride;
        let zero = self.buf[self.ring * self.len..].as_ptr();
        [
            if c == 0 { zero } else { self.row(c - 1) },
            self.row(c),
            if c + 1 == self.h {
                zero
            } else {
                self.row(c + 1)
            },
        ]
    }
}

struct Post {
    scale: *const f32,
    bias: *const f32,
    slope: *const f32,
    kind: u32,
}

impl Post {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn act(&self, v: __m256, c: usize) -> __m256 {
        match self.kind {
            RELU => _mm256_max_ps(v, _mm256_setzero_ps()),
            PRELU => unsafe {
                _mm256_blendv_ps(v, _mm256_mul_ps(v, _mm256_loadu_ps(self.slope.add(c))), v)
            },
            _ => v,
        }
    }
}

/// `N` pixels times 16 output channels: the inner kernel of pointwise and dense layers.
#[target_feature(enable = "avx2,fma")]
unsafe fn panel<const N: usize>(
    src: *const f32,
    cin: usize,
    w: *const i8,
    post: &Post,
    c: usize,
    out: *mut f32,
    out_step: usize,
) {
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); 2]; N];
        for i in 0..cin {
            let q = _mm_loadu_si128(w.add(i * 16).cast());
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(q, q)));
            for (n, a) in acc.iter_mut().enumerate() {
                let x = _mm256_broadcast_ss(&*src.add(n * cin + i));
                a[0] = _mm256_fmadd_ps(x, lo, a[0]);
                a[1] = _mm256_fmadd_ps(x, hi, a[1]);
            }
        }
        for (n, a) in acc.iter().enumerate() {
            for (k, v) in a.iter().enumerate() {
                let at = c + k * 8;
                let v = _mm256_fmadd_ps(
                    *v,
                    _mm256_loadu_ps(post.scale.add(at)),
                    _mm256_loadu_ps(post.bias.add(at)),
                );
                _mm256_storeu_ps(out.add(n * out_step + k * 8), post.act(v, at));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dwconv(
    rows: [*const f32; 3],
    w: *const f32,
    post: &Post,
    l: &Layer,
    wout: usize,
    dst: *mut f32,
) {
    let ch = l.cin;
    unsafe {
        for x in 0..wout {
            let at = x * l.stride * ch;
            for c in (0..ch).step_by(8) {
                let mut a = _mm256_loadu_ps(post.bias.add(c));
                for (j, r) in rows.iter().enumerate() {
                    for i in 0..3 {
                        let v = _mm256_loadu_ps(r.add(at + i * ch + c));
                        a = _mm256_fmadd_ps(v, _mm256_loadu_ps(w.add((j * 3 + i) * ch + c)), a);
                    }
                }
                _mm256_storeu_ps(dst.add(x * ch + c), post.act(a, c));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn conv1(
    rows: [*const f32; 3],
    w: *const f32,
    post: &Post,
    l: &Layer,
    wout: usize,
    dst: *mut f32,
) {
    unsafe {
        for x in 0..wout {
            let at = x * l.stride;
            for c in (0..l.cout).step_by(8) {
                let mut a = _mm256_loadu_ps(post.bias.add(c));
                for (j, r) in rows.iter().enumerate() {
                    for i in 0..3 {
                        let v = _mm256_broadcast_ss(&*r.add(at + i));
                        a = _mm256_fmadd_ps(v, _mm256_loadu_ps(w.add((j * 3 + i) * l.cout + c)), a);
                    }
                }
                _mm256_storeu_ps(dst.add(x * l.cout + c), post.act(a, c));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn pool(rows: [*const f32; 2], ch: usize, wout: usize, dst: *mut f32) {
    unsafe {
        for x in 0..wout {
            for c in (0..ch).step_by(8) {
                let at = 2 * x * ch + c;
                let m = |r: *const f32| {
                    _mm256_max_ps(_mm256_loadu_ps(r.add(at)), _mm256_loadu_ps(r.add(at + ch)))
                };
                _mm256_storeu_ps(dst.add(x * ch + c), _mm256_max_ps(m(rows[0]), m(rows[1])));
            }
        }
    }
}
