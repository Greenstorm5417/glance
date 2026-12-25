//! V4L2 capture with the infrared emitter in alternating mode.
//!
//! The camera lights every other frame. Subtracting the dark frame from the lit one
//! leaves only light that came from the emitter, which removes room light and anything
//! that glows by itself, such as a face shown on a phone screen.
//!
//! `Camera`, `Frame` and `Emitter` stand for hardware state that must be given back on
//! every path. Under `scripts/blaze-test.sh` they are linear types, so forgetting to
//! requeue a frame or restore the emitter is a compile error.

use crate::face::Image;
use crate::sandbox::wipe;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::Instant;

pub const W: usize = 640;
pub const H: usize = 360;
const BUFFERS: usize = 3;

const CAPTURE: u32 = 1;
const MMAP: u32 = 1;
const GREY: u32 = u32::from_le_bytes(*b"GREY");
const YUYV: u32 = u32::from_le_bytes(*b"YUYV");

const fn ioc(dir: u64, kind: u8, nr: u64, size: usize) -> u64 {
    dir << 30 | (size as u64) << 16 | (kind as u64) << 8 | nr
}
const S_FMT: u64 = ioc(3, b'V', 5, 208);
const REQBUFS: u64 = ioc(3, b'V', 8, 20);
const QUERYBUF: u64 = ioc(3, b'V', 9, size_of::<Buffer>());
const QBUF: u64 = ioc(3, b'V', 15, size_of::<Buffer>());
const DQBUF: u64 = ioc(3, b'V', 17, size_of::<Buffer>());
const STREAMON: u64 = ioc(1, b'V', 18, 4);
const STREAMOFF: u64 = ioc(1, b'V', 19, 4);
const S_PARM: u64 = ioc(3, b'V', 22, 204);
const XU_QUERY: u64 = ioc(3, b'u', 0x21, size_of::<XuQuery>());

#[repr(C)]
#[derive(Default)]
struct Buffer {
    index: u32,
    kind: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    timestamp: [i64; 2],
    timecode: [u32; 4],
    sequence: u32,
    memory: u32,
    offset: u64,
    length: u32,
    reserved: [u32; 2],
}
const _: () = assert!(size_of::<Buffer>() == 88);

#[repr(C)]
struct XuQuery {
    unit: u8,
    selector: u8,
    query: u8,
    size: u16,
    data: *mut u8,
}

/// # Safety
/// `arg` must be the structure that `req` expects.
unsafe fn ioctl<T>(f: &File, req: u64, arg: &mut T) -> io::Result<()> {
    loop {
        // SAFETY: per this function's contract.
        if unsafe { libc::ioctl(f.as_raw_fd(), req as _, arg as *mut T) } >= 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// A filled buffer taken from the driver.
#[cfg_attr(feature = "linear", blaze::linear)]
struct Frame {
    index: u32,
}

/// The emitter setting to put back.
#[cfg_attr(feature = "linear", blaze::linear)]
struct Emitter {
    unit: u8,
    saved: [u8; 9],
}

#[cfg_attr(feature = "linear", blaze::linear)]
pub struct Camera {
    file: File,
    emitter: Option<Emitter>,
    maps: [*const u8; BUFFERS],
    map_len: usize,
    stride: usize,
    /// Bytes from one luma sample to the next: 1 for GREY, 2 for YUYV.
    step: usize,
}

// Microsoft's documented UVC "face authentication" control.
const MS_XU: [u8; 16] = [
    0xdc, 0x95, 0x3f, 0x0f, 0x32, 0x26, 0x4e, 0x4c, 0x92, 0xc9, 0xa0, 0x47, 0x82, 0xf4, 0x3b, 0xc8,
];
const FACE_AUTH: u8 = 6;
const SET_CUR: u8 = 0x01;
const GET_CUR: u8 = 0x81;
const GET_MAX: u8 = 0x83;
const GET_DEF: u8 = 0x87;
const ALTERNATE: u8 = 2;

fn xu(f: &File, unit: u8, query: u8, data: &mut [u8; 9]) -> io::Result<()> {
    let mut q = XuQuery {
        unit,
        selector: FACE_AUTH,
        query,
        size: 9,
        data: data.as_mut_ptr(),
    };
    // SAFETY: q matches the ioctl and its buffer holds the 9 bytes it announces.
    unsafe { ioctl(f, XU_QUERY, &mut q) }
}

/// Find the extension unit by its GUID in the USB descriptors of this video node.
fn find_unit(dev: &Path) -> Option<u8> {
    let node = std::fs::canonicalize(dev).ok()?;
    let sys = Path::new("/sys/class/video4linux")
        .join(node.file_name()?)
        .join("device");
    let hex = std::fs::read_to_string(sys.join("bInterfaceNumber")).ok()?;
    let want = u8::from_str_radix(hex.trim(), 16).ok()?;
    let d = std::fs::read(sys.join("../descriptors")).ok()?;
    unit_in(&d, want)
}

fn unit_in(mut d: &[u8], want: u8) -> Option<u8> {
    let mut intf = None;
    while d.len() > 2 && d[0] > 2 && d[0] as usize <= d.len() {
        let (desc, rest) = d.split_at(d[0] as usize);
        match desc[1] {
            4 => intf = Some(desc[2]),
            0x24 if intf == Some(want)
                && desc.len() > 23
                && desc[2] == 6
                && desc[4..20] == MS_XU =>
            {
                let at = 22 + desc[21] as usize;
                let has = desc
                    .get(at + 1)
                    .is_some_and(|c| c >> (FACE_AUTH - 1) & 1 == 1);
                return has.then_some(desc[3]);
            }
            _ => {}
        }
        d = rest;
    }
    None
}

impl Emitter {
    /// Switch to alternating illumination, if the camera says it can.
    fn start(f: &File, unit: u8) -> Option<Emitter> {
        let (mut saved, mut max) = ([0; 9], [0; 9]);
        xu(f, unit, GET_CUR, &mut saved).ok()?;
        xu(f, unit, GET_MAX, &mut max).ok()?;
        if saved[0] != 1 || max[2] & ALTERNATE == 0 {
            return None;
        }
        if saved[2] == ALTERNATE {
            // Left over from a check that was killed: go back to the default instead.
            xu(f, unit, GET_DEF, &mut saved).ok()?;
        }
        let mut on = saved;
        on[2] = ALTERNATE;
        xu(f, unit, SET_CUR, &mut on).ok()?;
        Some(Emitter { unit, saved })
    }

    #[cfg_attr(feature = "linear", blaze::consumes)]
    fn restore(self, f: &File) {
        let Emitter { unit, mut saved } = self;
        if let Err(e) = xu(f, unit, SET_CUR, &mut saved) {
            eprintln!("glance: could not restore the infrared emitter: {e}");
        }
    }
}

impl Camera {
    pub fn open(dev: &Path) -> io::Result<Camera> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(dev)?;
        let (stride, step) = set_format(&file)?;
        let (maps, map_len) = map_buffers(&file)?;
        let emitter = match find_unit(dev) {
            Some(unit) => Emitter::start(&file, unit),
            None => None,
        };
        let cam = Camera {
            file,
            emitter,
            maps,
            map_len,
            stride,
            step,
        };
        let mut on = CAPTURE;
        // SAFETY: STREAMON takes an int.
        match unsafe { ioctl(&cam.file, STREAMON, &mut on) } {
            Ok(()) => Ok(cam),
            Err(e) => {
                cam.close();
                Err(e)
            }
        }
    }

    /// True if frames are ambient-free infrared.
    pub fn is_infrared(&self) -> bool {
        self.emitter.is_some()
    }

    #[cfg_attr(feature = "linear", blaze::consumes)]
    pub fn close(self) {
        // blaze trusts the body of a `consumes` function, so this one only takes the
        // camera apart; `shut_down` is checked.
        let Camera {
            file,
            emitter,
            maps,
            map_len,
            ..
        } = self;
        shut_down(&file, emitter, maps, map_len);
    }

    fn take(&self, deadline: Instant) -> io::Result<Frame> {
        loop {
            let mut b = Buffer {
                kind: CAPTURE,
                memory: MMAP,
                ..Default::default()
            };
            // SAFETY: b is a v4l2_buffer.
            match unsafe { ioctl(&self.file, DQBUF, &mut b) } {
                Ok(()) if (b.index as usize) < BUFFERS => return Ok(Frame { index: b.index }),
                Ok(()) => return Err(io::Error::other("the driver returned an unknown buffer")),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e),
            }
            let left = deadline
                .saturating_duration_since(Instant::now())
                .as_millis() as i32;
            let mut p = libc::pollfd {
                fd: self.file.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: one valid pollfd.
            if left == 0 || unsafe { libc::poll(&mut p, 1, left) } == 0 {
                return Err(io::ErrorKind::TimedOut.into());
            }
        }
    }

    #[cfg_attr(feature = "linear", blaze::consumes)]
    fn give_back(&self, f: Frame) -> io::Result<()> {
        let Frame { index } = f;
        queue(&self.file, index)
    }

    fn pixels(&self, f: &Frame) -> &[u8] {
        // SAFETY: the buffer is mapped for map_len bytes and the driver does not write
        // to it between DQBUF and QBUF, during which the Frame exists.
        unsafe { std::slice::from_raw_parts(self.maps[f.index as usize], self.map_len) }
    }

    /// Capture one picture. None if it was too dark to use. It is wiped when dropped.
    pub fn picture(&self, deadline: Instant) -> io::Result<Option<Vec<u8>>> {
        let mut out = vec![0; W * H];
        let a = self.take(deadline)?;
        if self.emitter.is_none() {
            let light = self.copy(self.pixels(&a), None, &mut out);
            self.give_back(a)?;
            return Ok((light > 8).then_some(out));
        }
        let b = match self.take(deadline) {
            Ok(b) => b,
            Err(e) => {
                self.give_back(a)?;
                return Err(e);
            }
        };
        let (pa, pb) = (self.pixels(&a), self.pixels(&b));
        let (lit, dark) = if mean(pa) >= mean(pb) {
            (pa, pb)
        } else {
            (pb, pa)
        };
        let light = self.copy(lit, Some(dark), &mut out);
        let first = self.give_back(a);
        self.give_back(b)?;
        first?;
        Ok((light > 3).then_some(out))
    }

    /// Copy luma, minus the dark frame if there is one. Returns the mean brightness.
    fn copy(&self, lit: &[u8], dark: Option<&[u8]>, out: &mut [u8]) -> u32 {
        for (y, row) in out.as_chunks_mut::<W>().0.iter_mut().enumerate() {
            let line =
                |p: &'_ [u8]| -> *const u8 { p[y * self.stride..][..W * self.step].as_ptr() };
            let src = line(lit);
            // SAFETY: line() bounds-checked W * step bytes.
            let src = unsafe { std::slice::from_raw_parts(src, W * self.step) };
            match dark {
                Some(d) => {
                    let d = &d[y * self.stride..][..W * self.step];
                    let px = src
                        .iter()
                        .step_by(self.step)
                        .zip(d.iter().step_by(self.step));
                    row.iter_mut()
                        .zip(px)
                        .for_each(|(o, (l, d))| *o = l.saturating_sub(*d));
                }
                None => row
                    .iter_mut()
                    .zip(src.iter().step_by(self.step))
                    .for_each(|(o, l)| *o = *l),
            }
        }
        mean(out)
    }
}

fn shut_down(file: &File, emitter: Option<Emitter>, maps: [*const u8; BUFFERS], map_len: usize) {
    let mut off = CAPTURE;
    // SAFETY: STREAMOFF takes an int and stops the driver writing; the maps are writable,
    // ours and unused from here on.
    unsafe {
        let _ = ioctl(file, STREAMOFF, &mut off);
        for m in maps {
            wipe(m as *mut u8, map_len);
            libc::munmap(m as *mut c_void, map_len);
        }
    }
    if let Some(e) = emitter {
        e.restore(file);
    }
}

/// Mean of a sparse sample: enough to tell a lit frame from a dark one.
fn mean(px: &[u8]) -> u32 {
    let n = px.len().div_ceil(16) as u32;
    px.iter().step_by(16).map(|v| *v as u32).sum::<u32>() / n
}

fn queue(f: &File, index: u32) -> io::Result<()> {
    let mut b = Buffer {
        index,
        kind: CAPTURE,
        memory: MMAP,
        ..Default::default()
    };
    // SAFETY: b is a v4l2_buffer.
    unsafe { ioctl(f, QBUF, &mut b) }
}

fn set_format(f: &File) -> io::Result<(usize, usize)> {
    for (code, step) in [(GREY, 1), (YUYV, 2)] {
        // struct v4l2_format: type, padding, then width, height, fourcc, field, stride.
        let mut fmt = [0u32; 52];
        (fmt[0], fmt[2], fmt[3], fmt[4], fmt[5]) = (CAPTURE, W as u32, H as u32, code, 1);
        // SAFETY: fmt is as large as v4l2_format.
        unsafe { ioctl(f, S_FMT, &mut fmt)? };
        if fmt[2..5] == [W as u32, H as u32, code] {
            let mut parm = [0u32; 51];
            (parm[0], parm[3], parm[4]) = (CAPTURE, 1, 30);
            // SAFETY: parm is as large as v4l2_streamparm. Failure only means 15 fps.
            let _ = unsafe { ioctl(f, S_PARM, &mut parm) };
            return Ok(((fmt[6] as usize).max(W * step), step));
        }
    }
    Err(io::Error::other(
        "the camera offers neither GREY nor YUYV at 640x360",
    ))
}

fn map_buffers(f: &File) -> io::Result<([*const u8; BUFFERS], usize)> {
    let mut req = [BUFFERS as u32, CAPTURE, MMAP, 0, 0];
    // SAFETY: req is as large as v4l2_requestbuffers.
    unsafe { ioctl(f, REQBUFS, &mut req)? };
    if req[0] as usize != BUFFERS {
        return Err(io::Error::other("the camera refused the buffer count"));
    }
    let (mut maps, mut len) = ([std::ptr::null(); BUFFERS], 0);
    for (i, m) in maps.iter_mut().enumerate() {
        let mut b = Buffer {
            index: i as u32,
            kind: CAPTURE,
            memory: MMAP,
            ..Default::default()
        };
        // SAFETY: b is a v4l2_buffer; the mapping uses the offset and length it returns.
        let p = unsafe {
            ioctl(f, QUERYBUF, &mut b)?;
            libc::mmap(
                std::ptr::null_mut(),
                b.length as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                f.as_raw_fd(),
                (b.offset & 0xffff_ffff) as _,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        (*m, len) = (p.cast(), b.length as usize);
        queue(f, i as u32)?;
    }
    Ok((maps, len))
}

pub fn image(px: &[u8]) -> Image<'_> {
    Image { w: W, h: H, px }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_unit_on_the_right_interface_only() {
        let mut unit = vec![26, 0x24, 6, 14];
        unit.extend(MS_XU);
        unit.extend([9, 1, 1, 2, 0b10_0110, 1]);
        let mut d = vec![9, 4, 0, 0, 0, 0, 0, 0, 0];
        d.extend([9, 4, 2, 0, 0, 0, 0, 0, 0]);
        d.extend(&unit);
        assert_eq!(unit_in(&d, 2), Some(14));
        assert_eq!(unit_in(&d, 0), None);
        assert_eq!(unit_in(&d[..30], 2), None);
        let at = d.len() - 2;
        d[at] = 0; // control not offered
        assert_eq!(unit_in(&d, 2), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "Miri has no ioctl")]
    fn a_restored_emitter_is_used_up() {
        // Not a camera, so the ioctl fails; what matters is that the value is consumed.
        let f = File::open("/dev/null").unwrap();
        Emitter {
            unit: 14,
            saved: [0; 9],
        }
        .restore(&f);
    }
}
