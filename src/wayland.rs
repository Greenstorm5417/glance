//! Just enough of the Wayland wire protocol to learn when the user is active, without
//! loading libwayland. The compositor says only *that* there was input, never which.

use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;

const DISPLAY: u32 = 1;
const REGISTRY: u32 = 2;
const SYNC: u32 = 3;
const SEAT: u32 = 4;
const NOTIFIER: u32 = 5;
const NOTIFICATION: u32 = 6;

pub struct Idle {
    sock: UnixStream,
    buf: Vec<u8>,
}

fn message(obj: u32, op: u32, args: &[u8]) -> Vec<u8> {
    let mut m = obj.to_ne_bytes().to_vec();
    m.extend((((8 + args.len()) as u32) << 16 | op).to_ne_bytes());
    m.extend(args);
    m
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn bind(name: u32, interface: &str, version: u32, id: u32) -> Vec<u8> {
    let mut a = words(&[name, interface.len() as u32 + 1]);
    a.extend(interface.as_bytes());
    a.push(0);
    a.resize(a.len().next_multiple_of(4), 0);
    a.extend(words(&[version, id]));
    message(REGISTRY, 0, &a)
}

fn word(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_ne_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn string(b: &[u8], at: usize) -> Option<&str> {
    let n = word(b, at)? as usize;
    std::str::from_utf8(b.get(at + 4..)?.get(..n.checked_sub(1)?)?).ok()
}

/// Object, opcode, body and total length of one message.
type Message<'a> = (u32, u32, &'a [u8], usize);

/// Split off one complete message, or `None` while it is still partial.
fn next(b: &[u8]) -> io::Result<Option<Message<'_>>> {
    let (Some(obj), Some(head)) = (word(b, 0), word(b, 4)) else {
        return Ok(None);
    };
    let len = (head >> 16) as usize;
    if len < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "malformed Wayland message",
        ));
    }
    Ok(b.get(8..len).map(|a| (obj, head & 0xffff, a, len)))
}

impl Idle {
    /// Ask to be told when there has been no input for `ms`, and when it resumes.
    pub fn connect(ms: u32) -> io::Result<Idle> {
        let name = std::env::var_os("WAYLAND_DISPLAY").unwrap_or_else(|| "wayland-0".into());
        let dir = std::env::var_os("XDG_RUNTIME_DIR").unwrap_or_default();
        let mut idle = Idle {
            sock: UnixStream::connect(PathBuf::from(dir).join(name))?,
            buf: Vec::new(),
        };
        idle.sock
            .write_all(&message(DISPLAY, 1, &words(&[REGISTRY])))?;
        idle.sock.write_all(&message(DISPLAY, 0, &words(&[SYNC])))?;
        let (mut seat, mut notifier, mut done) = (None, None, false);
        while !done {
            idle.read()?;
            idle.drain(|obj, op, a| {
                if (obj, op) == (REGISTRY, 0) {
                    let version = word(a, a.len() - 4)?;
                    match string(a, 4)? {
                        "wl_seat" if seat.is_none() => seat = word(a, 0),
                        "ext_idle_notifier_v1" => notifier = Some((word(a, 0)?, version.min(2))),
                        _ => {}
                    }
                }
                done |= obj == SYNC;
                Some(())
            })?;
        }
        let missing = |what: &str| io::Error::other(format!("the compositor offers no {what}"));
        let seat = seat.ok_or_else(|| missing("wl_seat"))?;
        let (n, version) = notifier.ok_or_else(|| missing("ext_idle_notifier_v1"))?;
        idle.sock.write_all(&bind(seat, "wl_seat", 1, SEAT))?;
        idle.sock
            .write_all(&bind(n, "ext_idle_notifier_v1", version, NOTIFIER))?;
        // Version 2 can ignore idle inhibitors, such as a playing video.
        idle.sock.write_all(&message(
            NOTIFIER,
            version,
            &words(&[NOTIFICATION, ms, SEAT]),
        ))?;
        idle.buf.shrink_to(256);
        Ok(idle)
    }

    pub fn fd(&self) -> RawFd {
        self.sock.as_raw_fd()
    }

    fn read(&mut self) -> io::Result<()> {
        let mut chunk = [0; 1024];
        match self.sock.read(&mut chunk)? {
            0 => Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the compositor closed the connection",
            )),
            n => {
                self.buf.extend(&chunk[..n]);
                Ok(())
            }
        }
    }

    fn drain(&mut self, mut f: impl FnMut(u32, u32, &[u8]) -> Option<()>) -> io::Result<()> {
        let mut at = 0;
        while let Some((obj, op, args, len)) = next(&self.buf[at..])? {
            if (obj, op) == (DISPLAY, 0) {
                return Err(io::Error::other(format!(
                    "Wayland error: {}",
                    string(args, 8).unwrap_or("?")
                )));
            }
            f(obj, op, args).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "malformed Wayland message")
            })?;
            at += len;
        }
        self.buf.drain(..at);
        Ok(())
    }

    /// Read what has arrived. Some(true) means input resumed, Some(false) that it stopped.
    pub fn event(&mut self) -> io::Result<Option<bool>> {
        self.read()?;
        let mut state = None;
        self.drain(|obj, op, _| {
            if obj == NOTIFICATION {
                state = Some(op == 1);
            }
            Some(())
        })?;
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_round_trip_and_partial_ones_wait() {
        let m = bind(7, "wl_seat", 1, SEAT);
        let (obj, op, a, len) = next(&m).unwrap().unwrap();
        assert_eq!((obj, op, len, m.len() % 4), (REGISTRY, 0, m.len(), 0));
        assert_eq!((word(a, 0), string(a, 4)), (Some(7), Some("wl_seat")));
        assert!(next(&m[..m.len() - 1]).unwrap().is_none());
        assert!(next(&m[..5]).unwrap().is_none());
        assert!(next(&[0; 8]).is_err());
    }
}
