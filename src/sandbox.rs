//! Keeps pictures from leaving the process that takes them. Before the camera is opened,
//! that process gives up, for good and enforced by the kernel, all network access, starting
//! other programs, and writing files outside the data directory. Its memory is never
//! swapped to disk or dumped, and is wiped as soon as it is freed.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::CString;
use std::fs::{self, File};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Overwrites every block when it is freed: pictures, crops and what the networks derive
/// from them. `realloc` is the default one, which moves through `dealloc`.
pub struct Wiping<A>(pub A);

#[global_allocator]
static ALLOC: Wiping<System> = Wiping(System);

// SAFETY: forwards to the inner allocator; the block is still ours when it is wiped.
unsafe impl<A: GlobalAlloc> GlobalAlloc for Wiping<A> {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe { self.0.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        unsafe { self.0.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            wipe(p, l.size());
            self.0.dealloc(p, l);
        }
    }
}

/// Zero memory in a way the compiler may not drop.
///
/// # Safety
/// `p` must be valid for writing `len` bytes.
pub unsafe fn wipe(p: *mut u8, len: usize) {
    unsafe { std::ptr::write_bytes(p, 0, len) };
    std::hint::black_box(p);
}

fn ok(r: i64) -> io::Result<i64> {
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(r)
    }
}

/// Enter the sandbox. Call it after loading the networks and before opening the camera.
pub fn enter(data: &Path) -> io::Result<()> {
    let fail = |what: &str, e: io::Error| io::Error::new(e.kind(), format!("{what}: {e}"));
    lock_memory().map_err(|e| fail("cannot keep memory out of swap", e))?;
    // SAFETY: plain prctl and setrlimit calls.
    unsafe {
        let none = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        ok(libc::setrlimit(libc::RLIMIT_CORE, &none) as i64)?;
        ok(libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) as i64)?;
        ok(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) as i64)?;
    }
    if let Err(e) = limit_writes(data) {
        eprintln!("glance: this kernel cannot restrict file access (Landlock): {e}");
    }
    deny_syscalls().map_err(|e| fail("cannot block network access", e))
}

/// Lock the writable memory there is now and all that is mapped later. The networks are
/// already mapped and stay evictable: they are public files.
fn lock_memory() -> io::Result<()> {
    const ONFAULT: libc::c_int = 4;
    // SAFETY: affects only paging.
    ok(unsafe { libc::mlockall(libc::MCL_FUTURE | ONFAULT) } as i64)?;
    for line in fs::read_to_string("/proc/self/maps")?.lines() {
        let mut f = line.split_ascii_whitespace();
        let (Some(range), Some("rw-p"), Some("0")) = (f.next(), f.next(), f.nth(2)) else {
            continue;
        };
        let Some((a, b)) = range.split_once('-') else {
            continue;
        };
        let hex = |s| usize::from_str_radix(s, 16).map_err(io::Error::other);
        let (a, b) = (hex(a)?, hex(b)?);
        // SAFETY: affects only paging; MLOCK_ONFAULT is 1.
        let r = unsafe { libc::syscall(libc::SYS_mlock2, a, b - a, 1) };
        match ok(r as i64) {
            // The heap may have moved since the list was read.
            Err(e) if e.raw_os_error() != Some(libc::ENOMEM) => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

/// Landlock: writing only in `data`, and to devices that exist (the camera).
fn limit_writes(data: &Path) -> io::Result<()> {
    const CREATE_RULESET: i64 = 444;
    const ADD_RULE: i64 = 445;
    const RESTRICT_SELF: i64 = 446;
    const WRITE: u64 = 1 << 1;
    const REMOVE_FILE: u64 = 1 << 5;
    const MAKE_REG: u64 = 1 << 8;
    const TRUNCATE: u64 = 1 << 14;
    // Everything that writes, creates or removes.
    const ALL: u64 = WRITE | 0x1ff0;
    #[repr(C, packed)]
    struct Beneath {
        allowed: u64,
        dir: i32,
    }
    // SAFETY: the structs match the kernel's; the descriptors are ours.
    unsafe {
        let abi = ok(libc::syscall(CREATE_RULESET, 0usize, 0usize, 1) as i64)?;
        let handled: u64 = if abi >= 3 { ALL | TRUNCATE } else { ALL };
        let set = ok(libc::syscall(CREATE_RULESET, &handled, 8usize, 0) as i64)?;
        let set = OwnedFd::from_raw_fd(set as i32);
        let data_rights = WRITE | REMOVE_FILE | MAKE_REG | TRUNCATE;
        for (dir, rights) in [(data, data_rights), (Path::new("/dev"), WRITE)] {
            let path = CString::new(dir.as_os_str().as_bytes())?;
            let fd = ok(libc::open(path.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) as i64)?;
            let dir = File::from_raw_fd(fd as i32);
            let rule = Beneath {
                allowed: rights & handled,
                dir: dir.as_raw_fd(),
            };
            ok(libc::syscall(ADD_RULE, set.as_raw_fd(), 1, &rule, 0) as i64)?;
        }
        ok(libc::syscall(RESTRICT_SELF, set.as_raw_fd(), 0) as i64)?;
    }
    Ok(())
}

/// seccomp: sockets of any kind, starting programs, reaching into other processes, and
/// io_uring, which could do the same, all fail with EPERM.
fn deny_syscalls() -> io::Result<()> {
    const DENIED: [libc::c_long; 18] = [
        libc::SYS_socket,
        libc::SYS_socketpair,
        libc::SYS_connect,
        libc::SYS_accept,
        libc::SYS_accept4,
        libc::SYS_bind,
        libc::SYS_listen,
        libc::SYS_sendto,
        libc::SYS_sendmsg,
        libc::SYS_sendmmsg,
        libc::SYS_recvmsg,
        libc::SYS_execve,
        libc::SYS_execveat,
        libc::SYS_ptrace,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        425, // io_uring_setup
        438, // pidfd_getfd
    ];
    const LOAD: u16 = 0x20;
    const JUMP_EQ: u16 = 0x15;
    const JUMP_GE: u16 = 0x35;
    const RETURN: u16 = 0x06;
    const X86_64: u32 = 0xc000_003e;
    let op = |code, k, jt, jf| libc::sock_filter { code, jt, jf, k };
    let n = DENIED.len() as u8;
    // Offsets in struct seccomp_data: 0 the call number, 4 the architecture.
    let mut code = vec![
        op(LOAD, 4, 0, 0),
        op(JUMP_EQ, X86_64, 0, n + 3),
        op(LOAD, 0, 0, 0),
        // x32 calls carry this bit and would slip past the list.
        op(JUMP_GE, 0x4000_0000, n + 1, 0),
    ];
    for (i, nr) in DENIED.iter().enumerate() {
        code.push(op(JUMP_EQ, *nr as u32, n - i as u8, 0));
    }
    code.push(op(RETURN, libc::SECCOMP_RET_ALLOW, 0, 0));
    code.push(op(
        RETURN,
        libc::SECCOMP_RET_ERRNO | libc::EPERM as u32,
        0,
        0,
    ));
    let prog = libc::sock_fprog {
        len: code.len() as u16,
        filter: code.as_mut_ptr(),
    };
    // SAFETY: prog describes `code`, which outlives the call.
    let r = unsafe {
        libc::prctl(
            libc::PR_SET_SECCOMP,
            libc::SECCOMP_MODE_FILTER as libc::c_ulong,
            &prog,
        )
    };
    ok(r as i64).map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Records whether a block was all zero when it was freed.
    struct Spy(Cell<Option<bool>>);
    // SAFETY: forwards to System.
    unsafe impl GlobalAlloc for Spy {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            let block = unsafe { std::slice::from_raw_parts(p, l.size()) };
            self.0.set(Some(block.iter().all(|b| *b == 0)));
            unsafe { System.dealloc(p, l) }
        }
    }

    #[test]
    fn freed_and_moved_memory_is_wiped() {
        let a = Wiping(Spy(Cell::new(None)));
        let l = Layout::from_size_align(1000, 8).unwrap();
        // SAFETY: the blocks are used within their layouts.
        unsafe {
            let p = a.alloc(l);
            p.write_bytes(7, 1000);
            let q = a.realloc(p, l, 2000);
            assert_eq!(a.0.0.take(), Some(true));
            assert_eq!(*q, 7);
            q.write_bytes(7, 2000);
            a.dealloc(q, Layout::from_size_align(2000, 8).unwrap());
        }
        assert_eq!(a.0.0.take(), Some(true));
    }

    #[test]
    #[cfg_attr(miri, ignore = "Miri has no seccomp")]
    fn the_sandbox_has_no_network_and_writes_only_its_data() {
        let base = std::env::temp_dir().join(format!("glance-sandbox-{}", std::process::id()));
        let data = base.join("data");
        fs::create_dir_all(&data).unwrap();
        let (b, d) = (base.clone(), data.clone());
        // The restrictions apply to this thread only.
        std::thread::spawn(move || {
            enter(&d).unwrap();
            let denied = |r: io::Result<()>| {
                assert_eq!(r.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
            };
            denied(std::net::TcpStream::connect("127.0.0.1:9").map(drop));
            denied(std::net::TcpStream::connect("[::1]:9").map(drop));
            denied(std::net::UdpSocket::bind("127.0.0.1:0").map(drop));
            denied(std::os::unix::net::UnixDatagram::unbound().map(drop));
            fs::write(d.join("new"), "x").unwrap();
            fs::rename(d.join("new"), d.join("owner.bin")).unwrap();
            // SAFETY: only asks for the Landlock version.
            if unsafe { libc::syscall(444, 0usize, 0usize, 1) } > 0 {
                denied(fs::write(b.join("picture"), "x"));
            }
        })
        .join()
        .unwrap();
        fs::remove_dir_all(&base).unwrap();
    }
}
