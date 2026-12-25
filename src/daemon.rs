//! The resident part. It sleeps until there is input, checks who is there while it lasts,
//! and starts the screen locker when that is a stranger.

use crate::config::Config;
use crate::sched::Schedule;
use crate::verdict::Verdict;
use crate::vision::Watcher;
use crate::wayland::Idle;
use std::io;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// With `lock_on_no_face`: how long nobody may be recognisable while there is input.
const NO_FACE_LIMIT: Duration = Duration::from_secs(5);
const LOCK_RETRY: Duration = Duration::from_secs(1);

struct Daemon<'a> {
    cfg: &'a Config,
    watcher: Watcher<'a>,
    dry_run: bool,
    start: Instant,
    sched: Schedule,
    /// When to verify that the locker is up; set while a lock is wanted.
    verify: Option<Duration>,
    /// The locker, if it was started by us.
    locker: Option<i32>,
    /// Lock attempts in a row after which no locker was running.
    failed_locks: u32,
    /// Since when checks in a row have found no clear face.
    empty_since: Option<Duration>,
    /// Last problem logged, so that it is not repeated every second.
    last_error: String,
    /// A dry run has already reported this stranger.
    reported: bool,
}

pub fn run(cfg: &Config, dry_run: bool) -> io::Result<()> {
    if !cfg.data.join("owner.bin").exists() {
        return Err(io::Error::other(
            "no face enrolled yet; run `glance enroll`",
        ));
    }
    for f in ["yunet.flm", "sface.flm"] {
        if !cfg.data.join(f).exists() {
            return Err(io::Error::other(format!(
                "{f} is missing from {}",
                cfg.data.display()
            )));
        }
    }
    // The locker is started by a script that exits. As subreaper we inherit the locker
    // and see its exit status: 0 means the password was right.
    // SAFETY: plain syscalls on a local signal set.
    let signals = unsafe {
        libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1);
        let mut set = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGCHLD);
        libc::sigprocmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        libc::signalfd(-1, &set, libc::SFD_CLOEXEC | libc::SFD_NONBLOCK)
    };
    if signals < 0 {
        return Err(io::Error::last_os_error());
    }
    let watcher = Watcher::new(cfg)?;
    let mut idle = Idle::connect(1000)?;
    let sched = Schedule::new(cfg.interval);
    let mut d = Daemon {
        cfg,
        watcher,
        dry_run,
        start: Instant::now(),
        sched,
        verify: None,
        locker: None,
        failed_locks: 0,
        empty_since: None,
        last_error: String::new(),
        reported: false,
    };
    eprintln!(
        "glance: watching{}",
        if dry_run {
            " (dry run, never locks)"
        } else {
            ""
        }
    );
    loop {
        let timeout = d.timeout().map_or(-1, |t| t.as_millis() as i32 + 1);
        let poll = |fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let mut fds = [poll(idle.fd()), poll(signals)];
        // SAFETY: two valid pollfds.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), 2, timeout) };
        if n > 0
            && fds[0].revents != 0
            && let Some(active) = idle.event()?
        {
            d.sched.set_active(active);
            d.empty_since = None;
        }
        if n > 0 && fds[1].revents != 0 {
            let mut sink = [0u8; 128];
            // SAFETY: reads into a buffer of the given size.
            unsafe { libc::read(signals, sink.as_mut_ptr().cast(), sink.len()) };
            d.reap();
        }
        d.tick();
    }
}

impl Daemon<'_> {
    fn now(&self) -> Duration {
        self.start.elapsed()
    }

    fn timeout(&self) -> Option<Duration> {
        let now = self.now();
        if let Some(t) = self.verify {
            return Some(t.saturating_sub(now));
        }
        if self.locker.is_some() {
            return None;
        }
        self.sched.wait(now)
    }

    fn tick(&mut self) {
        let now = self.now();
        if let Some(t) = self.verify {
            if now >= t {
                self.verify_lock();
            }
            return;
        }
        if self.locker.is_none() && self.sched.wait(now) == Some(Duration::ZERO) {
            if find_locker(&self.cfg.locker_process).is_none() {
                let r = self.watcher.check();
                self.checked(r);
            }
            // Count the pause from the end of the check.
            self.sched.checked(self.now());
        }
    }

    fn reap(&mut self) {
        loop {
            let mut status = 0;
            // SAFETY: status is a valid out-pointer.
            let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
            if pid <= 0 {
                return;
            }
            let status = ExitStatus::from_raw(status);
            if self.locker == Some(pid) {
                self.locker = None;
                if status.success() {
                    eprintln!("glance: unlocked with the password");
                    self.empty_since = None;
                    if self.cfg.learn
                        && let Err(e) = self.watcher.relearn()
                    {
                        eprintln!("glance: could not learn: {e}");
                    }
                    self.sched.checked(self.now());
                } else {
                    // The compositor keeps the session locked; bring the prompt back.
                    eprintln!("glance: the locker died ({status}), restarting it");
                    self.lock();
                }
            }
        }
    }

    fn checked(&mut self, result: io::Result<Verdict>) {
        let now = self.now();
        let verdict = match result {
            Ok(v) => v,
            Err(e) => {
                let e = e.to_string();
                if self.last_error != e {
                    eprintln!("glance: check failed, not locking: {e}");
                    self.last_error = e;
                }
                return;
            }
        };
        self.last_error.clear();
        if verdict != Verdict::NoFace {
            self.empty_since = None;
        }
        let why = match verdict {
            Verdict::Stranger => "stranger",
            Verdict::NoFace => {
                let since = *self.empty_since.get_or_insert(now);
                if !self.cfg.lock_on_no_face || now - since < NO_FACE_LIMIT {
                    return;
                }
                "nobody recognisable"
            }
            Verdict::Owner => {
                self.reported = false;
                return;
            }
        };
        if !self.dry_run {
            eprintln!("glance: locking: {why}");
            self.empty_since = None;
            self.lock();
        } else if !self.reported {
            eprintln!("glance: would lock: {why}");
            self.reported = true;
        }
    }

    fn lock(&mut self) {
        let [program, args @ ..] = &self.cfg.lock_command[..] else {
            return;
        };
        let mut c = Command::new(program);
        c.args(args);
        if let Err(e) = spawn(c) {
            eprintln!("glance: cannot run {program}: {e}");
        }
        // Back off, up to 32 s, in case the command or the process name is misconfigured.
        self.verify = Some(self.now() + LOCK_RETRY * (1 << self.failed_locks.min(5)));
    }

    fn verify_lock(&mut self) {
        self.verify = None;
        match find_locker(&self.cfg.locker_process) {
            // Started by someone else (swayidle, a key binding): not ours to wait for.
            Some((pid, parent)) => {
                self.failed_locks = 0;
                self.locker = (parent == std::process::id() as i32).then_some(pid);
            }
            None => {
                eprintln!(
                    "glance: no process named {:?} is running, locking again (see locker_process)",
                    self.cfg.locker_process
                );
                self.failed_locks += 1;
                self.lock();
            }
        }
    }
}

/// Start a child without our blocked SIGCHLD, which it (and the locker) would inherit.
fn spawn(mut c: Command) -> io::Result<Child> {
    let unblock = || {
        // SAFETY: async-signal-safe calls on a local signal set.
        unsafe {
            let mut none = std::mem::zeroed();
            libc::sigemptyset(&mut none);
            libc::sigprocmask(libc::SIG_SETMASK, &none, std::ptr::null_mut());
        }
        Ok(())
    };
    // SAFETY: the closure only makes async-signal-safe calls.
    unsafe { c.pre_exec(unblock) };
    c.stdin(Stdio::null()).spawn()
}

/// Pid and parent of a running process called `name`.
fn find_locker(name: &str) -> Option<(i32, i32)> {
    std::fs::read_dir("/proc").ok()?.flatten().find_map(|e| {
        let pid: i32 = e.file_name().to_str()?.parse().ok()?;
        let stat = std::fs::read_to_string(e.path().join("stat")).ok()?;
        parse_stat(&stat, name).map(|parent| (pid, parent))
    })
}

/// The parent, if this `/proc/PID/stat` line is a live process called `name`.
fn parse_stat(stat: &str, name: &str) -> Option<i32> {
    // The kernel keeps only the first 15 bytes of a name.
    let name = name.get(..15).unwrap_or(name);
    let (head, rest) = stat.rsplit_once(") ")?;
    let mut rest = rest.split(' ');
    let state = rest.next()?;
    let parent = rest.next()?.parse().ok()?;
    (head.split_once(" (")?.1 == name && state != "Z" && state != "X").then_some(parent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_a_live_locker() {
        assert_eq!(
            parse_stat("812 (swaylock) S 77 812 812 0", "swaylock"),
            Some(77)
        );
        assert_eq!(
            parse_stat("812 (swaylock) Z 77 812 812 0", "swaylock"),
            None
        );
        assert_eq!(parse_stat("812 (swaylock-ish) S 77 812", "swaylock"), None);
        assert_eq!(parse_stat("812 (a) b) S 77 812", "a) b"), Some(77));
        assert_eq!(
            parse_stat("812 (a-very-long-loc) S 77 812", "a-very-long-locker"),
            Some(77)
        );
    }
}
