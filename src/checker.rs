//! The process that takes and judges pictures. It is separate from the daemon because it
//! gives up rights that the screen locker, a child of the daemon, needs to check a password.
//! Only one byte per request and per answer passes between them.

use crate::config::Config;
use crate::verdict::Verdict;
use crate::vision::Watcher;
use std::io::{self, PipeReader, PipeWriter, Read, Write};

const CHECK: u8 = b'c';
const RELEARN: u8 = b'l';
const FAILED: u8 = b'e';

pub struct Checker {
    ask: PipeWriter,
    answer: PipeReader,
}

impl Checker {
    /// Start the process and wait until it is loaded and locked in. Call it while the
    /// daemon has no other descriptors open, since the process inherits them.
    pub fn start(cfg: &Config) -> io::Result<Checker> {
        let (requests, ask) = io::pipe()?;
        let (answer, answers) = io::pipe()?;
        // SAFETY: the program has a single thread.
        match unsafe { libc::fork() } {
            -1 => Err(io::Error::last_os_error()),
            0 => {
                // Drop the daemon's ends, so that its exit ends this process too.
                drop((ask, answer));
                let r = serve(cfg, requests, answers);
                if let Err(e) = &r {
                    eprintln!("glance: {e}");
                }
                std::process::exit(r.is_err() as i32)
            }
            _ => {
                drop((requests, answers));
                let mut c = Checker { ask, answer };
                c.read()?;
                Ok(c)
            }
        }
    }

    /// Who is there? None if that could not be found out; the reason has been logged.
    pub fn check(&mut self) -> io::Result<Option<Verdict>> {
        self.request(CHECK)
    }

    /// Learn the look of the person who just unlocked the screen.
    pub fn relearn(&mut self) -> io::Result<()> {
        self.request(RELEARN).map(drop)
    }

    fn request(&mut self, what: u8) -> io::Result<Option<Verdict>> {
        self.ask.write_all(&[what])?;
        let v = self.read()?;
        Ok([Verdict::Owner, Verdict::Stranger, Verdict::NoFace]
            .into_iter()
            .find(|k| *k as u8 == v))
    }

    fn read(&mut self) -> io::Result<u8> {
        let mut b = [0];
        self.answer
            .read_exact(&mut b)
            .map_err(|_| io::Error::other("the checking process stopped"))?;
        Ok(b[0])
    }
}

fn serve(cfg: &Config, mut requests: PipeReader, mut answers: PipeWriter) -> io::Result<()> {
    let mut watcher = Watcher::new(cfg)?;
    let mut last_error = String::new();
    answers.write_all(&[0])?;
    let mut what = [0];
    while requests.read(&mut what)? == 1 {
        let result = if what[0] == RELEARN {
            watcher.relearn()
        } else {
            watcher.check()
        };
        let reply = match result {
            Ok(v) => {
                last_error.clear();
                v as u8
            }
            Err(e) => {
                // Log a lasting problem once, not every second.
                let e = e.to_string();
                if e != last_error {
                    eprintln!("glance: check failed, not locking: {e}");
                    last_error = e;
                }
                FAILED
            }
        };
        answers.write_all(&[reply])?;
    }
    Ok(())
}
