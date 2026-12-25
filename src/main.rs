use glance::{config::Config, daemon, vision};
use std::process::ExitCode;

const HELP: &str = "\
Usage: glance COMMAND

  enroll          teach it your face
  test [SECONDS]  show live scores, never locks
  check           look once: exit 0 owner, 1 stranger, 2 no clear face, 3 error
  daemon [--dry-run]
                  watch for input and lock when a stranger uses the computer
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let cfg = Config::load();
    let done = |r: std::io::Result<()>| r.map(|()| 0);
    let r = match args[..] {
        ["check"] => vision::Watcher::new(&cfg)
            .and_then(|mut w| w.check())
            .map(|v| v as u8),
        ["enroll"] => done(vision::enroll(&cfg)),
        ["test"] => done(vision::live(&cfg, 15)),
        ["test", s] if s.parse::<u64>().is_ok() => done(vision::live(&cfg, s.parse().unwrap())),
        ["daemon"] => done(daemon::run(&cfg, false)),
        ["daemon", "--dry-run"] => done(daemon::run(&cfg, true)),
        _ => {
            eprint!("{HELP}");
            return ExitCode::from(64);
        }
    };
    ExitCode::from(r.unwrap_or_else(|e| {
        eprintln!("glance: {e}");
        3
    }))
}
