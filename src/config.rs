//! `~/.config/glance/config`: one `key value` per line, `#` starts a comment.

use std::path::PathBuf;
use std::time::Duration;

pub struct Config {
    pub camera: PathBuf,
    pub interval: Duration,
    pub threshold: f32,
    pub min_face: f32,
    pub lock_on_no_face: bool,
    pub learn: bool,
    /// Program and arguments that lock the screen.
    pub lock_command: Vec<String>,
    /// Process name of the locker while the screen is locked.
    pub locker_process: String,
    pub data: PathBuf,
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
}

impl Config {
    pub fn load() -> Config {
        let dir = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join(".config"));
        Self::parse(&std::fs::read_to_string(dir.join("glance/config")).unwrap_or_default())
    }

    fn parse(text: &str) -> Config {
        let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from);
        let mut c = Config {
            camera: "/dev/video2".into(),
            interval: Duration::from_secs(1),
            threshold: 0.42,
            min_face: 28.0,
            lock_on_no_face: false,
            learn: true,
            lock_command: vec!["swaylock".into()],
            locker_process: String::new(),
            data: data
                .unwrap_or_else(|| home().join(".local/share"))
                .join("glance"),
        };
        for line in text.lines() {
            let line = line.split('#').next().unwrap().trim();
            let Some((k, v)) = line.split_once(char::is_whitespace) else {
                if !line.is_empty() {
                    eprintln!("glance: config: no value for {line:?}");
                }
                continue;
            };
            let v = v.trim();
            let num = |lo: f32, hi: f32| v.parse().ok().filter(|n| (lo..=hi).contains(n));
            let flag = match v {
                "on" => Some(true),
                "off" => Some(false),
                _ => None,
            };
            let known = match k {
                "camera" => set(&mut c.camera, Some(v.into())),
                "interval" => set(
                    &mut c.interval,
                    num(0.2, 600.0).map(Duration::from_secs_f32),
                ),
                "threshold" => set(&mut c.threshold, num(0.2, 0.9)),
                "min_face" => set(&mut c.min_face, num(10.0, 300.0)),
                "lock_on_no_face" => set(&mut c.lock_on_no_face, flag),
                "learn" => set(&mut c.learn, flag),
                "lock_command" => set(
                    &mut c.lock_command,
                    Some(v.split_whitespace().map(String::from).collect()),
                ),
                "locker_process" => set(&mut c.locker_process, Some(v.into())),
                _ => false,
            };
            if !known {
                eprintln!("glance: config: skipping {line:?}");
            }
        }
        if c.locker_process.is_empty() {
            let program = c.lock_command[0].rsplit('/').next().unwrap();
            c.locker_process = program.into();
        }
        c
    }
}

/// Store a valid value; false if there is none.
fn set<T>(slot: &mut T, value: Option<T>) -> bool {
    let valid = value.is_some();
    if let Some(v) = value {
        *slot = v;
    }
    valid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_values_and_skips_nonsense() {
        let c = Config::parse(
            "interval 5\nthreshold 7 \nlock_on_no_face on # strict\nwhat ever\nlearn\ncamera /dev/video0",
        );
        assert_eq!(c.interval, Duration::from_secs(5));
        assert_eq!(c.threshold, 0.42);
        assert!(c.lock_on_no_face && c.learn);
        assert_eq!(c.camera, PathBuf::from("/dev/video0"));
    }
    #[test]
    fn the_locker_process_follows_the_command() {
        let c = Config::parse("");
        assert_eq!(
            (c.lock_command, c.locker_process),
            (vec!["swaylock".to_string()], "swaylock".to_string())
        );
        let c = Config::parse("lock_command /usr/bin/waylock -fork-on-lock");
        assert_eq!(c.lock_command, ["/usr/bin/waylock", "-fork-on-lock"]);
        assert_eq!(c.locker_process, "waylock");
        let c = Config::parse("locker_process hyprlock\nlock_command /opt/lock.sh");
        assert_eq!(c.locker_process, "hyprlock");
    }
}
