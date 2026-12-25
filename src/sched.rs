//! When to check. Times are durations since the daemon started.

use std::time::Duration;

pub struct Schedule {
    interval: Duration,
    active: bool,
    last: Option<Duration>,
}

impl Schedule {
    pub fn new(interval: Duration) -> Schedule {
        // The compositor reports idleness, not activity, so assume activity at first.
        Schedule {
            interval,
            active: true,
            last: None,
        }
    }

    pub fn set_active(&mut self, on: bool) {
        self.active = on;
    }

    pub fn checked(&mut self, now: Duration) {
        self.last = Some(now);
    }

    /// Time until the next check; None means sleep until something happens.
    pub fn wait(&self, now: Duration) -> Option<Duration> {
        self.active.then(|| match self.last {
            Some(l) => (l + self.interval).saturating_sub(now),
            None => Duration::ZERO,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const S: fn(u64) -> Duration = Duration::from_secs;

    #[test]
    fn follows_input() {
        let mut s = Schedule::new(S(7));
        assert_eq!(s.wait(S(0)), Some(S(0)));
        s.checked(S(0));
        assert_eq!(s.wait(S(3)), Some(S(4)), "still typing");
        s.set_active(false);
        assert_eq!(s.wait(S(8)), None, "no input, no wakeups");
        s.set_active(true);
        assert_eq!(s.wait(S(5)), Some(S(2)), "input soon after a check waits");
        assert_eq!(
            s.wait(S(60)),
            Some(S(0)),
            "input after a pause checks at once"
        );
    }
}
