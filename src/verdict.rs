//! Turns per-frame observations into one answer.

use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Verdict {
    Owner = 0,
    Stranger = 1,
    NoFace = 2,
}

/// What one picture showed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Seen {
    /// No face at all, or a picture that was too dark.
    Nothing,
    /// A face that is too small, turned away or badly lit to judge.
    Unclear,
    /// Best score among the clear faces.
    Face(f32),
}

pub struct Judge {
    /// At or above: the owner.
    pub accept: f32,
    /// Below: evidence of a stranger. In between counts for neither: that is where the
    /// owner lands at an odd angle, while other people rarely stay there for long.
    pub reject: f32,
    strikes: u32,
    last_strike: Option<Duration>,
    face_seen: bool,
}

/// Pictures of a stranger needed, and the least time between two that count, so one
/// odd moment (a blink, motion blur) cannot lock the screen.
const STRIKES: u32 = 3;
const SPACING: Duration = Duration::from_millis(200);
const GIVE_UP_EMPTY: Duration = Duration::from_millis(1200);
pub const LIMIT: Duration = Duration::from_millis(3000);

impl Judge {
    pub fn new(accept: f32) -> Judge {
        Judge {
            accept,
            reject: accept - 0.17,
            strikes: 0,
            last_strike: None,
            face_seen: false,
        }
    }

    /// Feed one observation made `t` after the start. Some(_) ends the check.
    pub fn see(&mut self, seen: Seen, t: Duration) -> Option<Verdict> {
        match seen {
            Seen::Face(s) if s >= self.accept => return Some(Verdict::Owner),
            Seen::Face(s) if s < self.reject => {
                self.face_seen = true;
                if self.last_strike.is_none_or(|l| t >= l + SPACING) {
                    self.strikes += 1;
                    self.last_strike = Some(t);
                }
                if self.strikes >= STRIKES {
                    return Some(Verdict::Stranger);
                }
            }
            Seen::Nothing => {}
            _ => self.face_seen = true,
        }
        let limit = if self.face_seen { LIMIT } else { GIVE_UP_EMPTY };
        (t >= limit).then_some(Verdict::NoFace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Seen::*;

    /// One observation every 70 ms.
    fn judge(seen: &[Seen]) -> Option<Verdict> {
        let mut j = Judge::new(0.42);
        seen.iter()
            .enumerate()
            .find_map(|(i, s)| j.see(*s, Duration::from_millis(70 * i as u64)))
    }

    #[test]
    fn owner_ends_the_check_at_once() {
        assert_eq!(judge(&[Face(0.42)]), Some(Verdict::Owner));
        assert_eq!(
            judge(&[Face(0.1), Face(0.2), Unclear, Face(0.6)]),
            Some(Verdict::Owner)
        );
    }

    #[test]
    fn stranger_needs_three_spaced_pictures() {
        assert_eq!(judge(&[Face(0.1); 6]), None);
        assert_eq!(judge(&[Face(0.1); 7]), Some(Verdict::Stranger));
    }

    #[test]
    fn doubt_never_locks() {
        assert_eq!(judge(&[Face(0.28); 60]), Some(Verdict::NoFace));
        assert_eq!(judge(&[Unclear; 60]), Some(Verdict::NoFace));
        assert_eq!(judge(&[Face(f32::NAN); 60]), Some(Verdict::NoFace));
    }

    #[test]
    fn an_empty_chair_ends_early() {
        assert_eq!(judge(&[Nothing; 17]), None);
        assert_eq!(judge(&[Nothing; 19]), Some(Verdict::NoFace));
    }
}
