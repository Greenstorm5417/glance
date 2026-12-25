//! What the owner looks like: fixed templates from enrolment plus learned ones.
//!
//! Learning follows the template-update literature:
//! - A stricter bar for learning than for accepting (arXiv 1911.12688).
//! - The bar is measured against the *enrolled* templates only. Learned ones never vouch
//!   for new ones, so an attacker cannot walk the gallery towards their own face step by
//!   step, the attack in "Biometric Backdoors" (arXiv 1905.09162).
//! - Scores average the three best matches. In that paper nearest-match scoring was the
//!   easiest to poison, because one bad template is enough.

use crate::face::{DIM, Embedding, dot};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

pub const MAX_ENROLLED: usize = 24;
pub const MAX_LEARNED: usize = 12;
/// Score against enrolled templates needed to learn without a password. On LFW no more
/// than 1 impostor in 10,000 passes 0.45, so this leaves a wide margin.
const LEARN_MIN: f32 = 0.55;
/// The same after the owner typed the password: that is strong evidence by itself, but
/// a clearly different person must still not get in.
const LEARN_MIN_PASSWORD: f32 = 0.25;
/// Faces closer than this to a stored template teach nothing new.
const KNOWN: f32 = 0.75;
/// Seconds between two templates learned without a password.
const LEARN_EVERY: u64 = 1800;

#[derive(Default, Clone, Debug, PartialEq)]
pub struct Gallery {
    pub enrolled: Vec<Embedding>,
    pub learned: Vec<Embedding>,
    pub last_learned: u64,
}

/// Mean of the three best similarities.
fn top3(set: impl Iterator<Item = f32>) -> f32 {
    let mut best = [f32::MIN; 3];
    let mut n = 0;
    for s in set {
        n += 1;
        if s > best[2] {
            best[2] = s;
            best.sort_by(|a, b| b.total_cmp(a));
        }
    }
    let n = n.min(3);
    if n == 0 {
        -1.0
    } else {
        best[..n].iter().sum::<f32>() / n as f32
    }
}

impl Gallery {
    pub fn score(&self, e: &Embedding) -> f32 {
        top3(self.enrolled.iter().chain(&self.learned).map(|t| dot(t, e)))
    }

    fn enrolled_score(&self, e: &Embedding) -> f32 {
        top3(self.enrolled.iter().map(|t| dot(t, e)))
    }

    /// Consider adding a face that was judged to be the owner. Returns true if learned.
    pub fn learn(&mut self, e: &Embedding, password: bool, now: u64) -> bool {
        let min = if password {
            LEARN_MIN_PASSWORD
        } else {
            LEARN_MIN
        };
        let nearest = self
            .enrolled
            .iter()
            .chain(&self.learned)
            .map(|t| dot(t, e))
            .fold(-1.0, f32::max);
        let too_soon = !password && now < self.last_learned.saturating_add(LEARN_EVERY);
        // A clock set back must not stop learning for good.
        let too_soon = too_soon && now >= self.last_learned;
        // Written so that a NaN embedding is refused.
        let ok = self.enrolled_score(e) >= min && nearest < KNOWN;
        if !ok || too_soon {
            return false;
        }
        if self.learned.len() >= MAX_LEARNED {
            self.learned.remove(self.most_redundant());
        }
        self.learned.push(*e);
        self.last_learned = now;
        true
    }

    /// Learn several pictures of the person who just typed the password. They resemble
    /// each other, so novelty is judged for the set, against what was known before.
    pub fn learn_set(&mut self, set: &[Embedding], now: u64) -> bool {
        let before = self.clone();
        for e in set {
            if !before.clone().learn(e, true, now) {
                return false;
            }
        }
        for e in set {
            if self.learned.len() >= MAX_LEARNED {
                // Oldest first: redundancy would throw out the set being added.
                self.learned.remove(0);
            }
            self.learned.push(*e);
        }
        self.last_learned = now;
        true
    }

    /// The learned template that is best covered by the others; the oldest wins ties.
    fn most_redundant(&self) -> usize {
        let cover = |i: usize| {
            let others = self
                .learned
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, t)| t);
            others
                .chain(&self.enrolled)
                .map(|t| dot(t, &self.learned[i]))
                .fold(-1.0, f32::max)
        };
        let mut best = (0, f32::MIN);
        for i in 0..self.learned.len() {
            let c = cover(i);
            if c > best.1 {
                best = (i, c);
            }
        }
        best.0
    }

    /// Drop enrolment samples that disagree with the rest. Returns how many went.
    pub fn drop_outliers(&mut self, min: f32) -> usize {
        let n = self.enrolled.len();
        let scores = self.leave_one_out();
        let mut keep = scores.iter().map(|s| *s >= min);
        self.enrolled.retain(|_| keep.next().unwrap());
        n - self.enrolled.len()
    }

    /// Each enrolled sample scored against all the others.
    pub fn leave_one_out(&self) -> Vec<f32> {
        let e = &self.enrolled;
        (0..e.len())
            .map(|i| top3((0..e.len()).filter(|j| *j != i).map(|j| dot(&e[i], &e[j]))))
            .collect()
    }

    pub fn load(path: &Path) -> io::Result<Gallery> {
        Self::decode(&fs::read(path)?).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "the face file is damaged; enrol again",
            )
        })
    }

    fn decode(d: &[u8]) -> Option<Gallery> {
        let (head, body) = d.split_at_checked(16)?;
        let (a, b) = (head[4] as usize, head[5] as usize);
        let sizes =
            a > 0 && a <= MAX_ENROLLED && b <= MAX_LEARNED && body.len() == (a + b) * DIM * 4;
        if &head[..4] != b"FLG1" || !sizes {
            return None;
        }
        let mut all = Vec::with_capacity(a + b);
        for c in body.as_chunks::<{ DIM * 4 }>().0 {
            let e: Embedding =
                std::array::from_fn(|i| f32::from_le_bytes(c[i * 4..][..4].try_into().unwrap()));
            // A template that is not a unit vector could match everybody.
            if (dot(&e, &e) - 1.0).abs() > 1e-3 || e.iter().any(|v| !v.is_finite()) {
                return None;
            }
            all.push(e);
        }
        let learned = all.split_off(a);
        Some(Gallery {
            enrolled: all,
            learned,
            last_learned: u64::from_le_bytes(head[8..].try_into().ok()?),
        })
    }

    fn encode(&self) -> Vec<u8> {
        let mut d = b"FLG1".to_vec();
        d.extend([self.enrolled.len() as u8, self.learned.len() as u8, 0, 0]);
        d.extend(self.last_learned.to_le_bytes());
        for e in self.enrolled.iter().chain(&self.learned) {
            e.iter().for_each(|v| d.extend(v.to_le_bytes()));
        }
        d
    }

    /// Replace the file atomically, readable by the owner only.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let tmp = path.with_extension("new");
        let _ = fs::remove_file(&tmp);
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(&self.encode())?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit vector at cosine `c` from axis 0, leaning towards axis `k`.
    fn at(c: f32, k: usize) -> Embedding {
        let mut e = [0.0; DIM];
        e[0] = c;
        e[k] = (1.0 - c * c).sqrt();
        e
    }

    fn owner() -> Gallery {
        Gallery {
            enrolled: (1..=6).map(|k| at(0.95, k)).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn scores_need_three_agreeing_templates() {
        let mut g = owner();
        assert!(g.score(&at(0.95, 9)) > 0.85);
        let stranger = at(0.0, 20);
        assert!(g.score(&stranger) < 0.1);
        g.learned.push(stranger); // one poisoned template is not enough to be accepted
        assert!(g.score(&stranger) < 0.4);
        assert_eq!(Gallery::default().score(&stranger), -1.0);
    }

    #[test]
    fn learns_new_looks_but_not_strangers_or_repeats() {
        let mut g = owner();
        assert!(!g.learn(&at(0.95, 9), false, 10_000), "already known");
        assert!(!g.learn(&at(0.4, 9), false, 10_000), "not certain enough");
        assert!(g.learn(&at(0.7, 9), false, 10_000));
        assert!(!g.learn(&at(0.7, 10), false, 10_001), "rate limited");
        assert!(g.learn(&at(0.4, 11), true, 10_002), "password vouches");
        assert!(
            !g.learn(&at(0.1, 12), true, 10_003),
            "even a password does not admit a stranger"
        );
        assert!(!g.learn(&[f32::NAN; DIM], true, 10_004));
    }

    #[test]
    fn learned_templates_cannot_vouch_for_a_drifting_face() {
        let mut g = owner();
        let (mut c, mut now) = (0.75, 10_000);
        while c > 0.0 {
            g.learn(&at(c, 30), false, now);
            c -= 0.02;
            now += LEARN_EVERY;
        }
        assert!(!g.learned.is_empty());
        assert!(g.learned.iter().all(|e| g.enrolled_score(e) >= LEARN_MIN));
    }

    #[test]
    fn the_gallery_stays_bounded_and_keeps_variety() {
        let mut g = owner();
        // Miri is slow; 14 rounds still overflow the gallery twice.
        for i in 0..if cfg!(miri) { 14 } else { 40 } {
            g.learn(&at(0.7, 10 + i), true, i as u64);
        }
        assert_eq!(g.learned.len(), MAX_LEARNED);
        assert_eq!(g.enrolled.len(), 6);
    }

    #[test]
    fn a_password_teaches_a_whole_new_look_at_once() {
        let mut g = owner();
        let new = at(0.4, 50);
        assert!(g.score(&new) < 0.42);
        assert!(g.learn_set(&[new; 3], 5));
        assert!(g.score(&new) > 0.9);
        assert!(
            !g.learn_set(&[at(0.1, 60); 3], 6),
            "a stranger with the password is not learned"
        );
    }

    #[test]
    fn files_round_trip_and_damage_is_noticed() {
        let mut g = owner();
        g.learn(&at(0.7, 9), true, 77);
        let d = g.encode();
        assert_eq!(Gallery::decode(&d), Some(g));
        assert_eq!(Gallery::decode(&d[..d.len() - 1]), None);
        assert_eq!(Gallery::decode(&[]), None);
        let mut bad = d.clone();
        bad[16..20].copy_from_slice(&9.0f32.to_le_bytes());
        assert_eq!(Gallery::decode(&bad), None);
    }
}
