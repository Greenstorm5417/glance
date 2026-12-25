//! The parts that use the camera and the networks: check, enrol, test.

use crate::camera::{Camera, image};
use crate::config::Config;
use crate::face::{Detector, Embedder, Embedding, Face, Image, align, dot};
use crate::gallery::{Gallery, MAX_ENROLLED};
use crate::sandbox;
use crate::verdict::{Judge, LIMIT, Seen, Verdict};
use std::io::{self, Write};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Most faces examined per picture.
const MAX_FACES: usize = 3;
const WARM_UP: Duration = Duration::from_millis(1500);

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

struct Eyes<'a> {
    cfg: &'a Config,
    det: Detector,
    emb: Embedder,
}

/// A clear face.
struct Look {
    crop: Vec<f32>,
    plain: Embedding,
    score: f32,
}

impl<'a> Eyes<'a> {
    fn new(cfg: &'a Config) -> io::Result<Eyes<'a>> {
        let eyes = Eyes {
            cfg,
            det: Detector::open(&cfg.data.join("yunet.flm"))?,
            emb: Embedder::open(&cfg.data.join("sface.flm"))?,
        };
        // Whoever has eyes has no network.
        sandbox::enter(&cfg.data)?;
        Ok(eyes)
    }

    fn clear(&self, img: Image, f: &Face) -> bool {
        f.eye_dist() >= self.cfg.min_face && f.is_frontal() && f.inside(img) && well_lit(img, f)
    }

    /// Faces in a picture, largest first.
    fn faces(&self, img: Image) -> Vec<Face> {
        let mut v = self.det.detect(img);
        v.sort_by(|a, b| b.rect[2].total_cmp(&a.rect[2]));
        v
    }

    fn look(&self, img: Image, f: &Face, g: &Gallery) -> Look {
        let crop = align(img, f);
        let plain = self.emb.embed(&crop);
        Look {
            score: g.score(&plain),
            plain,
            crop,
        }
    }

    /// Steadier embedding, used before calling anyone a stranger and for templates.
    fn refine(&self, l: &Look) -> Embedding {
        self.emb.embed_mirrored(&l.crop, &l.plain)
    }

    fn observe(&self, img: Image, g: &Gallery, accept: f32) -> (Seen, Option<Look>) {
        let faces = self.faces(img);
        let Some(biggest) = faces.first().map(|f| f.rect[2]) else {
            return (Seen::Nothing, None);
        };
        let mut best: Option<Look> = None;
        let mut unclear = false;
        for f in faces.iter().take(MAX_FACES) {
            if !self.clear(img, f) {
                // Someone just as close whose face cannot be read may be the owner.
                unclear |= f.rect[2] > 0.6 * biggest;
                continue;
            }
            let mut l = self.look(img, f, g);
            if l.score < accept {
                l.plain = self.refine(&l);
                l.score = g.score(&l.plain);
            }
            if best.as_ref().is_none_or(|b| l.score > b.score) {
                best = Some(l);
            }
            if best.as_ref().unwrap().score >= accept {
                break;
            }
        }
        match best {
            Some(l) if l.score >= accept || !unclear => (Seen::Face(l.score), Some(l)),
            _ => (Seen::Unclear, None),
        }
    }
}

/// Neither blown out nor nearly black where the face is.
fn well_lit(img: Image, f: &Face) -> bool {
    let [x, y, w, h] = f.rect;
    let clip = |v: f32, max: usize| (v.max(0.0) as usize).min(max);
    let (x0, x1) = (clip(x, img.w), clip(x + w, img.w));
    let (mut n, mut sum, mut hot) = (0u32, 0u32, 0u32);
    for row in (clip(y, img.h)..clip(y + h, img.h)).step_by(2) {
        for v in img.px[row * img.w..][x0..x1].iter().step_by(2) {
            n += 1;
            sum += *v as u32;
            hot += (*v >= 250) as u32;
        }
    }
    n > 0 && sum / n >= 16 && hot * 5 < n
}

/// Everything a check needs, kept loaded between checks. Only the camera is opened anew,
/// so that it is off and free for other programs in between.
pub struct Watcher<'a> {
    eyes: Eyes<'a>,
    gallery: Gallery,
    /// When the gallery file was last changed, to notice a new enrolment.
    stamp: SystemTime,
}

impl<'a> Watcher<'a> {
    pub fn new(cfg: &'a Config) -> io::Result<Watcher<'a>> {
        let eyes = Eyes::new(cfg)?;
        let owner = cfg.data.join("owner.bin");
        Ok(Watcher {
            stamp: std::fs::metadata(&owner)?.modified()?,
            gallery: Gallery::load(&owner)?,
            eyes,
        })
    }

    /// Look at who is there.
    pub fn check(&mut self) -> io::Result<Verdict> {
        self.with_camera(decide)
    }

    /// Learn the current appearance of the person who just unlocked the screen.
    pub fn relearn(&mut self) -> io::Result<Verdict> {
        self.with_camera(relearn)
    }

    fn with_camera(
        &mut self,
        f: fn(&Camera, &Eyes, &mut Gallery) -> io::Result<Verdict>,
    ) -> io::Result<Verdict> {
        let cfg = self.eyes.cfg;
        let owner = cfg.data.join("owner.bin");
        let stamp = std::fs::metadata(&owner)?.modified()?;
        if stamp != self.stamp {
            self.gallery = Gallery::load(&owner)?;
            self.stamp = stamp;
        }
        let cam = Camera::open(&cfg.camera)?;
        let r = f(&cam, &self.eyes, &mut self.gallery);
        cam.close();
        r
    }
}

fn decide(cam: &Camera, eyes: &Eyes, g: &mut Gallery) -> io::Result<Verdict> {
    let mut judge = Judge::new(eyes.cfg.threshold);
    let start = Instant::now();
    let deadline = start + LIMIT + Duration::from_millis(500);
    let mut scores = String::new();
    loop {
        // The picture is gone after this statement; `look` holds at most the face crop.
        let (seen, look) = match cam.picture(deadline)? {
            Some(px) => eyes.observe(image(&px), g, judge.accept),
            None => (Seen::Nothing, None),
        };
        if let Seen::Face(s) = seen {
            scores += &format!(" {s:.2}");
        }
        let Some(v) = judge.see(seen, start.elapsed()) else {
            continue;
        };
        if v == Verdict::Stranger {
            eprintln!("glance: stranger, scores{scores}");
        }
        if let (Verdict::Owner, Some(l), true) = (v, look, eyes.cfg.learn) {
            // Cheap test first: most checks see a look that is already known.
            if g.clone().learn(&l.plain, false, unix_now()) {
                let e = eyes.refine(&l);
                store(eyes.cfg, g, &e, false)?;
            }
        }
        return Ok(v);
    }
}

fn store(cfg: &Config, g: &mut Gallery, e: &Embedding, password: bool) -> io::Result<()> {
    if g.learn(e, password, unix_now()) {
        g.save(&cfg.data.join("owner.bin"))?;
        eprintln!("glance: learned a new look ({} so far)", g.learned.len());
    }
    Ok(())
}

/// The password was just typed: take up to three pictures of a lone face. Scoring uses
/// the three best templates, so a new look needs three to be recognised by itself.
fn relearn(cam: &Camera, eyes: &Eyes, g: &mut Gallery) -> io::Result<Verdict> {
    let start = Instant::now();
    let mut got: Vec<Embedding> = Vec::new();
    while start.elapsed() < LIMIT && got.len() < 3 {
        let Some(px) = cam.picture(start + LIMIT + Duration::from_millis(500))? else {
            continue;
        };
        if start.elapsed() < WARM_UP / 3 * (got.len() as u32 + 1) {
            continue;
        }
        let img = image(&px);
        let faces = eyes.faces(img);
        if faces.len() > 1 {
            // Two people: the password does not say whose face this is.
            return Ok(Verdict::NoFace);
        }
        if let Some(f) = faces.first().filter(|f| eyes.clear(img, f)) {
            got.push(eyes.refine(&eyes.look(img, f, g)));
        }
    }
    // All pictures must show the same person.
    let same = got.len() == 3 && dot(&got[0], &got[1]) > 0.5 && dot(&got[1], &got[2]) > 0.5;
    if same && eyes.cfg.learn && g.score(&got[0]) < eyes.cfg.threshold + 0.1 {
        store_all(eyes.cfg, g, &got)?;
    }
    Ok(if same {
        Verdict::Owner
    } else {
        Verdict::NoFace
    })
}

fn store_all(cfg: &Config, g: &mut Gallery, got: &[Embedding]) -> io::Result<()> {
    let before = g.learned.len();
    if !g.learn_set(got, unix_now()) {
        return Ok(());
    }
    g.save(&cfg.data.join("owner.bin"))?;
    eprintln!(
        "glance: learned a new look after the password ({before} -> {} learned)",
        g.learned.len()
    );
    Ok(())
}

pub fn enroll(cfg: &Config) -> io::Result<()> {
    std::fs::create_dir_all(&cfg.data)?;
    let eyes = Eyes::new(cfg)?;
    let cam = Camera::open(&cfg.camera)?;
    let r = enroll_with(&cam, &eyes);
    cam.close();
    r
}

const POSES: [&str; 6] = [
    "Look at the screen as you normally do",
    "Turn your head slightly left",
    "Turn your head slightly right",
    "Tilt your head down a little, as if looking at the keyboard",
    "Lean back, further from the screen",
    "Put your glasses on, or take them off (or just look at the screen again)",
];

fn enroll_with(cam: &Camera, eyes: &Eyes) -> io::Result<()> {
    if !cam.is_infrared() {
        println!("Note: this camera has no controllable infrared light, so a photo could fool it.");
    }
    println!("Only you should be in view. Pictures are not saved, only numbers derived from them.");
    let mut g = Gallery::default();
    let per_pose = MAX_ENROLLED / POSES.len();
    for (n, pose) in POSES.iter().enumerate() {
        print!("\n[{}/{}] {pose}, then press Enter. ", n + 1, POSES.len());
        io::stdout().flush()?;
        if io::stdin().read_line(&mut String::new())? == 0 {
            return Err(io::Error::other("enrolment needs a terminal"));
        }
        let start = Instant::now();
        let (mut got, mut next) = (0, WARM_UP / 3);
        while got < per_pose {
            let t = start.elapsed();
            if t > Duration::from_secs(20) {
                println!("no clear face for this one, moving on");
                break;
            }
            // Frames queued during the prompt are stale; `next` also skips those.
            let Some(px) = cam.picture(Instant::now() + Duration::from_secs(3))? else {
                continue;
            };
            if t < next {
                continue;
            }
            let img = image(&px);
            let faces = eyes.faces(img);
            if let [f] = faces[..]
                && eyes.clear(img, &f)
            {
                let l = eyes.look(img, &f, &g);
                g.enrolled.push(eyes.refine(&l));
                got += 1;
                next = t + Duration::from_millis(400);
                print!("*");
                io::stdout().flush()?;
            }
        }
    }
    println!();
    let dropped = g.drop_outliers(eyes.cfg.threshold);
    if g.enrolled.len() < 8 {
        return Err(io::Error::other(format!(
            "only {} usable pictures ({dropped} did not match the others); nothing was saved",
            g.enrolled.len()
        )));
    }
    let low = g.leave_one_out().into_iter().fold(1.0, f32::min);
    g.save(&eyes.cfg.data.join("owner.bin"))?;
    println!("Saved {} templates ({dropped} dropped).", g.enrolled.len());
    println!(
        "Weakest one scores {low:.2} against the others; the threshold is {:.2}.",
        eyes.cfg.threshold
    );
    Ok(())
}

/// Print live scores without locking anything.
pub fn live(cfg: &Config, seconds: u64) -> io::Result<()> {
    let g = Gallery::load(&cfg.data.join("owner.bin"))?;
    let eyes = Eyes::new(cfg)?;
    let cam = Camera::open(&cfg.camera)?;
    let r = live_with(&cam, &eyes, &g, seconds);
    cam.close();
    r
}

fn live_with(cam: &Camera, eyes: &Eyes, g: &Gallery, seconds: u64) -> io::Result<()> {
    println!(
        "accept >= {:.2}, stranger < {:.2}",
        eyes.cfg.threshold,
        Judge::new(eyes.cfg.threshold).reject
    );
    let end = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < end {
        let Some(px) = cam.picture(Instant::now() + Duration::from_secs(3))? else {
            println!("dark");
            continue;
        };
        let img = image(&px);
        let t = Instant::now();
        let faces = eyes.faces(img);
        let detect = t.elapsed();
        if faces.is_empty() {
            println!("no face");
        }
        for f in &faces {
            let clear = eyes.clear(img, f);
            let t = Instant::now();
            let l = eyes.look(img, f, g);
            println!(
                "score {:.2}  eyes {:3.0} px  {}  (detect {:.0} ms, recognise {:.0} ms)",
                l.score,
                f.eye_dist(),
                if clear { "clear  " } else { "unclear" },
                detect.as_secs_f32() * 1e3,
                t.elapsed().as_secs_f32() * 1e3
            );
        }
    }
    Ok(())
}
