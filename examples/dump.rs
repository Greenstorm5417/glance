//! Accuracy harness. Reads 640x360 grey frames on stdin and writes, per frame:
//! u32 face count, the best face (15 f32), its crop, and plain and mirrored embeddings.
use glance::face::*;
use std::io::{Read, Write};
use std::path::Path;

fn main() {
    let dir = std::env::args().nth(1).expect("model directory");
    let det = Detector::open(&Path::new(&dir).join("yunet.flm")).unwrap();
    let emb = Embedder::open(&Path::new(&dir).join("sface.flm")).unwrap();
    let mut px = vec![0u8; 640 * 360];
    let (mut i, mut o) = (std::io::stdin().lock(), std::io::stdout().lock());
    let (mut td, mut te, mut n) = (0.0, 0.0, 0);
    while i.read_exact(&mut px).is_ok() {
        let img = Image {
            w: 640,
            h: 360,
            px: &px,
        };
        let t = std::time::Instant::now();
        let faces = det.detect(img);
        td += t.elapsed().as_secs_f64();
        o.write_all(&(faces.len() as u32).to_le_bytes()).unwrap();
        // LFW centres its subject: take the most central face.
        let far = |f: &Face| {
            (f.rect[0] + f.rect[2] / 2.0 - 320.0).hypot(f.rect[1] + f.rect[3] / 2.0 - 180.0)
        };
        let mut v = vec![0f32; 15 + CROP * CROP + 2 * DIM];
        if let Some(f) = faces.iter().min_by(|a, b| far(a).total_cmp(&far(b))) {
            v[..4].copy_from_slice(&f.rect);
            v[4..14].copy_from_slice(f.pts.as_flattened());
            v[14] = f.score;
            let crop = align(img, f);
            let t = std::time::Instant::now();
            let e = emb.embed(&crop);
            te += t.elapsed().as_secs_f64();
            v[15..][..CROP * CROP].copy_from_slice(&crop);
            v[15 + CROP * CROP..][..DIM].copy_from_slice(&e);
            v[15 + CROP * CROP + DIM..].copy_from_slice(&emb.embed_mirrored(&crop, &e));
        }
        n += 1;
        for x in v {
            o.write_all(&x.to_le_bytes()).unwrap();
        }
    }
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let hwm = s.lines().find(|l| l.starts_with("VmHWM")).unwrap();
    eprintln!(
        "{n} frames, detect {:.1} ms, embed {:.1} ms, {hwm}",
        td / n as f64 * 1e3,
        te / n as f64 * 1e3
    );
}
