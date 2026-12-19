//! The person corrects what the network heard, in a file of their own editor: one line a phrase, a box to tick when
//! the line is read and right. Ticked lines become the corrected phrases the learning is measured on (store.rs `gold`).
use crate::store::{day_of, Item, Store};
use std::path::Path;

const HEAD: &str = "<!-- One line is one phrase: where its sound is, then what the network heard. Listen, fix the text, tick the box. Only ticked lines are taken. -->";

/// `<date>/<time>` of a phrase: its name in the file of the review.
fn name(wav: &Path) -> String {
    let part = |p: Option<&Path>| p.and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    format!("{}/{}", part(wav.parent()), part(Some(&wav.with_extension(""))))
}

/// FNV-1a of the name and the seed: an order that mixes the days and the hours.
fn mix(name: &str, seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed.wrapping_mul(0x9e3779b97f4a7c15);
    for b in name.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    h ^ (h >> 32)
}

/// An even sample of `n` phrases not yet corrected, the same for the same store and `seed`: the order of a hash of the
/// names, so that the days and the hours are mixed and nobody picks the easy ones.
pub fn sample(items: &[Item], n: usize, seed: u64) -> Vec<&Item> {
    let mut left: Vec<&Item> = items.iter().filter(|i| !i.gold).collect();
    left.sort_by_key(|i| mix(&name(&i.wav), seed));
    left.truncate(n);
    left
}

/// The file to correct: a line `- [ ] <date>/<time> | <text heard>` for each phrase of the sample.
pub fn export(store: &Store, n: usize, seed: u64) -> String {
    let items = store.items();
    let mut picked = sample(&items, n, seed);
    picked.sort_by(|a, b| a.wav.cmp(&b.wav));
    let mut out = format!("{HEAD}\n\n");
    for item in picked {
        out += &format!("- [ ] {} | {}\n", name(&item.wav), store.heard(&item.wav).replace('\n', " "));
    }
    out
}

/// Takes the ticked lines of the file into the store. Returns how many phrases were corrected and the lines it could
/// not take (no such phrase, an empty text).
pub fn import(store: &Store, text: &str) -> (usize, Vec<String>) {
    let (mut taken, mut refused) = (0, Vec::new());
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("- [x] ").or_else(|| line.strip_prefix("- [X] ")) else { continue };
        let done = rest.split_once(" |").and_then(|(name, said)| {
            let wav = store.dir().join(name.trim()).with_extension("wav");
            let said = said.trim();
            (wav.is_file() && !said.is_empty()).then(|| store.correct(&wav, said).ok()).flatten()
        });
        match done {
            Some(()) => taken += 1,
            None => refused.push(line.to_string()),
        }
    }
    (taken, refused)
}

/// Copies the phrases of an older folder of recordings (<date>/<time>.wav with <time>.txt) into the store, those not
/// there yet. Returns how many came.
pub fn adopt(store: &Store, recordings: &Path) -> std::io::Result<usize> {
    let mut came = 0;
    for day in std::fs::read_dir(recordings)?.flatten() {
        let date = day.file_name().to_string_lossy().into_owned();
        if day_of(&date).is_none() || !day.path().is_dir() {
            continue;
        }
        for f in std::fs::read_dir(day.path())?.flatten() {
            let wav = f.path();
            let Ok(heard) = std::fs::read_to_string(wav.with_extension("txt")) else { continue };
            let Some(file) = wav.file_name().filter(|_| wav.extension().is_some_and(|x| x == "wav")) else { continue };
            let to = store.dir().join(&date).join(file);
            if to.exists() {
                continue;
            }
            std::fs::create_dir_all(store.dir().join(&date))?;
            std::fs::copy(&wav, &to)?;
            std::fs::write(to.with_extension("json"), serde_json::json!({"heard": heard.trim(), "gold": false}).to_string())?;
            came += 1;
        }
    }
    Ok(came)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(n: usize) -> (tempfile::TempDir, Store) {
        let d = tempfile::tempdir().unwrap();
        let store = Store::new(d.path().join("learning"));
        for i in 0..n {
            store.keep(&format!("2026-12-{:02}", 1 + i % 20), &format!("10-00-{:02}", i % 60), 16000, &[0.0; 4], &format!("фраза {i}")).unwrap();
        }
        (d, store)
    }

    #[test]
    fn the_sample_is_even_over_the_days_repeats_itself_and_leaves_out_the_corrected() {
        let (_d, store) = filled(40);
        let items = store.items();
        let a: Vec<_> = sample(&items, 10, 1).into_iter().map(|i| i.wav.clone()).collect();
        let b: Vec<_> = sample(&items, 10, 1).into_iter().map(|i| i.wav.clone()).collect();
        assert_eq!(a, b);
        assert_eq!(a.len(), 10);
        let other: Vec<_> = sample(&items, 10, 2).into_iter().map(|i| i.wav.clone()).collect();
        assert_ne!(a, other, "another seed, another sample");
        let days: std::collections::HashSet<i64> = sample(&items, 10, 1).iter().map(|i| i.day).collect();
        assert!(days.len() >= 5, "not the first ten by name: {days:?}");
        store.correct(&a[0], "верно").unwrap();
        let items = store.items();
        assert!(sample(&items, 40, 1).iter().all(|i| i.wav != a[0]));
        assert_eq!(sample(&items, 100, 1).len(), 39);
    }

    #[test]
    fn only_ticked_lines_are_taken_with_the_text_as_the_person_left_it() {
        let (_d, store) = filled(3);
        let file = export(&store, 3, 7);
        assert_eq!(file.lines().filter(|l| l.starts_with("- [ ] 2026-12-")).count(), 3, "{file}");
        assert!(file.contains("2026-12-01/10-00-00 | фраза 0"));
        let edited = file
            .replace("- [ ] 2026-12-01/10-00-00 | фраза 0", "- [x] 2026-12-01/10-00-00 | фраза ноль | с чертой")
            .replace("- [ ] 2026-12-02/10-00-01 | фраза 1", "- [X] 2026-12-02/10-00-01 |   фраза 1  ")
            + "- [x] 2026-12-09/09-09-09 | нет такой\n- [x] 2026-12-03/10-00-02 |  \n";
        let (taken, refused) = import(&store, &edited);
        assert_eq!(taken, 2);
        assert_eq!(refused.len(), 2, "{refused:?}");
        let gold: Vec<Item> = store.items().into_iter().filter(|i| i.gold).collect();
        assert_eq!(gold.len(), 2);
        let text = |wav: &Path| serde_json::from_slice::<serde_json::Value>(&std::fs::read(wav.with_extension("json")).unwrap()).unwrap()["text"].clone();
        assert_eq!(text(&gold[0].wav), "фраза ноль | с чертой");
        assert_eq!(text(&gold[1].wav), "фраза 1", "a line ticked and left as heard is right as heard");
    }

    #[test]
    fn older_recordings_come_into_the_store_once() {
        let d = tempfile::tempdir().unwrap();
        let old = d.path().join("recordings");
        std::fs::create_dir_all(old.join("2026-11-09")).unwrap();
        let wav = Store::new(d.path().join("tmp")).keep("2026-11-09", "12-00-00", 16000, &[0.5; 4], "x").unwrap();
        std::fs::copy(&wav, old.join("2026-11-09/12-00-00.wav")).unwrap();
        std::fs::write(old.join("2026-11-09/12-00-00.txt"), "Привет мир\n").unwrap();
        std::fs::copy(&wav, old.join("2026-11-09/13-00-00.wav")).unwrap(); // no text beside it: not a phrase that was heard
        std::fs::write(old.join("2026-10-14_14-02-01-clean.wav"), b"").unwrap();
        let store = Store::new(d.path().join("learning"));
        assert_eq!(adopt(&store, &old).unwrap(), 1);
        assert_eq!(adopt(&store, &old).unwrap(), 0, "the second time nothing is new");
        let items = store.items();
        assert_eq!(items.len(), 1);
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(items[0].wav.with_extension("json")).unwrap()).unwrap();
        assert_eq!(meta, serde_json::json!({"heard": "Привет мир", "gold": false}));
        assert_eq!(std::fs::read(&items[0].wav).unwrap(), std::fs::read(&wav).unwrap());
    }
}
