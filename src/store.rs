//! The phrases kept for learning: <dir>/<date>/<time>.wav with <time>.json beside it (what the network heard). A
//! phrase whose text a person corrected (`gold` in its json) is the measure of the learning and never leaves.
use std::path::{Path, PathBuf};

/// One phrase on the disk.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    /// days since the epoch, from the name of its folder
    pub day: i64,
    pub wav: PathBuf,
    pub bytes: u64,
    pub gold: bool,
    /// the model that understood the talk marked words of it
    pub marked: bool,
}

/// The phrases that leave now: those older than `keep_days`, then the oldest until the rest fits `budget_bytes`.
/// A marked phrase has no age and leaves for want of room only, after all that are not marked.
/// Gold phrases stay and their bytes are not counted against the budget.
pub fn to_remove(items: &[Item], today: i64, keep_days: u32, budget_bytes: u64) -> Vec<usize> {
    let mut by_age: Vec<usize> = (0..items.len()).filter(|&i| !items[i].gold).collect();
    by_age.sort_by_key(|&i| (items[i].marked, items[i].day));
    let mut left: u64 = by_age.iter().map(|&i| items[i].bytes).sum();
    let mut out = Vec::new();
    for i in by_age {
        let young = items[i].marked || today - items[i].day <= i64::from(keep_days);
        if young && left <= budget_bytes {
            break;
        }
        left -= items[i].bytes;
        out.push(i);
    }
    out
}

/// Days since the epoch of a folder named YYYY-MM-DD.
pub fn day_of(name: &str) -> Option<i64> {
    let mut parts = name.split('-');
    let (y, m, d): (i64, i64, i64) = (parts.next()?.parse().ok()?, parts.next()?.parse().ok()?, parts.next()?.parse().ok()?);
    if parts.next().is_some() || name.len() != 10 || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // the civil calendar counted from March, so that the leap day is the last of its year
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146097 + doe - 719468)
}

fn meta(wav: &Path) -> serde_json::Value {
    std::fs::read(wav.with_extension("json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(serde_json::Value::Null)
}

/// The words of a text, each with its place in it: letters and digits in lower case, ё as е (as `wer::words`).
fn spans(text: &str) -> Vec<(usize, usize, String)> {
    let mut out: Vec<(usize, usize, String)> = Vec::new();
    let mut open = false;
    for (at, c) in text.char_indices() {
        if c.is_alphanumeric() {
            let lower: String = c.to_lowercase().map(|l| if l == 'ё' { 'е' } else { l }).collect();
            match out.last_mut().filter(|_| open) {
                Some(word) => {
                    word.1 = at + c.len_utf8();
                    word.2.push_str(&lower);
                }
                None => out.push((at, at + c.len_utf8(), lower)),
            }
            open = true;
        } else {
            open = false;
        }
    }
    out
}

/// Where the words `want` stand in a row in the text: from the first letter of the first to the end of the last.
fn find(text: &str, want: &[String]) -> Option<(usize, usize)> {
    let words = spans(text);
    let at = (0..words.len().checked_sub(want.len())? + 1).find(|&i| words[i..i + want.len()].iter().map(|w| &w.2).eq(want.iter()))?;
    Some((words[at].0, words[at + want.len() - 1].1))
}

pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Store { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The text of the phrase and whether a word of it is known to be said.
    pub fn truth(&self, wav: &Path) -> (String, bool) {
        let (text, known) = self.said(wav);
        (text, !known.is_empty())
    }

    /// The text of the phrase and the places in it known to be said: all of a text a person gave, else what the
    /// network heard with the marked words put right, and those words alone.
    pub fn said(&self, wav: &Path) -> (String, Vec<std::ops::Range<usize>>) {
        let m = meta(wav);
        if let (true, Some(text)) = (m["gold"] == true, m["text"].as_str()) {
            return (text.to_string(), vec![0..text.len()]);
        }
        let mut text = m["heard"].as_str().unwrap_or_default().to_string();
        let mut known: Vec<std::ops::Range<usize>> = Vec::new();
        for (heard, said) in self.marks(wav) {
            let want: Vec<String> = spans(&heard).into_iter().map(|w| w.2).collect();
            // a word already put right is not looked into again
            let Some((from, to)) = find(&text, &want).filter(|(from, to)| known.iter().all(|k| k.end <= *from || *to <= k.start)) else { continue };
            text.replace_range(from..to, &said);
            for k in known.iter_mut().filter(|k| k.start >= to) {
                *k = k.start + said.len() - (to - from)..k.end + said.len() - (to - from);
            }
            known.push(from..from + said.len());
        }
        (text, known)
    }

    /// Notes that in the newest phrase with the words `heard` the words `said` were said. None when no phrase has them.
    pub fn mark(&self, heard: &str, said: &str) -> std::io::Result<Option<PathBuf>> {
        let want: Vec<String> = spans(heard).into_iter().map(|w| w.2).collect();
        if want.is_empty() {
            return Ok(None);
        }
        let mut items = self.items();
        items.sort_by(|a, b| b.wav.cmp(&a.wav));
        let Some(item) = items.iter().find(|i| find(&self.heard(&i.wav), &want).is_some()) else { return Ok(None) };
        let mut m = meta(&item.wav);
        let mark = serde_json::json!({"heard": heard.trim(), "said": said.trim()});
        let mut marks = m["marks"].as_array().cloned().unwrap_or_default();
        if !marks.contains(&mark) {
            marks.push(mark);
            m["marks"] = marks.into();
            std::fs::write(item.wav.with_extension("json"), m.to_string())?;
        }
        Ok(Some(item.wav.clone()))
    }

    /// The marks of a phrase, in the order they came: (heard, said).
    pub fn marks(&self, wav: &Path) -> Vec<(String, String)> {
        let pair = |m: &serde_json::Value| Some((m["heard"].as_str()?.to_string(), m["said"].as_str()?.to_string()));
        meta(wav)["marks"].as_array().map(|a| a.iter().filter_map(pair).collect()).unwrap_or_default()
    }

    /// What the network heard in the phrase (empty when its json is gone).
    pub fn heard(&self, wav: &Path) -> String {
        meta(wav)["heard"].as_str().unwrap_or_default().to_string()
    }

    /// Keeps one phrase: 16-bit mono PCM at `rate` and the text the network heard. `date` is YYYY-MM-DD, `time` HH-MM-SS.
    pub fn keep(&self, date: &str, time: &str, rate: u32, samples: &[f32], heard: &str) -> std::io::Result<PathBuf> {
        let day = self.dir.join(date);
        std::fs::create_dir_all(&day)?;
        let mut wav = day.join(format!("{time}.wav"));
        let mut n = 1;
        while wav.exists() {
            n += 1;
            wav = day.join(format!("{time}-{n}.wav"));
        }
        let data: Vec<u8> = samples.iter().flat_map(|&x| ((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
        let mut bytes = Vec::with_capacity(44 + data.len());
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&data);
        std::fs::write(&wav, bytes)?;
        std::fs::write(wav.with_extension("json"), serde_json::json!({"heard": heard, "gold": false}).to_string())?;
        Ok(wav)
    }

    pub fn items(&self) -> Vec<Item> {
        let mut out = Vec::new();
        for day in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            let Some(n) = day.file_name().to_str().and_then(day_of) else { continue };
            for f in std::fs::read_dir(day.path()).into_iter().flatten().flatten() {
                let wav = f.path();
                if wav.extension().is_some_and(|x| x == "wav") {
                    let side = std::fs::metadata(wav.with_extension("json")).map_or(0, |m| m.len());
                    let m = meta(&wav);
                    let marked = m["marks"].as_array().is_some_and(|a| !a.is_empty());
                    out.push(Item { day: n, bytes: f.metadata().map_or(0, |m| m.len()) + side, gold: m["gold"] == true, marked, wav });
                }
            }
        }
        out.sort_by(|a, b| a.wav.cmp(&b.wav));
        out
    }

    /// Removes what `to_remove` names, and the folders of days left empty. Returns how many phrases left.
    pub fn expire(&self, today: i64, keep_days: u32, budget_bytes: u64) -> usize {
        let items = self.items();
        let gone = to_remove(&items, today, keep_days, budget_bytes);
        for &i in &gone {
            let _ = std::fs::remove_file(&items[i].wav);
            let _ = std::fs::remove_file(items[i].wav.with_extension("json"));
            // a folder that still holds a phrase refuses to go
            if let Some(day) = items[i].wav.parent() {
                let _ = std::fs::remove_dir(day);
            }
        }
        gone.len()
    }

    /// Marks the phrase as corrected by a person: `text` is its true text.
    pub fn correct(&self, wav: &Path, text: &str) -> std::io::Result<()> {
        let mut m = meta(wav);
        if !m.is_object() {
            m = serde_json::json!({});
        }
        m["gold"] = true.into();
        m["text"] = text.into();
        std::fs::write(wav.with_extension("json"), m.to_string())
    }

    /// Removes every phrase, the corrected ones too: the person asked for it.
    pub fn clear(&self) -> std::io::Result<()> {
        match std::fs::remove_dir_all(&self.dir) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the model that understood the talk says of a phrase: these words were heard, those were said. The mark
    /// goes to the newest phrase that has the words, and the text of the phrase is then the one with them put right.
    #[test]
    fn a_mark_goes_to_the_newest_phrase_with_the_words_and_puts_them_right() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::new(d.path());
        let old = s.keep("2026-12-19", "10-00-00", 16000, &[0.0; 16], "Открой кандл и покажи тест.").unwrap();
        let new = s.keep("2026-12-20", "09-00-00", 16000, &[0.0; 16], "Сеть в и т, крейт Кандл готов").unwrap();
        assert_eq!(s.truth(&new), ("Сеть в и т, крейт Кандл готов".to_string(), false));
        assert_eq!(s.mark("кандл", "candle").unwrap(), Some(new.clone()), "the case and the marks around a word do not matter");
        assert_eq!(s.mark("в и т", "ViT").unwrap(), Some(new.clone()));
        assert_eq!(s.mark("кандл", "candle").unwrap(), Some(new.clone()), "said twice, kept once");
        assert_eq!(s.marks(&new), [("кандл".to_string(), "candle".to_string()), ("в и т".to_string(), "ViT".to_string())]);
        assert_eq!(s.truth(&new), ("Сеть ViT, крейт candle готов".to_string(), true));
        // what is known to be said is those words alone, the rest is what the network heard
        let (text, known) = s.said(&new);
        assert_eq!(known.iter().map(|r| &text[r.clone()]).collect::<Vec<_>>(), ["candle", "ViT"]);
        assert!(s.said(&old).1.is_empty());
        // a text a person gave is known whole
        std::fs::write(old.with_extension("json"), r#"{"heard":"a","gold":true,"text":"Открой candle"}"#).unwrap();
        assert_eq!(s.said(&old), ("Открой candle".to_string(), vec![0.."Открой candle".len()]));
        assert!(s.marks(&old).is_empty(), "the older phrase with the same word is not touched");
        assert_eq!(s.heard(&new), "Сеть в и т, крейт Кандл готов", "what was heard stays as it was");
        assert_eq!(s.mark("чего не было", "ничего").unwrap(), None);
        assert_eq!(s.mark("  ", "пусто").unwrap(), None);
    }

    fn item(day: i64, bytes: u64, gold: bool) -> Item {
        Item { day, wav: PathBuf::from(format!("{day}-{bytes}.wav")), bytes, gold, marked: false }
    }

    /// A phrase with a mark is rare: its age does not count, and it leaves for want of room only after every other.
    #[test]
    fn a_marked_phrase_outlives_its_days_and_leaves_last_for_want_of_room() {
        let marked = |day, bytes| Item { marked: true, ..item(day, bytes, false) };
        let items = [marked(1, 100), item(2, 100, false), item(99, 100, false), marked(50, 100)];
        assert_eq!(to_remove(&items, 100, 30, 1000), [1], "only the old one nobody marked");
        assert_eq!(to_remove(&items, 100, 30, 200), [1, 2]);
        assert_eq!(to_remove(&items, 100, 30, 100), [1, 2, 0], "then the marked ones, the oldest first");
        let d = tempfile::tempdir().unwrap();
        let s = Store::new(d.path());
        let wav = s.keep("2026-01-01", "10-00-00", 16000, &[0.0; 16], "крейт кандл").unwrap();
        s.keep("2026-01-01", "10-00-01", 16000, &[0.0; 16], "без пометки").unwrap();
        s.mark("кандл", "candle").unwrap();
        assert_eq!(s.expire(day_of("2026-12-20").unwrap(), 30, 1 << 20), 1);
        assert_eq!(s.items().into_iter().map(|i| i.wav).collect::<Vec<_>>(), [wav]);
    }

    #[test]
    fn a_day_is_read_from_the_name_of_its_folder() {
        assert_eq!(day_of("1970-01-02"), Some(1));
        assert_eq!(day_of("2026-12-19").unwrap() - day_of("2026-11-19").unwrap(), 30);
        assert_eq!(day_of("2024-03-01").unwrap() - day_of("2024-02-28").unwrap(), 2, "a leap year");
        assert_eq!(day_of("recordings"), None);
        assert_eq!(day_of("2026-13-01"), None);
    }

    #[test]
    fn a_phrase_older_than_its_term_leaves_and_one_on_the_last_day_stays() {
        let items = [item(100, 10, false), item(70, 10, false), item(69, 10, false)];
        assert_eq!(to_remove(&items, 100, 30, u64::MAX), [2]);
    }

    #[test]
    fn over_the_budget_the_oldest_leave_first_until_the_rest_fits() {
        let items = [item(5, 40, false), item(3, 40, false), item(4, 40, false), item(6, 40, false)];
        assert_eq!(to_remove(&items, 6, 30, 100), [1, 2]);
        assert_eq!(to_remove(&items, 6, 30, 160), Vec::<usize>::new());
        assert_eq!(to_remove(&items, 6, 30, 0), [1, 2, 0, 3]);
    }

    #[test]
    fn a_corrected_phrase_never_leaves_and_takes_none_of_the_budget() {
        let items = [item(1, 1000, true), item(90, 40, false), item(91, 40, false)];
        assert_eq!(to_remove(&items, 100, 30, 80), Vec::<usize>::new());
        assert_eq!(to_remove(&items, 100, 5, 0), [1, 2]);
    }

    #[test]
    fn a_kept_phrase_is_a_wav_with_what_was_heard_beside_it() {
        let d = tempfile::tempdir().unwrap();
        let store = Store::new(d.path());
        let wav = store.keep("2026-12-19", "10-00-00", 16000, &[0.0, 0.5, -1.0, 2.0], "привет").unwrap();
        let bytes = std::fs::read(&wav).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(bytes.len(), 44 + 8);
        assert_eq!(i16::from_le_bytes([bytes[50], bytes[51]]), 32767, "a sample above 1 is clipped");
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(wav.with_extension("json")).unwrap()).unwrap();
        assert_eq!(meta, serde_json::json!({"heard": "привет", "gold": false}));
        // a second phrase in the same second does not overwrite the first
        let second = store.keep("2026-12-19", "10-00-00", 16000, &[0.0], "ещё").unwrap();
        assert_ne!(second, wav);
        let items = store.items();
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|i| i.day == day_of("2026-12-19").unwrap() && !i.gold));
    }

    #[test]
    fn expiry_removes_the_phrase_whole_and_the_empty_day() {
        let d = tempfile::tempdir().unwrap();
        let store = Store::new(d.path());
        let old = store.keep("2026-11-01", "10-00-00", 16000, &[0.0; 8], "старая").unwrap();
        let kept = store.keep("2026-11-01", "11-00-00", 16000, &[0.0; 8], "исправленная").unwrap();
        store.correct(&kept, "исправленная верно").unwrap();
        let new = store.keep("2026-12-19", "10-00-00", 16000, &[0.0; 8], "новая").unwrap();
        let old_alone = store.keep("2026-11-02", "10-00-00", 16000, &[0.0; 8], "одна").unwrap();
        assert_eq!(store.expire(day_of("2026-12-19").unwrap(), 30, u64::MAX), 2);
        assert!(!old.exists() && !old.with_extension("json").exists());
        assert!(!old_alone.parent().unwrap().exists(), "a day left empty goes");
        assert!(kept.exists() && new.exists());
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(kept.with_extension("json")).unwrap()).unwrap();
        assert_eq!(meta, serde_json::json!({"heard": "исправленная", "gold": true, "text": "исправленная верно"}));
        store.clear().unwrap();
        assert!(store.items().is_empty() && !kept.exists());
    }

    #[test]
    fn a_store_that_is_not_there_yet_is_empty() {
        let d = tempfile::tempdir().unwrap();
        let store = Store::new(d.path().join("learning"));
        assert!(store.items().is_empty());
        assert_eq!(store.expire(0, 1, 0), 0);
        store.clear().unwrap();
    }
}
