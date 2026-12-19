//! One round of the learning, for any network (the `Pupil`). It learns only from my phrases in which a word is known
//! to have been said (a mark of the model that understood the talk, or a text a person gave): the rest of what the
//! network heard is nobody's word against its own. A part of those phrases it never learns from, and on them it is
//! seen whether what it became is better than what it was. A round is stopped at any moment and goes on from there
//! the next time: all of it is in memory until a candidate is accepted, and only then is something written.
use crate::accept::{verdict, Verdict};
use crate::cfg::Cfg;
use crate::split::{part, Part};
use crate::store::Store;
use crate::versions::Versions;
use crate::wer::{errors, rate};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The network that learns. It keeps what it learned in memory until `save`.
pub trait Pupil {
    /// What it reads in the phrase now.
    fn read(&mut self, wav: &Path) -> Result<String, String>;
    /// One step on the phrase with its text, towards the places of the text known to be said: the rest of the text
    /// is what stands around them and is not taught. None when `stop` said so before the step ended: then nothing
    /// changed.
    fn step(&mut self, wav: &Path, text: &str, known: &[Range<usize>], stop: &dyn Fn() -> bool) -> Result<Option<f64>, String>;
    /// What it learned, written into `dir`: the one thing of a round that reaches the disk.
    fn save(&mut self, dir: &Path) -> Result<(), String>;
    /// To the network nobody taught: every version is taught from it, not from the version before, so that what one
    /// version got wrong is not what the next one starts with.
    fn anew(&mut self) -> Result<(), String>;
    /// Back to what it was before the round: the version in use.
    fn reset(&mut self) -> Result<(), String>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// `stop` said so: the same round goes on at the next `run`
    Stopped,
    /// the candidate is the version in use now
    Accepted(u32),
    /// the network is what it was: why
    Rejected(String),
}

/// A phrase and its text.
/// A phrase, its text and the places of the text known to be said.
type Phrase = (PathBuf, String, Vec<Range<usize>>);

pub struct Round {
    cfg: Cfg,
    seed: u64,
    /// my phrases with a word known to be said that it learns from, each with its text as it was said
    train: Vec<Phrase>,
    /// those it never learns from
    check: Vec<Phrase>,
    before: Vec<(usize, usize)>,
    after: Vec<(usize, usize)>,
    /// whether the teaching of this round has started: from then on the pupil is not the version in use
    started: bool,
    steps: usize,
    losses: Vec<f64>,
}

impl Round {
    /// A round over the newest `collect.window_phrases` of the phrases with a word known to be said.
    pub fn new(store: &Store, cfg: &Cfg, seed: u64) -> Self {
        let mut items = store.items();
        items.sort_by(|a, b| a.wav.cmp(&b.wav));
        let known: Vec<Phrase> = items.iter().map(|i| (i.wav.clone(), store.said(&i.wav))).filter(|(_, (_, known))| !known.is_empty()).map(|(wav, (text, known))| (wav, text, known)).collect();
        let from = known.len().saturating_sub(cfg.collect.window_phrases);
        let (mut train, mut check) = (Vec::new(), Vec::new());
        for (wav, text, said) in known.into_iter().skip(from) {
            let Ok(name) = wav.with_extension("").strip_prefix(store.dir()).map(|p| p.to_string_lossy().replace('\\', "/")) else { continue };
            if text.trim().is_empty() {
                continue;
            }
            match part(&name, cfg.accept.check_share) {
                Part::Check => check.push((wav, text, said)),
                Part::Train => train.push((wav, text, said)),
            }
        }
        Round { cfg: cfg.clone(), seed, train, check, before: Default::default(), after: Default::default(), started: false, steps: 0, losses: Vec::new() }
    }

    /// The steps done so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Goes on with the round until it ends or `stop` says so.
    pub fn run(&mut self, pupil: &mut dyn Pupil, versions: &Versions, stop: &dyn Fn() -> bool) -> Result<Outcome, String> {
        let drop = |pupil: &mut dyn Pupil, why: String| pupil.reset().map(|()| Outcome::Rejected(why));
        let train = self.train.clone();
        if train.is_empty() {
            return drop(pupil, "no phrase has a word known to be said".into());
        }
        fn read_all(pupil: &mut dyn Pupil, set: &[Phrase], into: &mut Vec<(usize, usize)>, stop: &dyn Fn() -> bool) -> Result<bool, String> {
            while into.len() < set.len() {
                if stop() {
                    return Ok(false);
                }
                let (wav, text, _) = &set[into.len()];
                into.push(errors(text, &pupil.read(wav)?));
            }
            Ok(true)
        }
        if !read_all(pupil, &self.check, &mut self.before, stop)? {
            return Ok(Outcome::Stopped);
        }
        if !self.started {
            pupil.anew()?;
            self.started = true;
        }
        while self.steps < self.cfg.train.epochs_per_round as usize * train.len() {
            if stop() {
                return Ok(Outcome::Stopped);
            }
            let (wav, text, known) = &train[self.steps % train.len()];
            let Some(loss) = pupil.step(wav, text, known, stop)? else { return Ok(Outcome::Stopped) };
            self.losses.push(loss);
            self.steps += 1;
        }
        if !read_all(pupil, &self.check, &mut self.after, stop)? {
            return Ok(Outcome::Stopped);
        }
        match verdict((&self.before, &self.after), &self.cfg.accept, self.seed) {
            Verdict::Reject(why) => drop(pupil, why),
            Verdict::Accept => {
                let io = |e: std::io::Error| e.to_string();
                let n = versions.candidate().map_err(io)?;
                pupil.save(&versions.folder(n))?;
                let note = serde_json::json!({
                    "train_phrases": train.len(), "check_phrases": self.check.len(), "steps": self.steps,
                    "check_before": rate(&self.before), "check_after": rate(&self.after),
                    "loss_first": self.losses.first(), "loss_last": self.losses.last(),
                });
                versions.accept(n, &note, self.cfg.accept.versions_kept).map_err(io)?;
                Ok(Outcome::Accepted(n))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::cell::Cell;
    use std::collections::HashMap;

    fn cfg() -> Cfg {
        Cfg::whole(&json!({
            "enabled": true,
            "collect": {"keep_days": 30, "disk_share": 0.01, "window_phrases": 500, "speaker_only": true},
            "train": {"target": "whisper", "blocks": 2, "rank": 8, "lr": 1e-4, "epochs_per_round": 2, "new_share_to_start": 0.1, "on_battery": false},
            "accept": {"confidence": 0.95, "resamples": 200, "check_share": 0.5, "versions_kept": 3}
        }))
        .unwrap()
    }

    /// Reads a phrase as it was heard until it has made `enough` steps, then as it was said; with `harm` it then
    /// reads the phrases of the check worse than before.
    struct Fake {
        heard: HashMap<PathBuf, String>,
        said: HashMap<PathBuf, String>,
        steps: Vec<PathBuf>,
        enough: usize,
        harm: bool,
        check: Vec<PathBuf>,
        resets: usize,
        /// how many times it was put back to the network nobody taught, and what it had read by then
        anew: usize,
        read_before_anew: usize,
        reads: usize,
    }

    impl Pupil for Fake {
        fn read(&mut self, wav: &Path) -> Result<String, String> {
            self.reads += 1;
            let learned = self.steps.len() >= self.enough;
            if learned && self.harm && self.check.iter().any(|c| c == wav) {
                return Ok("nothing of it".into());
            }
            Ok(if learned { self.said[wav].clone() } else { self.heard[wav].clone() })
        }
        fn step(&mut self, wav: &Path, text: &str, known: &[Range<usize>], stop: &dyn Fn() -> bool) -> Result<Option<f64>, String> {
            if stop() {
                return Ok(None);
            }
            assert_eq!(self.anew, 1, "every version is taught from the network nobody taught, once a round");
            let words: Vec<&str> = known.iter().map(|r| &text[r.clone()]).collect();
            assert!(matches!(words[..], [w] if w.starts_with("right")), "it is taught the word known to be said, the rest is around it: {words:?}");
            assert_eq!(text, self.said[wav], "it is taught the phrase as it was said");
            self.steps.push(wav.to_path_buf());
            Ok(Some(1.0 / self.steps.len() as f64))
        }
        fn save(&mut self, dir: &Path) -> Result<(), String> {
            std::fs::write(dir.join("adapter"), b"learned").map_err(|e| e.to_string())
        }
        fn anew(&mut self) -> Result<(), String> {
            self.anew += 1;
            self.read_before_anew = self.reads;
            Ok(())
        }
        fn reset(&mut self) -> Result<(), String> {
            self.steps.clear();
            self.resets += 1;
            Ok(())
        }
    }

    /// Sixty phrases of ten words in the store, in each one word heard wrong and marked, and forty phrases nobody
    /// marked; a pupil over them.
    fn world(dir: &Path, harm: bool) -> (Store, Fake, Versions) {
        let store = Store::new(dir.join("learning"));
        let (mut heard, mut said) = (HashMap::new(), HashMap::new());
        for i in 0..60 {
            let text = format!("one two three four five six seven eight nine wrong{i}");
            let wav = store.keep("2026-12-20", &format!("10-{:02}-{:02}", i / 60, i % 60), 16000, &[0.0; 16], &text).unwrap();
            assert_eq!(store.mark(&format!("wrong{i}"), &format!("right{i}")).unwrap(), Some(wav.clone()));
            heard.insert(wav.clone(), text);
            said.insert(wav, format!("one two three four five six seven eight nine right{i}"));
        }
        for i in 0..40 {
            let text = format!("nobody marked a word of phrase {i}");
            let wav = store.keep("2026-12-20", &format!("11-00-{i:02}"), 16000, &[0.0; 16], &text).unwrap();
            heard.insert(wav.clone(), text.clone());
            said.insert(wav, text);
        }
        let check = Round::new(&store, &cfg(), 1).check.into_iter().map(|p| p.0).collect();
        let fake = Fake { heard, said, steps: vec![], enough: 10, harm, check, resets: 0, anew: 0, read_before_anew: 0, reads: 0 };
        (store, fake, Versions::new(dir.join("versions")))
    }

    #[test]
    fn only_a_phrase_with_a_word_known_to_be_said_is_learned_from_or_checked() {
        let dir = tempfile::tempdir().unwrap();
        let (store, mut pupil, versions) = world(dir.path(), false);
        let mut round = Round::new(&store, &cfg(), 1);
        assert_eq!(round.train.len() + round.check.len(), 60);
        assert!(!round.check.is_empty() && !round.train.is_empty());
        assert_eq!(round.run(&mut pupil, &versions, &|| false), Ok(Outcome::Accepted(1)));
        assert!(pupil.steps.iter().all(|s| s.to_string_lossy().contains("10-0")), "a phrase nobody marked is not learned from");
    }

    #[test]
    fn a_round_that_makes_the_check_better_is_accepted_and_only_then_written() {
        let dir = tempfile::tempdir().unwrap();
        let (store, mut pupil, versions) = world(dir.path(), false);
        let mut round = Round::new(&store, &cfg(), 1);
        assert_eq!(round.run(&mut pupil, &versions, &|| false), Ok(Outcome::Accepted(1)));
        assert_eq!(versions.current(), 1);
        assert_eq!(std::fs::read(versions.folder(1).join("adapter")).unwrap(), b"learned");
        // it learned from the phrases of its part only, each as many times as there are epochs
        let check: Vec<&PathBuf> = round.check.iter().map(|p| &p.0).collect();
        assert!(pupil.steps.iter().all(|s| !check.contains(&s)), "a phrase of the check is never learned from");
        assert_eq!(pupil.steps.len(), 2 * (60 - check.len()));
        let note: serde_json::Value = serde_json::from_slice(&std::fs::read(versions.folder(1).join("accepted.json")).unwrap()).unwrap();
        assert_eq!((note["train_phrases"].as_u64(), note["check_phrases"].as_u64()), (Some(60 - check.len() as u64), Some(check.len() as u64)));
        assert!(note["check_before"].as_f64() > note["check_after"].as_f64());
    }

    #[test]
    fn a_round_stopped_goes_on_from_where_it_was_and_writes_nothing_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let (store, mut pupil, versions) = world(dir.path(), false);
        let mut round = Round::new(&store, &cfg(), 1);
        let asked = Cell::new(0);
        let mut stops = 0;
        let outcome = loop {
            asked.set(0);
            // each time it is let go a little further, and then stopped
            match round.run(&mut pupil, &versions, &|| { asked.set(asked.get() + 1); asked.get() > 7 }).unwrap() {
                Outcome::Stopped => {
                    stops += 1;
                    assert!(!dir.path().join("versions").exists(), "nothing of a round that is not over is on the disk");
                }
                done => break done,
            }
        };
        assert!(stops > 10, "{stops}");
        assert_eq!(outcome, Outcome::Accepted(1));
        assert_eq!(pupil.steps.len(), 2 * (60 - round.check.len()), "no step was made twice or missed");
        // what the check is before is read by the version in use, and only then does the teaching start anew
        assert_eq!((pupil.anew, pupil.read_before_anew), (1, round.check.len()));
        assert_eq!(pupil.resets, 0);
    }

    #[test]
    fn a_round_that_makes_the_check_worse_is_rejected_and_the_network_is_what_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let (store, mut pupil, versions) = world(dir.path(), true);
        let mut round = Round::new(&store, &cfg(), 1);
        let Outcome::Rejected(why) = round.run(&mut pupil, &versions, &|| false).unwrap() else { panic!("accepted") };
        assert!(why.contains("check"), "{why}");
        assert_eq!((versions.current(), pupil.resets, pupil.steps.len()), (0, 1, 0));
        assert!(versions.kept().is_empty());
    }

    #[test]
    fn with_no_word_marked_there_is_nothing_to_learn() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path().join("learning"));
        store.keep("2026-12-20", "10-00-00", 16000, &[0.0; 16], "nobody marked a word").unwrap();
        let mut pupil = Fake { heard: HashMap::new(), said: HashMap::new(), steps: vec![], enough: 1, harm: false, check: vec![], resets: 0, anew: 0, read_before_anew: 0, reads: 0 };
        let mut round = Round::new(&store, &cfg(), 1);
        assert!(matches!(round.run(&mut pupil, &Versions::new(dir.path().join("versions")), &|| false), Ok(Outcome::Rejected(_))));
        assert!(pupil.steps.is_empty());
    }
}
