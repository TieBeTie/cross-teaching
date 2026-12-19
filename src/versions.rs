//! The versions of what a network has learnt: <dir>/<n>/ holds the files of version n (an adapter, a print of a voice,
//! anything), <dir>/current names the version in use. A candidate is a version not yet in use: accepted, it becomes
//! the current one; rejected, it is removed. The base network is version 0 and has no folder: with no `current` the
//! network runs as it was released. Going back is naming an older version: nothing is trained to undo a step.
use std::path::PathBuf;

pub struct Versions {
    dir: PathBuf,
}

impl Versions {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Versions { dir: dir.into() }
    }

    /// The version in use: 0 is the base network.
    pub fn current(&self) -> u32 {
        self.number("current")
    }

    /// The folder of a version above 0.
    pub fn folder(&self, n: u32) -> PathBuf {
        self.dir.join(n.to_string())
    }

    /// The accepted versions kept, oldest first (0 is not listed).
    pub fn kept(&self) -> Vec<u32> {
        let mut kept: Vec<u32> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().to_string_lossy().parse().ok())
            .filter(|&n| self.folder(n).join("accepted.json").is_file())
            .collect();
        kept.sort_unstable();
        kept
    }

    /// A new folder for a candidate, numbered after every version there ever was here.
    pub fn candidate(&self) -> std::io::Result<u32> {
        let n = self.number("last") + 1;
        std::fs::create_dir_all(self.folder(n))?;
        self.write("last", n)?;
        Ok(n)
    }

    /// The candidate becomes the current version with `note` beside it (its scores), and of the older accepted versions
    /// only the last `keep` stay.
    pub fn accept(&self, n: u32, note: &serde_json::Value, keep: usize) -> std::io::Result<()> {
        std::fs::write(self.folder(n).join("accepted.json"), note.to_string())?;
        self.write("current", n)?;
        let kept = self.kept();
        for old in kept.iter().take(kept.len().saturating_sub(keep.max(1))) {
            std::fs::remove_dir_all(self.folder(*old))?;
        }
        Ok(())
    }

    /// The candidate is removed. The current version is not a candidate and is refused.
    pub fn reject(&self, n: u32) -> std::io::Result<()> {
        if n == 0 || n == self.current() {
            return Err(std::io::Error::other(format!("version {n} is in use, not a candidate")));
        }
        std::fs::remove_dir_all(self.folder(n))
    }

    /// The version before the current one becomes current (0 when none is kept) and the one left is removed.
    /// Returns the version now in use.
    pub fn back(&self) -> std::io::Result<u32> {
        let now = self.current();
        if now == 0 {
            return Ok(0);
        }
        let before = self.kept().into_iter().filter(|&n| n < now).max().unwrap_or(0);
        if before == 0 {
            std::fs::remove_file(self.dir.join("current"))?;
        } else {
            self.write("current", before)?;
        }
        std::fs::remove_dir_all(self.folder(now))?;
        Ok(before)
    }

    fn number(&self, file: &str) -> u32 {
        std::fs::read_to_string(self.dir.join(file)).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
    }

    /// Written beside and renamed over: a stop in the middle leaves the old number, never half of a new one.
    fn write(&self, file: &str, n: u32) -> std::io::Result<()> {
        let tmp = self.dir.join(format!("{file}.tmp"));
        std::fs::write(&tmp, n.to_string())?;
        std::fs::rename(tmp, self.dir.join(file))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn with_nothing_learnt_the_base_network_is_in_use() {
        let d = tempfile::tempdir().unwrap();
        let v = Versions::new(d.path().join("parakeet"));
        assert_eq!(v.current(), 0);
        assert!(v.kept().is_empty());
        assert_eq!(v.back().unwrap(), 0);
    }

    #[test]
    fn a_candidate_is_not_in_use_until_accepted_and_leaves_no_trace_when_rejected() {
        let d = tempfile::tempdir().unwrap();
        let v = Versions::new(d.path());
        let a = v.candidate().unwrap();
        assert_eq!(a, 1);
        std::fs::write(v.folder(a).join("adapter.bin"), b"a").unwrap();
        assert_eq!(v.current(), 0, "written, not in use");
        v.reject(a).unwrap();
        assert!(!v.folder(a).exists());
        let b = v.candidate().unwrap();
        assert_eq!(b, 2, "a number is never given twice: a file of version 1 somewhere is never taken for another");
        v.accept(b, &json!({"check": 0.21}), 3).unwrap();
        assert_eq!(v.current(), 2);
        assert_eq!(v.kept(), [2]);
        assert!(v.reject(b).is_err(), "the version in use is not a candidate");
        let note: serde_json::Value = serde_json::from_slice(&std::fs::read(v.folder(b).join("accepted.json")).unwrap()).unwrap();
        assert_eq!(note, json!({"check": 0.21}));
    }

    #[test]
    fn old_versions_are_forgotten_and_a_step_back_is_naming_the_one_before() {
        let d = tempfile::tempdir().unwrap();
        let v = Versions::new(d.path());
        for _ in 0..4 {
            let n = v.candidate().unwrap();
            v.accept(n, &json!({}), 3).unwrap();
        }
        assert_eq!(v.kept(), [2, 3, 4], "three are kept, the first is forgotten");
        assert!(!v.folder(1).exists());
        assert_eq!(v.back().unwrap(), 3);
        assert_eq!((v.current(), v.kept()), (3, vec![2, 3]));
        assert!(!v.folder(4).exists(), "the step that went wrong is gone");
        assert_eq!(v.back().unwrap(), 2);
        assert_eq!(v.back().unwrap(), 0, "nothing older is kept: the base network");
        assert!(v.kept().is_empty());
        assert_eq!(v.candidate().unwrap(), 5);
    }

    #[test]
    fn a_candidate_left_by_a_stopped_round_does_not_count_as_kept() {
        let d = tempfile::tempdir().unwrap();
        let v = Versions::new(d.path());
        let a = v.candidate().unwrap();
        v.accept(a, &json!({}), 3).unwrap();
        let b = v.candidate().unwrap();
        assert_eq!(v.kept(), [1], "version {b} was never accepted");
        assert_eq!(v.current(), 1);
    }
}
