//! Whether a candidate of a network takes the place of the current one: by errors counted on the person's phrases
//! the candidate did not learn from, it must be better beyond chance.
use crate::cfg::Accept;
use crate::wer::rate;

/// The errors of one network on one set: (errors, words of the truth) a phrase, the same phrases in the same order
/// for the current network and for the candidate.
pub type Counts = [(usize, usize)];

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Accept,
    /// the candidate is dropped and the current network stays: why
    Reject(String),
}

/// The upper bound of the interval of (rate of the candidate - rate of the current) at `confidence`, by a paired
/// bootstrap over the phrases with `resamples` draws from `seed`.
pub fn upper_bound(current: &Counts, candidate: &Counts, confidence: f64, resamples: u32, seed: u64) -> f64 {
    let n = current.len().min(candidate.len());
    if n == 0 {
        return f64::INFINITY;
    }
    // splitmix64: the same seed, the same draws
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let mut diffs: Vec<f64> = (0..resamples)
        .map(|_| {
            let (mut cur, mut cand, mut words) = (0usize, 0usize, 0usize);
            for _ in 0..n {
                let i = (next() % n as u64) as usize;
                cur += current[i].0;
                cand += candidate[i].0;
                words += current[i].1;
            }
            if words == 0 { 0.0 } else { (cand as f64 - cur as f64) / words as f64 }
        })
        .collect();
    diffs.sort_by(f64::total_cmp);
    let at = ((confidence * diffs.len() as f64).ceil() as usize).clamp(1, diffs.len()) - 1;
    diffs[at]
}

pub fn verdict(check: (&Counts, &Counts), cfg: &Accept, seed: u64) -> Verdict {
    let (current, candidate) = check;
    if current.is_empty() || current.len() != candidate.len() {
        return Verdict::Reject(format!("the check set is empty or its two runs differ in length: {} and {}", current.len(), candidate.len()));
    }
    let bound = upper_bound(check.0, check.1, cfg.confidence, cfg.resamples, seed);
    if bound >= 0.0 {
        return Verdict::Reject(format!("on the check the gain is within chance: {:.4} to {:.4}, the bound of the difference is {bound:+.4}", rate(check.0), rate(check.1)));
    }
    Verdict::Accept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Accept {
        Accept { confidence: 0.95, resamples: 1000, check_share: 0.2, versions_kept: 3 }
    }

    /// `n` phrases of ten words, every `bad`-th with `e` errors
    fn set(n: usize, bad: usize, e: usize) -> Vec<(usize, usize)> {
        (0..n).map(|i| (if i % bad == 0 { e } else { 0 }, 10)).collect()
    }

    #[test]
    fn a_candidate_clearly_better_on_my_speech_is_accepted() {
        let (current, candidate) = (set(200, 2, 3), set(200, 4, 3));
        assert!(upper_bound(&current, &candidate, 0.95, 1000, 1) < 0.0);
        assert_eq!(verdict((&current, &candidate), &cfg(), 1), Verdict::Accept);
    }

    #[test]
    fn a_gain_within_chance_is_not_a_gain() {
        // one phrase of two hundred is better: the interval of the difference holds zero
        let current = set(200, 2, 3);
        let mut candidate = current.clone();
        candidate[0].0 = 0;
        assert!(upper_bound(&current, &candidate, 0.95, 1000, 1) >= 0.0);
        let Verdict::Reject(why) = verdict((&current, &candidate), &cfg(), 1) else { panic!() };
        assert!(why.contains("check"), "{why}");
        // the same network is never accepted over itself
        assert!(matches!(verdict((&current, &current), &cfg(), 1), Verdict::Reject(_)));
    }

    #[test]
    fn sets_that_do_not_match_or_are_empty_reject() {
        assert!(matches!(verdict((&set(10, 2, 1), &set(9, 2, 1)), &cfg(), 1), Verdict::Reject(_)));
        assert!(matches!(verdict((&[], &[]), &cfg(), 1), Verdict::Reject(_)));
    }

    #[test]
    fn the_same_seed_gives_the_same_bound() {
        let (a, b) = (set(100, 3, 2), set(100, 4, 2));
        assert_eq!(upper_bound(&a, &b, 0.95, 500, 7), upper_bound(&a, &b, 0.95, 500, 7));
    }
}
