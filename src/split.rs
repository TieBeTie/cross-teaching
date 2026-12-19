//! Which phrases a network learns from and which it is checked on. A phrase is given its part once, by its name, and
//! keeps it for ever: a phrase that was learnt from never becomes a check, so the check cannot flatter the network.
//! New phrases keep coming into both parts, so the check follows the person's speech as it changes.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Train,
    Check,
}

/// The part of the phrase called `name` when `check_share` of the phrases are for the check.
pub fn part(name: &str, check_share: f64) -> Part {
    // FNV-1a of the name, then a mix of its bits: a number in [0, 1) that is the phrase's own for ever
    let mut h = 0xcbf29ce484222325u64;
    for b in name.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    let u = (h >> 11) as f64 / (1u64 << 53) as f64;
    if u < check_share { Part::Check } else { Part::Train }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Vec<String> {
        (0..2000).map(|i| format!("2026-12-{:02}/10-{:02}-{:02}", 1 + i % 28, i / 60 % 60, i % 60)).collect()
    }

    #[test]
    fn a_phrase_keeps_its_part_and_the_share_is_kept_on_many() {
        let check = names().iter().filter(|n| part(n, 0.2) == Part::Check).count();
        assert!((340..=460).contains(&check), "{check} of 2000 at 0.2");
        for n in names().iter().take(50) {
            assert_eq!(part(n, 0.2), part(n, 0.2));
        }
        assert!(names().iter().all(|n| part(n, 0.0) == Part::Train));
        assert!(names().iter().all(|n| part(n, 1.0) == Part::Check));
    }

    #[test]
    fn a_larger_share_only_adds_to_the_check() {
        for n in names() {
            if part(&n, 0.2) == Part::Check {
                assert_eq!(part(&n, 0.3), Part::Check, "{n} was a check and went back to the training");
            }
        }
    }

    #[test]
    fn the_phrases_of_one_day_are_in_both_parts() {
        let day: Vec<String> = names().into_iter().filter(|n| n.starts_with("2026-12-05/")).collect();
        let check = day.iter().filter(|n| part(n, 0.2) == Part::Check).count();
        assert!(check > 0 && check < day.len(), "{check} of {}", day.len());
    }
}
