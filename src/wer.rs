//! The errors of a text against the true one, counted in words.

/// The words of a text as they are compared: lower case, the letters and digits only, `ё` as `е`.
pub fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// (errors, words of the truth): the least substitutions, insertions and deletions of words that turn `heard` into `truth`.
pub fn errors(truth: &str, heard: &str) -> (usize, usize) {
    let (t, h) = (words(truth), words(heard));
    // the distance of Levenshtein over words, one row at a time
    let mut row: Vec<usize> = (0..=h.len()).collect();
    for (i, tw) in t.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, hw) in h.iter().enumerate() {
            let change = diag + usize::from(tw != hw);
            diag = row[j + 1];
            row[j + 1] = change.min(row[j] + 1).min(diag + 1);
        }
    }
    (row[h.len()], t.len())
}

/// Errors over words of the truth, over all phrases (0 when the truth has no words).
pub fn rate(counts: &[(usize, usize)]) -> f64 {
    let (e, w) = counts.iter().fold((0, 0), |(e, w), c| (e + c.0, w + c.1));
    if w == 0 { 0.0 } else { e as f64 / w as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_case_the_marks_and_yo_are_not_errors() {
        assert_eq!(words("Привет, мир! Ещё  раз: RoPE-3D."), ["привет", "мир", "еще", "раз", "rope", "3d"]);
        assert_eq!(errors("Ещё раз, привет.", "еще раз привет"), (0, 3));
    }

    #[test]
    fn a_word_changed_missed_or_added_is_one_error() {
        assert_eq!(errors("включи запись экрана", "включи запись крана"), (1, 3));
        assert_eq!(errors("включи запись экрана", "включи экрана"), (1, 3));
        assert_eq!(errors("включи запись", "ну включи запись"), (1, 2));
        assert_eq!(errors("a b c d", "b c d e"), (2, 4));
        assert_eq!(errors("", "субтитры делал кто"), (3, 0), "words heard in silence are errors with no word of truth");
        assert_eq!(errors("привет", ""), (1, 1));
    }

    #[test]
    fn the_rate_is_over_all_the_words() {
        assert_eq!(rate(&[(1, 3), (0, 7)]), 0.1);
        assert_eq!(rate(&[]), 0.0);
        assert_eq!(rate(&[(2, 0)]), 0.0);
    }
}
