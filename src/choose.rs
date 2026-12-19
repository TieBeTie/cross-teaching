//! Which examples of one word are kept for the teaching: the ones most unlike each other (farthest-first k-center
//! over the vectors of the phrases, as arXiv 2610.32997 chooses a small set to fine-tune Whisper on).

/// The indices of at most `most` of the vectors, the last one first (the newest phrase), then each time the one whose
/// nearest chosen neighbour is the farthest by the cosine. Among equals the later one. In rising order.
pub fn unlike(vectors: &[Vec<f32>], most: usize) -> Vec<usize> {
    let unit: Vec<Vec<f32>> = vectors
        .iter()
        .map(|v| {
            let long = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| if long > 0.0 { x / long } else { 0.0 }).collect()
        })
        .collect();
    let mut chosen = Vec::new();
    // how far each is from the nearest of the chosen; nothing is chosen yet, so all are equally far
    let mut far = vec![f32::INFINITY; unit.len()];
    while chosen.len() < most.min(unit.len()) {
        let Some(next) = (0..unit.len()).filter(|i| !chosen.contains(i)).max_by(|&a, &b| far[a].total_cmp(&far[b]).then(a.cmp(&b))) else { break };
        chosen.push(next);
        for (f, v) in far.iter_mut().zip(&unit) {
            *f = f.min(1.0 - v.iter().zip(&unit[next]).map(|(a, b)| a * b).sum::<f32>());
        }
    }
    chosen.sort_unstable();
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chosen_are_the_most_unlike_each_other() {
        let v = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![2.0, 0.1], vec![-1.0, 0.0], vec![3.0, 0.0]];
        // the newest points along x, the opposite of it is the farthest, then the one across
        assert_eq!(unlike(&v, 1), [4]);
        assert_eq!(unlike(&v, 2), [3, 4]);
        assert_eq!(unlike(&v, 3), [1, 3, 4]);
        assert_eq!(unlike(&v, 9), [0, 1, 2, 3, 4], "fewer than asked for: all of them");
        assert!(unlike(&[], 3).is_empty());
    }

    #[test]
    fn the_length_of_a_vector_does_not_matter_and_among_equals_the_newer_stays() {
        let v = vec![vec![5.0, 0.0], vec![1.0, 0.0], vec![0.1, 0.0]];
        assert_eq!(unlike(&v, 2), [1, 2]);
        // a vector of zeros has no direction: it is like nothing, and nothing breaks
        assert_eq!(unlike(&[vec![0.0, 0.0], vec![1.0, 0.0]], 1), [1]);
    }
}
