//! config.json `stt_learning`. A node that is on carries every key: nothing is filled in by the code.
use serde::Deserialize;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cfg {
    pub enabled: bool,
    pub collect: Collect,
    pub train: Train,
    pub accept: Accept,
}

/// What is kept of my phrases and for how long.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Collect {
    /// days a phrase lives; one with a mark lives while there is room
    pub keep_days: u32,
    /// the share of the disk the phrases may take: the oldest leave first
    pub disk_share: f64,
    /// phrases one round of training sees (the newest)
    pub window_phrases: usize,
    /// only phrases that passed the check of my voice are kept
    pub speaker_only: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Train {
    pub target: String,
    /// the top blocks of the encoder that carry the adapter
    pub blocks: usize,
    pub rank: usize,
    /// the correction of the weights is `alpha / rank` times B·A
    pub alpha: f64,
    pub lr: f64,
    /// of AdamW
    pub weight_decay: f64,
    /// tokens the network may read in one phrase: a reading that goes round in a circle ends there
    pub read_tokens_max: usize,
    pub epochs_per_round: u32,
    /// a round begins when the new phrases are this share of the window
    pub new_share_to_start: f64,
    /// whether a round may run on the battery
    pub on_battery: bool,
    /// phrases of one word a version is taught on at most: of more, the most unlike each other
    pub phrases_per_word: usize,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Accept {
    /// the level of the interval of the paired difference of WER
    pub confidence: f64,
    pub resamples: u32,
    /// the share of my phrases the network is checked on and never learns from
    pub check_share: f64,
    /// accepted versions kept to step back to
    pub versions_kept: usize,
}

impl Cfg {
    /// The node of the config: None while it is absent or off (then nothing else of it is read), an error when it is
    /// on and a key is missing, unknown or out of its range.
    pub fn parse(node: &serde_json::Value) -> Result<Option<Cfg>, String> {
        if node.is_null() || node["enabled"] == false {
            return Ok(None);
        }
        Self::whole(node).map(Some)
    }

    /// The node read whole, on or off: what a switch needs to know before it turns the learning on.
    pub fn whole(node: &serde_json::Value) -> Result<Cfg, String> {
        let cfg: Cfg = serde_json::from_value(node.clone()).map_err(|e| format!("stt_learning: {e}"))?;
        let bad = |key: &str, must: &str| Err(format!("stt_learning.{key} must be {must}"));
        let share = |x: f64| x > 0.0 && x < 1.0;
        let (c, t, a) = (&cfg.collect, &cfg.train, &cfg.accept);
        const NETS: [&str; 2] = ["parakeet", "whisper"];
        if c.keep_days == 0 {
            return bad("collect.keep_days", "at least 1");
        }
        if !share(c.disk_share) {
            return bad("collect.disk_share", "between 0 and 1");
        }
        if c.window_phrases == 0 {
            return bad("collect.window_phrases", "at least 1");
        }
        if !NETS.contains(&t.target.as_str()) {
            return bad("train.target", "parakeet or whisper");
        }
        if t.blocks == 0 {
            return bad("train.blocks", "at least 1");
        }
        if t.rank == 0 {
            return bad("train.rank", "at least 1");
        }
        if !(t.lr.is_finite() && t.lr > 0.0) {
            return bad("train.lr", "above 0");
        }
        if !(t.alpha.is_finite() && t.alpha > 0.0) {
            return bad("train.alpha", "above 0");
        }
        if !(t.weight_decay.is_finite() && t.weight_decay >= 0.0) {
            return bad("train.weight_decay", "at least 0");
        }
        if t.read_tokens_max == 0 {
            return bad("train.read_tokens_max", "at least 1");
        }
        if t.epochs_per_round == 0 {
            return bad("train.epochs_per_round", "at least 1");
        }
        if !(t.new_share_to_start > 0.0 && t.new_share_to_start <= 1.0) {
            return bad("train.new_share_to_start", "in (0, 1]");
        }
        if t.phrases_per_word == 0 {
            return bad("train.phrases_per_word", "at least 1");
        }
        if !share(a.confidence) {
            return bad("accept.confidence", "between 0 and 1");
        }
        if a.resamples == 0 {
            return bad("accept.resamples", "at least 1");
        }
        if !share(a.check_share) {
            return bad("accept.check_share", "between 0 and 1");
        }
        if a.versions_kept == 0 {
            return bad("accept.versions_kept", "at least 1");
        }
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn full() -> serde_json::Value {
        json!({
            "enabled": true,
            "collect": {"keep_days": 30, "disk_share": 0.01, "window_phrases": 500, "speaker_only": true},
            "train": {"target": "whisper", "blocks": 2, "rank": 8, "alpha": 16.0, "lr": 1e-4, "weight_decay": 0.01, "read_tokens_max": 200, "epochs_per_round": 2, "new_share_to_start": 0.1, "on_battery": false, "phrases_per_word": 10},
            "accept": {"confidence": 0.95, "resamples": 1000, "check_share": 0.2, "versions_kept": 3}
        })
    }

    #[test]
    fn a_node_that_is_off_or_absent_is_not_read_further() {
        assert_eq!(Cfg::parse(&serde_json::Value::Null), Ok(None));
        assert_eq!(Cfg::parse(&json!({"enabled": false})), Ok(None));
        assert_eq!(Cfg::parse(&json!({"enabled": false, "collect": "nonsense"})), Ok(None));
    }

    #[test]
    fn a_node_that_is_on_carries_every_key() {
        let cfg = Cfg::parse(&full()).unwrap().unwrap();
        assert_eq!(cfg.collect.keep_days, 30);
        for (group, key) in [("collect", "keep_days"), ("train", "rank"), ("train", "alpha"), ("train", "weight_decay"), ("train", "read_tokens_max"), ("train", "on_battery"), ("train", "phrases_per_word"), ("accept", "resamples")] {
            let mut node = full();
            node[group].as_object_mut().unwrap().remove(key);
            let refused = Cfg::parse(&node).unwrap_err();
            assert!(refused.contains("stt_learning") && refused.contains(key), "{refused}");
        }
        let mut node = full();
        node.as_object_mut().unwrap().remove("accept");
        assert!(Cfg::parse(&node).unwrap_err().contains("accept"));
        let mut node = full();
        node["collect"]["keep_forever"] = true.into();
        assert!(Cfg::parse(&node).unwrap_err().contains("keep_forever"), "an unknown key is a mistake, not a default");
        // the network is judged on my own phrases alone
        let mut node = full();
        node["accept"]["general_rise_max"] = json!(0.02);
        assert!(Cfg::parse(&node).unwrap_err().contains("general_rise_max"));
        // what was said is the word of the model that understood the talk, not the agreement of two recognisers
        let mut node = full();
        node["labels"] = json!({"teacher": "parakeet", "agree_min": 0.9});
        assert!(Cfg::parse(&node).unwrap_err().contains("labels"));
        // when to learn is one rule (silence and free memory), not numbers of the config
        let mut node = full();
        node["idle"] = json!({"use_chance_max": 0.05});
        assert!(Cfg::parse(&node).unwrap_err().contains("idle"));
    }

    #[test]
    fn a_node_that_is_off_can_still_be_read_whole_for_its_switch() {
        let mut node = full();
        node["enabled"] = false.into();
        assert_eq!(Cfg::parse(&node), Ok(None));
        assert_eq!(Cfg::whole(&node).unwrap().collect.keep_days, 30);
        assert!(Cfg::whole(&json!({"enabled": false})).is_err());
    }

    #[test]
    fn a_value_out_of_its_range_is_named() {
        for (group, key, bad) in [
            ("collect", "keep_days", json!(0)),
            ("collect", "disk_share", json!(1.5)),
            ("collect", "window_phrases", json!(0)),
            ("train", "target", json!("nobody")),
            ("train", "rank", json!(0)),
            ("train", "lr", json!(0.0)),
            ("train", "alpha", json!(0.0)),
            ("train", "weight_decay", json!(-0.1)),
            ("train", "read_tokens_max", json!(0)),
            ("train", "phrases_per_word", json!(0)),
            ("train", "new_share_to_start", json!(0.0)),
            ("accept", "confidence", json!(1.0)),
            ("accept", "resamples", json!(0)),
            ("accept", "check_share", json!(1.0)),
            ("accept", "versions_kept", json!(0)),
        ] {
            let mut node = full();
            node[group][key] = bad;
            let refused = Cfg::parse(&node).unwrap_err();
            assert!(refused.contains(&format!("stt_learning.{group}.{key}")), "{refused}");
        }
    }
}
