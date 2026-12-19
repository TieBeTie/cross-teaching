//! A network that understands teaches a network that perceives (README.md, docs/algorithm.md). This crate knows
//! nothing of the application: the config node, the store of phrases with their marks, the round of training,
//! the acceptance and the versions.
pub mod cfg;
pub mod choose;
pub mod store;
pub mod review;
pub mod round;
pub mod accept;
pub mod split;
pub mod versions;
pub mod wer;
