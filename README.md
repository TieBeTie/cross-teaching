# cross-teaching

Can a network that only **hears** learn its person's voice from a network that **understands** the talk, with **no labels** from the person and **no drift**?

Not measured yet. What is here is the mechanism: who says what was said, what a step teaches, and when a new version may replace the old one.

```math
\underbrace{x}_{\text{sound}}\ \overset{\mathrm{Hear}}{\longrightarrow}\ \underbrace{h}_{\text{heard}}\ \overset{\mathrm{Understand}}{\longrightarrow}\ \underbrace{\mu=(a\mapsto b)}_{\text{mark: heard }a,\ \text{said }b}\ \overset{\mathrm{Teach}}{\longrightarrow}\ \underbrace{\theta_{\rm new}}_{\text{candidate}}\ \overset{\mathrm{Check}}{\longrightarrow}\ \text{accept or drop}.
```

The steps are in [the algorithm](docs/algorithm.md).

## Goal

Make the perceiving network wrong less often on its person, and never worse than it was.

```math
\min_{\theta}\ \sum_{i\in C}e_i(\theta)
\quad\text{under}\quad
\overline{\Delta}(\theta,\theta_{\rm cur})\lt 0,\qquad
\text{truth comes only from outside the network}.
```

A network cannot learn anything new from its own answers, so every label here comes from **another kind of model**.

## Model

Consider one phrase of the person and what the perceiving network made of it.

```math
\underbrace{x}_{\text{sound}},\qquad
\underbrace{h=(h_1,\ldots,h_m)}_{\text{words heard}}.
```

Now consider the model that leads the talk. It reads $`h`$ in its context, and when it is **certain** that words were heard wrong, it marks them.

```math
\underbrace{\mu=(a\mapsto b)}_{\text{one mark, one or several words}},\qquad
\underbrace{s=h\,[a_1\mapsto b_1,\ldots,a_k\mapsto b_k]}_{\text{the text as it was said}},\qquad
\underbrace{K}_{\text{tokens of }b_1,\ldots,b_k}.
```

Only $`K`$ is known to be true. The other words of $`s`$ are what the network heard, and nobody vouches for them.

```math
\underbrace{D=\{(x,s,K):K\ne\varnothing\}}_{\text{phrases with a mark}},\qquad
\underbrace{D=T\sqcup C}_{\text{train and check, for ever}},\qquad
\underbrace{u(\mathrm{name})\lt q\Rightarrow C}_{\text{a hash of the name decides}}.
```

Now consider one step. It teaches the marked tokens alone, the rest only stand around them as input.

```math
\underbrace{w_t=[\,t\in K\,]}_{\text{weight of a token}},\qquad
\underbrace{L(\theta)=\frac{\sum_t w_t\,\bigl(-\log p_\theta(s_t\mid s_{\lt t},x)\bigr)}{\sum_t w_t}}_{\text{loss of a step}}.
```

Now consider two versions on the check, the one in use and the candidate.

```math
\underbrace{e_i(\theta)}_{\text{wrong words in phrase }i},\qquad
\underbrace{\Delta=\frac{\sum_{i\in C}e_i(\theta_{\rm new})-\sum_{i\in C}e_i(\theta_{\rm cur})}{\sum_{i\in C}n_i}}_{\text{change of the error rate}},\qquad
\underbrace{\overline{\Delta}}_{\text{upper bound, bootstrap over }C}.
```

## Rules

| Method / source | Context → computation | Idea |
| :--- | :--- | :--- |
| **Mark**<br>[store.rs](src/store.rs) | $`\displaystyle\begin{aligned}&\text{was: the network labels itself}\\&\text{now: }\mu=(a\mapsto b)\ \text{from the model of the talk}\end{aligned}`$ | Truth comes from **another modality**. A doubt is no mark. |
| **Weight**<br>[round.rs](src/round.rs) | $`\displaystyle w_t=[\,t\in K\,]`$ | Only the words known to be said are taught, not the phrase. |
| **Choose**<br>[choose.rs](src/choose.rs) | $`\displaystyle\mathrm{next}=\arg\max_{i}\ \min_{j\ \text{chosen}}\bigl(1-\cos(z_i,z_j)\bigr)`$ | Of many phrases of one word the **most unlike** each other are taught, as [Whispering Wisely](https://arxiv.org/abs/2610.32997) chooses small sets. |
| **Anew**<br>[round.rs](src/round.rs) | $`\displaystyle\theta^{(0)}=\theta_0,\ \text{not}\ \theta_{\rm cur}`$ | Every version starts from the network nobody taught, so one version's mistake is not the next one's start. |
| **Split**<br>[split.rs](src/split.rs) | $`\displaystyle u(\mathrm{name})\lt q\ \Rightarrow\ C`$ | A phrase is in the check for ever. The network never learns from it. |
| **Accept**<br>[accept.rs](src/accept.rs) | $`\displaystyle\overline{\Delta}\lt 0\ \Rightarrow\ \mathrm{accept}`$ | Better within chance is not better. Otherwise the network is what it was. |
| **Versions**<br>[versions.rs](src/versions.rs) | $`\displaystyle v_n,\ v_{n-1},\ v_{n-2}`$ | The last accepted versions are kept, and any of them can be put back. |
| **Stop**<br>[round.rs](src/round.rs) | $`\displaystyle\mathrm{stop}\ \Rightarrow\ (j,\theta^{(j)})\ \text{stay in memory}`$ | A round is stopped at any moment and goes on from the same step. Only an accepted version reaches the disk. |

## Others

| Method / source | Context → computation | Difference |
| :--- | :--- | :--- |
| [Self-training with a consistency filter](https://arxiv.org/abs/2401.12085) | Consider one speaker's unlabelled speech. The network labels it, a filter keeps the confident part, the network is trained on it. | The labels are the network's **own**. Here they come from a model of another kind. |
| [Continual self-training with an EMA teacher](https://arxiv.org/abs/2306.12015) | Consider a stream of speech. A slow copy of the network labels it for the fast one. | The teacher is a **copy** of the pupil. No rule says when a version may be used. |
| [STAR](https://arxiv.org/abs/2405.14161) | Consider Whisper and its pseudo-labels. Each token is weighted by confidence and attention. | The weight is the network's **own confidence**. Here a token is taught only when another model vouches for it. |

None of them was run here.

## Use

```rust
use cross_teaching::{cfg::Cfg, round::{Round, Pupil, Outcome}, store::Store, versions::Versions};

let store = Store::new(dir.join("phrases"));
store.keep("2026-12-20", "10-00-00", 16000, &samples, "open kandl")?;   // a phrase as it was heard
store.mark("kandl", "candle")?;                                         // the model of the talk: heard, said

let mut round = Round::new(&store, &cfg, seed);
match round.run(&mut pupil, &Versions::new(dir.join("versions")), &|| person_speaks())? {
    Outcome::Stopped => {}            // call run again later: it goes on from the same step
    Outcome::Accepted(n) => {}        // version n is on the disk and in use
    Outcome::Rejected(why) => {}      // the network is what it was
}
```

The network is anything with these actions.

```rust
pub trait Pupil {
    fn read(&mut self, wav: &Path) -> Result<String, String>;
    fn vector(&mut self, wav: &Path) -> Result<Vec<f32>, String>;
    fn step(&mut self, wav: &Path, text: &str, known: &[Range<usize>], stop: &dyn Fn() -> bool) -> Result<Option<f64>, String>;
    fn anew(&mut self) -> Result<(), String>;
    fn save(&mut self, dir: &Path) -> Result<(), String>;
    fn reset(&mut self) -> Result<(), String>;
}
```

## Limits

- No round on real marks has been run yet, so no gain is claimed.
- How often a model of the talk is certain enough to mark is not measured.
- The store holds speech: 16 kHz mono phrases with their text. Another modality needs another store.
- The check counts wrong words of the whole phrase, not of the marked words alone.
- Choosing the most unlike phrases was measured by others on Whisper small, with all weights trained. Here it is not measured.
- Used in one application so far ([Daimo](https://github.com/TieBeTie/daimo)). The API may change.
