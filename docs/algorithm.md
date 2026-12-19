# The algorithm

One sentence, one formula. The symbols are those of the [README](../README.md).

## 1. What is given

Consider one phrase of the person: its sound and the words the perceiving network heard.

```math
x\in\mathbb R^{T},\qquad h=(h_1,\ldots,h_m).
```

The model that leads the talk understands what the talk is about. When it is certain that words were heard wrong, it writes a mark.

```math
\mu=(a\mapsto b),\qquad a\ \text{heard},\quad b\ \text{said}.
```

A mark may hold several words in a row. A doubt is no mark.

## 2. The text with the truth in it

The marks are put into what was heard, and the text as it was said comes out.

```math
s=h\,[a_1\mapsto b_1,\ldots,a_k\mapsto b_k].
```

Only the corrected places are known. The rest is what the network heard.

```math
K\subseteq\{1,\ldots,|s|\},\qquad K=\text{tokens of }b_1,\ldots,b_k.
```

A mark goes to the newest kept phrase that has its words.

## 3. The set

Only a phrase with a known place is in the set.

```math
D=\{(x,s,K):K\ne\varnothing\},\qquad |D|\le N_w.
```

A number computed from the name of the recording puts the phrase in one of two parts, for ever.

```math
u(\mathrm{name})\in[0,1),\qquad
(x,s,K)\in\begin{cases}C,&u\lt q\\T,&u\ge q\end{cases}
```

The network never learns from the check.

```math
D=T\sqcup C.
```

A marked phrase is rare, so it is not removed by age. It leaves only for want of room, after every phrase nobody marked.

Now consider one word $`b`$ with more phrases in the train part than a version is taught on.

```math
T_b=\{i\in T:\ b\ \text{known in}\ s_i\},\qquad |T_b|>m.
```

The network gives each phrase one vector, the mean over time of what its frozen part makes of the sound.

```math
z_i=\frac{1}{n_i}\sum_{\tau=1}^{n_i}\mathrm{Enc}(x_i)_\tau.
```

The newest phrase is taken first, then each time the one farthest from all taken.

```math
i_1=\max T_b,\qquad
i_{k+1}=\arg\max_{i\in T_b}\ \min_{j\le k}\ \bigl(1-\cos(z_i,z_{i_j})\bigr),\qquad k\lt m.
```

So a new example takes the place of one that sounds like the others. The check is not thinned.

## 4. The network and what changes in it

Consider the network with the weights it was downloaded with. They do not change.

```math
f_{W_0}:x\mapsto\text{text}.
```

A small correction is added to some of its matrices. Only its factors learn.

```math
W=W_0+\frac{\alpha}{r}\,BA,\qquad\theta=\{(A,B)\}.
```

The network nobody taught is the one whose correction is zero.

```math
\theta_0:\ B=0\ \Rightarrow\ W=W_0.
```

## 5. The loss of a step

The network reads the sound and predicts each next token from those before it.

```math
\ell_t(\theta)=-\log p_\theta(s_t\mid s_{\lt t},x).
```

Only the known places are taught. The other tokens stand around them and go in as input.

```math
w_t=[\,t\in K\,],\qquad
L(\theta;x,s,K)=\frac{\sum_t w_t\,\ell_t(\theta)}{\sum_t w_t}.
```

## 6. Teaching a version

Every version is taught from the network nobody taught, not from the version before.

```math
\theta^{(0)}=\theta_0.
```

A step takes one phrase of the train part and moves the correction against the gradient of its loss.

```math
\theta^{(j+1)}=\mathrm{AdamW}\bigl(\theta^{(j)},\ \nabla_\theta L(\theta^{(j)};x_j,s_j,K_j)\bigr).
```

The train part is gone through $`E`$ times.

```math
J=E\cdot|T|,\qquad\theta_{\rm new}=\theta^{(J)}.
```

## 7. The check

On each phrase of the check, count the words the network reads otherwise than they were said.

```math
e_i(\theta)=\mathrm{errors}\bigl(s_i,f_\theta(x_i)\bigr),\qquad n_i=|s_i|,\qquad i\in C.
```

Two networks are compared: the version in use and the candidate.

```math
\Delta=\frac{\sum_{i\in C}e_i(\theta_{\rm new})-\sum_{i\in C}e_i(\theta_{\rm cur})}{\sum_{i\in C}n_i}.
```

One number may be chance. So the phrases of the check are drawn again with replacement $`R`$ times, and the upper bound of the change is taken.

```math
\Delta^{*}_1,\ldots,\Delta^{*}_R,\qquad\overline{\Delta}=\text{the quantile of level }c.
```

## 8. The decision

The candidate is accepted only if it is better even by the upper bound.

```math
\overline{\Delta}\lt 0\ \Rightarrow\ \text{accept},\qquad\overline{\Delta}\ge 0\ \Rightarrow\ \text{reject}.
```

An accepted version becomes the one in use, and the ones before it are kept.

```math
v_n=\theta_{\rm new},\qquad\text{kept: }v_n,\ v_{n-1},\ \ldots
```

A rejected candidate leaves nothing on the disk.

```math
\theta\leftarrow\theta_{\rm cur}.
```

## 9. When

The application says when to learn and when to stop. A stop is asked for between the blocks of the network.

```math
\mathrm{stop}\ \Rightarrow\ (j,\theta^{(j)})\ \text{stay in memory},\qquad\text{the next run goes on from }j.
```

## 10. Who does what

| Part | Where | Why |
| :--- | :--- | :--- |
| The mark | the application | only it leads the talk |
| The store, the set, the split, the round, the check, the decision, the versions | this library | none of it depends on the network |
| The step, the weight of a token, the reading | the network's own crate, behind `Pupil` | it knows how one network is built |
| When to learn, the memory of the card | the application | one schedule for everything |

## 11. The numbers of the config

| Key | Symbol | In Daimo |
| :--- | :--- | ---: |
| `collect.window_phrases` | $`N_w`$ | 500 |
| `accept.check_share` | $`q`$ | 0.2 |
| `train.rank` | $`r`$ | 8 |
| `train.alpha` | $`\alpha`$ | 16 |
| `train.lr` | step of AdamW | $`10^{-4}`$ |
| `train.weight_decay` | decay of AdamW | 0.01 |
| `train.read_tokens_max` | longest reading, tokens | 200 |
| `train.epochs_per_round` | $`E`$ | 2 |
| `train.phrases_per_word` | $`m`$ | 10 |
| `accept.resamples` | $`R`$ | 1000 |
| `accept.confidence` | $`c`$ | 0.95 |
| `accept.versions_kept` | versions kept | 3 |
