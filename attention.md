# Attention

## Learning goals

After this module you should be able to

1. Explain how attention uses queries, keys, and values to exchange information
   between positions in a sequence.
2. Compute attention weights and outputs by hand using dot products and softmax.
3. Explain how attention connects distant positions that a small convolutional
   receptive field cannot directly compare.
4. Read an attention map and describe what it does and does not show.

## Introduction

As we saw in the embeddings module, context matters. We can learn more about a
position in a sequence by considering information from other positions. The
question is, which positions?

CNNs build in a useful assumption called locality, which is the idea that
information close to a position is likely to be relevant to understanding it.
This assumption is often, but not always, true in genomes. Nearby bases form
motifs, but an enhancer can regulate a gene thousands of bases away.

A CNN can incorporate more distant context by stacking convolutional layers.
Each layer applies learned kernels to a small window of the layer below, so
deeper layers see progressively larger regions of the input. This approach has
two limitations. First, the receptive field grows slowly. With a kernel width
of 9 (and no pooling or dilation), each layer expands the receptive field by 8
positions, so capturing two positions 1,000 bp apart within the same receptive
field would take more than 100 layers. Second, a kernel weights each neighbor
based on its offset, and those weights are the same for every input. The kernel
cannot adjust how it weights neighboring positions based on their relevance to
the particular sequence it is processing.

Locality is an example of an inductive bias, an assumption or preference built
into a model or its learning process. We have seen inductive biases before.
Linear regression assumes that the relationship between inputs and outputs is
linear. L2 regularization favors models with smaller weights.

A good inductive bias helps a model learn from less data because it does not
have to discover everything on its own. A CNN does not have to learn to look at
neighboring bases together because its architecture already does that. However,
an inductive bias can also limit what a model can easily learn. Locality makes
CNNs particularly good at recognizing local patterns, but it makes learning
relationships between distant positions more difficult.

The basic idea of attention is to relax the inductive bias of locality and let
the model consider information from anywhere in the input, rather than
restricting it to neighboring positions. While this gives the model access to a
much larger context, it introduces a new problem. How do we determine which
positions contain relevant information?

One approach is to use similarity as a measure of relevance.  For example,
another occurrence of the same word may provide additional context for
understanding its meaning, or another occurrence of the same DNA motif may
provide information about its function. In both cases, similarity gives us a
starting point for deciding which positions are worth paying attention to.

But this introduces another inductive bias, the assumption that similarity
between representations is a good measure of relevance. This assumption is
often, but not always, true. Two occurrences of the same transcription factor
binding motif may have similar functions, making information from one useful
for understanding the other. In contrast, the sequences of a promoter and an
enhancer may be very different, yet information from the enhancer could be
important for understanding the promoter.

Rather than defining relevance ourselves, we can let the model learn what kind
of comparison between representations best estimates relevance. We can also
treat relevance as a continuum rather than a binary decision about whether a
position is relevant or not. Multiple positions may contain useful information
for understanding the current position, but some may be more informative than
others. By using learned relevance scores to weight the information from each
position, we allow the model to determine not only which positions are
relevant, but also how much each position should influence our understanding of
the current position.

The final question is what information from each position is useful to other
positions. Just because a position is relevant does not mean that everything in
its representation is useful. Rather than passing along the entire
representation, we can learn a transformation that extracts the most important
information to share with other positions. 

We now have a mechanism that allows the model to learn which positions are
relevant, how much each position should contribute, and what information is
useful at each position. We can then combine that information into a new
representation of the current position that incorporates context from across
the sequence.

## The attention mechanism

We can formalize the ideas above by breaking attention into two steps.

1. Determine how relevant each position is to the current position.
2. Extract and combine information from each position based on its relevance.

### Learning relevance: Queries and keys

Attention uses learned transformations to estimate the relevance of each
position to the current position. These relevance estimates are then converted
into weights that determine how much each position contributes to the
representation of the current position.

Suppose we have a sequence of $n$ positions, where each position $i$ is
represented by a vector $h_i$, which could be a one-hot encoding, a learned
embedding, or the output of a previous layer. To estimate $s_{ij}$, the
relevance of position $j$ to position $i$, we need an operation that compares
two vectors and returns a single score.

The dot product (more below) is a popular choice in ML because it is
computationally efficient and differentiable (which allows us to use gradient
descent). We could estimate relevance directly as $s_{ij} = h_i \cdot h_j$,
but as we discussed above, similarity between the original representations is
not necessarily a good measure of relevance. Instead, we learn a transformation
of the representations that makes their dot product a better measure of
relevance.

<details>

<summary>Dot product</summary>

The dot product takes two vectors of the same length and returns a single
number. We compute it by multiplying corresponding elements of the two
vectors and summing the results.

Given two vectors $a$ and $b$ with $d$ elements,

$$a \cdot b = \sum_{k=1}^{d} a_k b_k$$

For example, suppose we have three vectors.

$$a = [1, 2, 3]$$
$$b = [1, 2, 3]$$
$$c = [3, 2, 1]$$

The dot product of $a$ and $b$ is

$$a \cdot b = (1)(1) + (2)(2) + (3)(3) = 14$$

The dot product of $a$ and $c$ is

$$a \cdot c = (1)(3) + (2)(2) + (3)(1) = 10$$

The dot product is larger for $a$ and $b$ because their elements are
better aligned. For vectors of equal magnitude, the dot product is
maximized when the vectors are identical.

However, the dot product depends on both the alignment and magnitude of
the vectors. Suppose we introduce another vector.

$$e = [2, 4, 6]$$

Even though $a$ and $b$ are identical, the dot product of $a$ and $e$
is larger because $e$ has a larger magnitude.

$$a \cdot b = 14$$
$$a \cdot e = 28$$

If we want to measure similarity independently of magnitude, we can
normalize each nonzero vector to have a magnitude of 1 before computing
the dot product. This is equivalent to cosine similarity.

$$\text{cosine similarity}(a,b) =
\frac{a \cdot b}{\|a\|\|b\|}$$

Cosine similarity ranges from -1 to 1, where 1 indicates vectors
pointing in the same direction, 0 indicates perpendicular vectors,
and -1 indicates vectors pointing in opposite directions.

In standard dot-product attention, however, we do not normalize the
vectors to unit magnitude. This allows the model to use both the
direction and magnitude of the vectors when determining relevance.
Rather than assuming that magnitude is unimportant, we allow the
model to learn whether and how to use it.

</details>

The simplest transformation would be a single learned weight matrix $W$ that we
apply to both representations, $s_{ij} = (Wh_i) \cdot (Wh_j)$. This allows the
model to learn which features of the representations are important when
determining relevance. However, it introduces another inductive bias by
requiring that relevance scores be symmetric ($s_{ij} = s_{ji}$). In other
words, position $j$ must be as relevant to position $i$ as position $i$ is to
position $j$. But relevance is not always symmetric. Information from an
enhancer may be important for understanding a promoter, but information from
the promoter may not be equally important for understanding the enhancer.

Instead, we learn two separate transformations, $W_Q$ and $W_K$. The first
determines what information a position is looking for, and the second
determines what features make a position relevant to other positions. The
outputs of these transformations are called the query ($q_i = W_Qh_i$) and the
key ($k_i = W_Kh_i$).

As with a convolutional kernel, the same learned weights are applied at every
position in the sequence. While $W_Q$ and $W_K$ are the same for every
position, the queries and keys depend on the representation at each position.

We now estimate the relevance of position $j$ to position $i$ by computing the
dot product of the query at position $i$ and the key at position $j$,
$s_{ij} = q_i \cdot k_j$. Because the query and key are produced by different
transformations, the relevance scores no longer have to be symmetric
($s_{ij} \neq s_{ji}$ in general).

To determine how much information each position should contribute to position
$i$, we compute a relevance score for every position in the sequence
($s_{i1}, s_{i2}, \ldots, s_{in}$), then use a function called softmax (more
below) to convert these scores into positive weights that sum to 1. We will use
these weights to compute a weighted sum of the information from each position,
giving more relevant positions greater influence on the new representation of
position $i$.

<details>

<summary>Softmax</summary>

Softmax converts a collection of scores into positive weights that sum to 1.
It does this by exponentiating each score and dividing by the sum of all the
exponentiated scores.  Exponentiating the scores ensures that all weights are
positive and amplifies differences between scores. Dividing by their sum
ensures that the weights sum to 1.

| Original scores | Exponentiated scores | Softmax weights |
|---|---|---|
| <img src="img/softmax_score.png" width="250"> | <img src="img/softmax_exp.png" width="250"> | <img src="img/softmax_weight.png" width="250"> |

```
seq -3 3 \
| awk 'BEGIN {
            OFS="\t"
            print "x", "score", "exp", "softmax"
        } {
            x[NR]=$1
            e[NR]=exp($1)
            sum+=e[NR]
        } END {
            for (i=1; i<=NR; i++)
                print x[i], x[i], e[i], e[i]/sum
        }' \
> out/softmax.tsv

cat out/softmax.tsv \
| csvcut -t -c x,score \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "-" \
    --xlabel "Score" \
    --ylabel "Score" \
    -o img/softmax_score.png

cat out/softmax.tsv \
| csvcut -t -c x,exp \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "-" \
    --xlabel "Score" \
    --ylabel "Exponentiated score" \
    -o img/softmax_exp.png

cat out/softmax.tsv \
| csvcut -t -c x,softmax \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "-" \
    --xlabel "Score" \
    --ylabel "Softmax weight" \
    -o img/softmax_weight.png
```

Given a vector of scores $s = [s_1, s_2, \ldots, s_n]$, the softmax weight
for score $s_j$ is

$$a_j = \frac{e^{s_j}}{\sum_{m=1}^{n} e^{s_m}}$$

In the example above, we used seven relevance scores.

$$s = [-3, -2, -1, 0, 1, 2, 3]$$

| Score | Exponentiated score | Softmax weight |
|------:|--------------------:|---------------:|
| -3    | 0.050               | 0.0016         |
| -2    | 0.135               | 0.0043         |
| -1    | 0.368               | 0.0116         |
| 0     | 1.000               | 0.0315         |
| 1     | 2.718               | 0.0856         |
| 2     | 7.389               | 0.2328         |
| 3     | 20.086              | 0.6327         |
| TOTAL | 31.746              | 1.0000         |

Notice that the two highest scores account for about 87% of the total
weight, while the three lowest scores account for less than 2%.

The magnitude of the differences between scores determines how the weights
are distributed. Consider the following four sets of scores.

| Scores      | Softmax weights         |
|-------------|-------------------------|
| [1, 1, 1]   | [0.333, 0.333, 0.333]    |
| [1, 2, 3]   | [0.090, 0.245, 0.665]    |
| [2, 4, 6]   | [0.016, 0.117, 0.867]    |
| [5, 10, 15] | [0.000, 0.007, 0.993]    |

When the scores are identical, the weights are distributed evenly. As the
differences between scores increase, more of the weight is assigned to the
position with the highest score. In the last example, nearly all of the weight
is assigned to a single position. When this happens, small changes in the
scores have little effect on the weights, making it more difficult for the
model to learn through gradient descent.

Since the dot product is a sum, the magnitude of the scores tends to increase
as the number of elements in the vectors increases. To account for this, we
divide the dot products by the square root of the number of elements in the
query and key vectors, $\sqrt{d_k}$, before applying softmax.

| Without scaling | With scaling ($d_k = 16$) |
|---|---|
| <img src="img/softmax_unscaled.png" width="300"> | <img src="img/softmax_scaled.png" width="300"> |

```
seq -3 3 \
| awk 'BEGIN {
            OFS="\t"
            print "score", "unscaled", "scaled"
            d=16
        } {
            x[NR]=$1
            e[NR]=exp($1)
            es[NR]=exp($1/sqrt(d))
            sum+=e[NR]
            sums+=es[NR]
        } END {
            for (i=1; i<=NR; i++)
                print x[i], e[i]/sum, es[i]/sums
        }' \
> out/softmax_scaled.tsv

cat out/softmax_scaled.tsv \
| csvcut -t -c score,unscaled \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "-" \
    --xlabel "Score" \
    --ylabel "Softmax weight" \
    --y_min 0 \
    --y_max 1 \
    -o img/softmax_unscaled.png

cat out/softmax_scaled.tsv \
| csvcut -t -c score,scaled \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "-" \
    --xlabel "Score" \
    --ylabel "Softmax weight" \
    --y_min 0 \
    --y_max 1 \
    -o img/softmax_scaled.png
```

</details>

By scaling the dot products of the query at position $i$ and the keys at
every position in the sequence and applying softmax, we compute a set of
weights called attention weights. This approach is called scaled dot-product
attention.

Unlike the query and key matrices, attention weights are not learned
parameters. They are computed from the input using learned parameters and can
change from one position to another and from one input to another.

### Extracting and combining information: Values

Now that we have a learned measure of relevance to determine how much each
position should contribute to the representation of the current position, the
next question is what information each position should contribute. We could
simply use the original representations, but not all of the information in a
representation is necessarily important to other positions. Rather than
deciding what information should be shared, we let the model learn which
features to extract.

As with queries and keys, attention learns a transformation that is applied
to the representation at each position. The output of this transformation is
called the value ($v_i = W_Vh_i$), where $W_V$ is the learned weight matrix.

While the key and value are both learned transformations of the same
representation, they serve different purposes. The key contains features that
help other positions determine relevance, while the value contains the
information that is shared with those positions. We could use a single
transformation for both, but this would introduce another inductive bias, the
assumption that the features that make a position relevant are the same
features that should be shared. Given enough training data, we can relax this
assumption and let the model learn these two transformations independently.

With attention weights and values calculated, we can now combine information
from across the sequence into a new representation of position $i$. We do
this by computing a weighted sum of the value vectors, using the attention
weights to determine how much each position contributes.

We repeat this process for every position in the sequence, producing a new
set of representations that incorporate context from across the input.

### Summary

For each position in the input, we apply three learned transformations to its
representation.

| Matrix | Output | Purpose |
|---|---|---|
| $W_Q$ | Query ($q_i$) | What is this position looking for? |
| $W_K$ | Key ($k_i$) | What makes this position relevant to other positions? |
| $W_V$ | Value ($v_i$) | What information should this position share? |

We compare the query at each position with the keys at every position, use
softmax to convert the relevance scores into attention weights, and compute
a weighted sum of the values.

All three matrices are learned through gradient descent, just as we learned the
weights of a neural network or the kernels of a CNN.  We do not need to
explicitly label which positions are relevant to one another. Instead, we need
a prediction task where incorporating relevant context improves the model's
predictions. Masked prediction is one such task.

One way to think about attention is that it separates two jobs performed by a
convolutional kernel. A kernel learns what information to extract from
neighboring positions and how to combine that information based on their
relative positions. Attention separates these decisions. The value matrix is
most similar to a convolutional kernel in that it learns what information to
extract from a position. The query and key matrices introduce a new capability,
allowing the model to learn how relevant that information is to another
position. Rather than using a fixed set of weights to combine information from
neighboring positions, attention computes these weights based on the input. In
both cases, the model learns what information is useful, but attention also
learns where to look for that information and how much of it to incorporate.

## Attention by hand

Before training a model, we can work through a small example to see how the
different components of attention work together.

Suppose we have a sequence with three positions, each represented by a vector
of two numbers.

$$h_1 = [1, 0]$$
$$h_2 = [0, 1]$$
$$h_3 = [1, 1]$$

We will use the following weight matrices.

$$
W_Q = \begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix}
\qquad
W_K = \begin{bmatrix}
0 & 1 \\
1 & 0
\end{bmatrix}
\qquad
W_V = \begin{bmatrix}
2 & 0 \\
0 & 3
\end{bmatrix}
$$

In a trained model, the values in these matrices would have been learned
through gradient descent. Here we have chosen them to make the calculations
simple.

Applying each transformation to the representation at each position gives
us the following queries, keys, and values.

| Position | Representation | Query | Key | Value |
|---|---|---|---|---|
| 1 | [1, 0] | [1, 0] | [0, 1] | [2, 0] |
| 2 | [0, 1] | [0, 1] | [1, 0] | [0, 3] |
| 3 | [1, 1] | [1, 1] | [1, 1] | [2, 3] |

Suppose we want to compute the attention output at position 1. We first
compute the dot product of the query at position 1 with the key at each
position.

$$s_{11} = [1, 0] \cdot [0, 1] = 0$$

$$s_{12} = [1, 0] \cdot [1, 0] = 1$$

$$s_{13} = [1, 0] \cdot [1, 1] = 1$$

Notice that even though the original representations at positions 1 and 2
have a dot product of 0, the query at position 1 and the key at position 2
have a dot product of 1. The transformations have changed which features
are compared when determining relevance.

We divide the scores by $\sqrt{2}$, since the queries and keys contain two
elements, and apply softmax.

| Position | Relevance score | Scaled score | Attention weight |
|---|---:|---:|---:|
| 1 | 0 | 0.000 | 0.198 |
| 2 | 1 | 0.707 | 0.401 |
| 3 | 1 | 0.707 | 0.401 |

Finally, we compute the weighted sum of the values.

$$o_1 = 0.198[2,0] + 0.401[0,3] + 0.401[2,3]$$

$$o_1 \approx [1.198, 2.406]$$

The original representation at position 1 was [1, 0]. The attention output
now contains information from all three positions.

We can repeat this process using the queries at positions 2 and 3 to compute
their attention outputs.

## Learning attention through masked prediction

The attention parameters $W_Q$, $W_K$, and $W_V$ are learned through gradient
descent. As in the embeddings module, we can avoid explicitly labeling our
training data by using masked prediction. By masking part of the input and
asking the model to predict what was masked, we create a task where the model
can learn which other positions contain relevant information and how to use
that information to make a prediction.

To explore what attention learns, we considered two masked prediction tasks
that differed in what made one position relevant to another. In the first task,
we generated a random motif, inserted two copies into a random background
sequence, and masked a base in one of the copies. Since the identity of the
masked base could be determined by finding the other occurrence of the same
motif, we expected the model to learn that similarity is a good measure of
relevance.

In the second task, we defined associations between distinct motifs such that
the identity of one motif determined the identity of a base in another. We
inserted these motifs into random background sequences along with decoy motifs
and masked the base whose identity was determined by the associated motif.
Since the model needed to distinguish between associated and unrelated motifs
to predict the masked base, we expected it to learn that relevance was
determined by associations between sequences rather than their similarity.

We also trained a CNN with two convolutional layers as a baseline for both
tasks. By comparing the two models, we can examine whether attention improves
prediction accuracy and how the performance of each model changes as the
distance between relevant positions increases.

### Data

For each task, we generated training datasets of 20,000 and 200,000
sequences, along with 4,000 validation sequences and 4,000 test sequences.
We used the same validation and test sequences for both training set sizes.
Each sequence was 100 bp long, with motifs inserted at random, nonoverlapping
positions in a randomly generated background. We checked for additional
occurrences of the relevant motifs to ensure that the information needed to
predict the masked base was unambiguous.

#### Similarity

For each sequence, we generated a random 6 bp motif and inserted two copies of
that motif into the sequence. We then masked the third base in one of the
copies. For example, if the random  motif is `GATTCA`, then the input sequence
would be 

```
... GATTCA .................... GA?TCA ...
```

Sine the model needs to identify the other copy of the motif and use
information from that copy to make its prediction, similarity should be a good
measure of relevance. We expected the query and key matrices to learn
transformations that produced high relevance scores between positions with
similar sequence contexts. We expected the value matrix to learn a
transformation that preserved the information needed to predict the masked
base.

<details>

```bash
python src/make_tasks.py \
    --task similarity \
    --n 20000 \
    --length 100 \
    --seed 1 \
    --out out/similarity.train.tsv
Wrote 20000 similarity sequences to out/similarity.train.tsv

python src/make_tasks.py \
    --task similarity \
    --n 200000 \
    --length 100 \
    --seed 1 \
    --out out/similarity.large.train.tsv
Wrote 200000 similarity sequences to out/similarity.large.train.tsv

python src/make_tasks.py \
    --task similarity \
    --n 4000 \
    --length 100 \
    --seed 2 \
    --out out/similarity.test.tsv
Wrote 4000 similarity sequences to out/similarity.test.tsv

python src/make_tasks.py \
    --task similarity \
    --n 4000 \
    --length 100 \
    --seed 3 \
    --out out/similarity.val.tsv
Wrote 4000 similarity sequences to out/similarity.val.tsv

head out/similarity.train.tsv
sequence	mask	label	partner	distance	decoy
TAATCTACGATTAAGTCTT?CCGAAACCATGGATTACGGTCTGCGTTGGAATCAGGGCCGTGCCAAGTGCAGTTCCCGTGCCGTATTTGTGGCATGAGCC	19	C	72	55	-1
GGGCAACTGAAATAAGCAAGACGCCCACCAATGAGTAAAGAGGGGG?CAACGCGACTTCTCTGCCATATTGATTGGCCAGCAAGCCCTTAACTTCAGTTC	46	G	0	44	-1
TATGTCCCTGTTAGAAATTTCGTCGAACTGTCCTTAGAATAATCAAAGATCTTCCCAGAATCGCCATTCTAGAAGGCGCAACTCGGTCT?GAACCGGGAA	89	A	68	19	-1
TCTAGTATATTTCAGTCTATACTTTTGGACAAG?AGCGGTCCCCAGCGACAAGAAGCAAGGGCGGACCACGTTCGAAGTATTCGTCGGGTTTGACAGTAG	33	A	51	20	-1
TGCTTATTGGCTTCTCACATTAGCACAGAACAGGTACGCGCGTTTGCTTGCCATAGGTTTAGGCGCGACCCCTGCGCAACGCGAGATCGTCCG?GATCCT	93	A	81	10	-1
CAGATCCAATATTCGCCCAGCAGAACAGAAGCCGACAGTGCGACGTGCGCCCCGGCGAGTTCTTACAGTGGTATGT?TATCAAGAACTTATATGTATATG	76	A	93	19	-1
TACGCCCCAAAAACTGAAACTTACTGGCAGCAGGAGA?ACTCTACCCCGAGTACGGTTGGGGTACGTAAAAACAGTGGACAAGTTTCGCCCCTACGCCAG	37	A	15	20	-1
TCATGGTGGATTTG?TGCACTGCCCGGAACGTGCCCCGCTAGAACTCAGCTTCCTGATGCAATTGTTGGAAGGTTATGCGTCTAACTACCTACATTCAGC	14	A	54	42	-1
CACGAACTGCTTGATTTCGCCGGGTAGTGGCCTTGTTTCCTCGCCCACCAACTGCTCGGGCTCT?GATATAACCTCGTAGTGGCTTAGCGACCCTTTGAC	64	T	9	53	-1
```

</details>


#### Association

Before generating the input sequences, we created two motif families, each with
four members. Each family was based on a seed sequence with one variable
position (e.g., `GA?TCA`), so the members of a family differed by only a single
base (`GAATCA`, `GACTCA`, `GAGTCA`, and `GATTCA`). We assigned a distinct
associated motif to each member of each family.  During training, the variable
position was masked, so the model could not distinguish between members of the
same family using the masked motif alone. Instead, it needed to identify the
associated motif to determine the identity of the masked base.

| Masked motif | Associated motif | Masked base |
|---|---|---|
| `GA?TCA` | `CCGGAT` | A |
| `GA?TCA` | `TTAGGA` | C |
| `GA?TCA` | `ATCCGT` | G |
| `GA?TCA` | `GGATCT` | T |
| `TC?AGG` | `ACCTTG` | A |
| `TC?AGG` | `GTCAAC` | C |
| `TC?AGG` | `CTTGGA` | G |
| `TC?AGG` | `AAGCCT` | T |

For each sequence, we randomly selected and instered a masked motif, its
associated motif, and a random associated motif from the other family.
For example, the following sequences contain the same two associated motifs,
but the correct prediction depended on which motif was masked.

```
... TTAGGA ........ GA?TCA ........ AAGCCT ...
... TTAGGA ........ TC?AGG ........ AAGCCT ...
```

| Masked motif | Relevant motif | Decoy motif | Masked base |
|---|---|---|---|
| `GA?TCA` | `TTAGGA` | `AAGCCT` | C |
| `TC?AGG` | `AAGCCT` | `TTAGGA` | T |

Without the decoy, the model could learn to recognize any of the associated
motifs and use that information to predict the masked base. For example,
whenever it sees `CCGGAT`, it could predict `A` without considering which motif
was masked. By including a decoy, we created a task where the relevance of an
associated motif depended on which motif was masked. If the masked motif is
`GA?TCA`, then `CCGGAT` indicates that the masked base is `A`. However, if the
masked motif is `TC?AGG`, then `CCGGAT` is a decoy and provides no information
about the masked base. The same motif can therefore be relevant in one context
and irrelevant in another.

Unlike the similarity task, we did not expect the query and key matrices to
learn transformations that produced high relevance scores between similar
sequences. Instead, we expected the query matrix to learn features that
distinguished the two masked motif families, the key matrix to learn features
that distinguished the associated motif families, and the value matrix to learn
features that could be used to predict the masked base.

<details>

```bash
python src/make_tasks.py \
    --task association \
    --n 20000 \
    --length 100 \
    --seed 1 \
    --out out/association.train.tsv
Wrote 20000 association sequences to out/association.train.tsv

python src/make_tasks.py \
    --task association \
    --n 200000 \
    --length 100 \
    --seed 1 \
    --out out/association.large.train.tsv
Wrote 200000 association sequences to out/association.large.train.tsv

python src/make_tasks.py \
    --task association \
    --n 4000 \
    --length 100 \
    --seed 2 \
    --out out/association.test.tsv
Wrote 4000 association sequences to out/association.test.tsv

python src/make_tasks.py \
    --task association \
    --n 4000 \
    --length 100 \
    --seed 3 \
    --out out/association.val.tsv
Wrote 4000 association sequences to out/association.val.tsv

head out/association.train.tsv
sequence	mask	label	partner	distance	decoy
TCTGCTAGAATATGTCCCTGTTAGAAAGGATCTCGAACTGTCCTC?AGGTAATCACCTTGCTTCCCAGAATCGCCATTTAAGTGGGCGCAACTCGGTCCC	45	A	54	11	27
AAAGAAGCTCTAGTCAACTTCAGTCTATACTGA?TCACAGGCTTAGGACCCCAGCGACAACTCCGAAGGGCGGACCACGTTCGAAGTATTCGTCGGGTTT	33	C	42	11	12
AGTAGGCGAGATTGCTTATTGGAAGCCTACATTAGCACAGAACAGGTAATCCGTTTTGCTTGCCATAGGTTTAGA?TCAACCCCTGCGCAACGTTGTCTC	75	G	48	25	22
GGTCGTGTATATCAGATCCAAGA?TCACCCAGCAGAACAGAAGCCGACAGTGCGACGATCCGTCCGGCGAGTTCTTACAACCTTGTCATTCCCAAGAACT	23	G	57	36	79
CTGGATCTAATCGAGCGTTATTCCGTCAAGCCTGACACTTAATACAAAGGGTGCGTGAATGCGGGACCATCGGGGTGA?TCAAATCCTAGCACGTAGATA	78	T	2	74	27
TTCCAGCCTTGAGCTGTGGTTCACGACGATGCCATCCGTTAAGCCTTTTTTTAGGTTGGCTGCCTGAAGGTACGAAGCACGGAATGATACTGCGA?TCAG	95	G	33	60	40
AGTGCCTTGATCACGAACTGTGGGGA?TCACCGGGTAGTGGCCTTGTTTCCTCGCCCACCAATCCGTCGGGCTCGCTGAATAACCTCGTAGTAAGCCTGC	26	G	61	37	92
CTTTGACGCGTATACTTAGGACCTGATCCATGTTCGCTTACGCAAGGTGGACCGCACCCGATGGACGGTTCCCAACAGGGGAAGTTC?AGGAGTCTTGGA	87	G	94	9	15
ATCAGCATCGGACATTATATCCGTGGCCTCACGA?TCAAGTCAGGATCGTGGGCAAGGTCTTCCATTCTACGGTGATAGTAACGCCCACCTTGTGGTGTG	34	G	18	14	87
```
</details>

### Model architectures

We used the same CNN architecture that we used for masked prediction in the
embeddings module. For the attention model, we added an attention layer between
the second convolutional layer and the output layer. By keeping the rest of the
architecture the same, we could examine the effect of adding attention to a
model that already learned to incorporate local sequence context.

TODO: add architecture diagram

#### Embedding layer

As in the embeddings module, we converted each DNA base and the mask token into
an integer (`A=0`, `C=1`, `G=2`, `T=3`, and `?=4`). These integers were used to
look up embeddings in a table containing five rows and eight columns. We could
have used one-hot encoding, as we did in the convolution module, but we used
learned embeddings to remain consistent with the model from the embeddings
module. At this point, every occurrence of a base had the same embedding,
regardless of the surrounding sequence.

#### Convolutional layers

The first convolutional layer applied 64 filters with a kernel width of 9 to
the embeddings. Each filter combined information from a window of 9 positions
to produce one value. Together, the filters produced a vector of 64 values at
each position.

The second convolutional layer applied another set of 64 filters with a kernel
width of 9 to these vectors. Because each position already contained
information from its neighbors, the second layer could incorporate information
from a larger region of the sequence.

Both convolutional layers used a ReLU activation. The resulting 64 values at
each position formed a contextual embedding that incorporated information from
a window of up to 17 bases.

For the CNN, we used the contextual embedding at the masked position to predict
the masked base. For the attention model, we used the contextual embeddings at
every position as the input to an attention layer.

#### Attention layer

The attention layer contained three learned weight matrices ($W_Q$, $W_K$,
and $W_V$), each with 64 rows and 64 columns. Applying these matrices to the
contextual embeddings produced query, key, and value vectors containing 64
values.

Since we only needed to predict the masked base, we calculated the query at the
masked position and the keys and values at every position in the sequence. We
computed the dot product of the query with each key, divided the scores by
$\sqrt{64}$, and applied softmax to calculate the attention weights. We then
computed a weighted sum of the value vectors to produce a new representation of
the masked position.

The convolutional layers were particularly important for the attention model.
If we applied the query transformation directly to the embedding of the mask
token, every masked position would have the same query, regardless of the
surrounding sequence. By first applying convolutional layers, the query could
depend on the sequence context at the masked position.

The convolutional layers allowed both models to incorporate local context,
while the attention layer allowed the attention model to incorporate
information from across the entire sequence.

#### Output layer

Both models used a vector of 64 values to predict the masked base. For the CNN,
this vector was the contextual embedding produced by the convolutional layers.
For the attention model, it was the weighted sum of the value vectors produced
by the attention layer.

The output layer converted these 64 values into four scores, one for each DNA
base. Softmax converted these scores into probabilities for `A`, `C`, `G`, and
`T`.

| Layer | CNN | CNN + Attention |
|---|---|---|
| Embedding | 8 values | 8 values |
| First convolution | 64 filters, width 9 | 64 filters, width 9 |
| Second convolution | 64 filters, width 9 | 64 filters, width 9 |
| Attention | - | 64 values |
| Output | 4 scores | 4 scores |
| Receptive field | 17 bp | Entire sequence (100 bp) |

#### Model parameters

| Layer | CNN | CNN + Attention |
|---|---:|---:|
| Embedding | 40 | 40 |
| First convolution | 4,672 | 4,672 |
| Second convolution | 36,928 | 36,928 |
| Query matrix | - | 4,096 |
| Key matrix | - | 4,096 |
| Value matrix | - | 4,096 |
| Output | 260 | 260 |
| Total | 41,900 | 54,188 |

The CNN had the same 41,900 learned parameters as the model in the embeddings
module. Adding attention introduced another 12,288 learned parameters.

## Training

We trained both models on each of the two masked prediction tasks for 20
epochs. As in the embeddings module, we used cross-entropy loss to measure how
well the predicted probabilities matched the identity of the masked base.

### Similarity

#### Training on 20,000 sequences

When trained on 20,000 sequences, both models showed evidence of overfitting.
After 20 epochs, the CNN's training and test accuracies (the proportions of
correctly predicted masked bases) were 0.7402 and 0.2430, and the attention
model's were 0.4481 and 0.2675. Despite their higher training accuracies,
both models performed close to the accuracy expected from randomly guessing
among the four bases (0.25) on the test sequences.

| Model | Training accuracy | Validation accuracy |
|---|---|---|
| CNN | <img src="img/similarity.cnn.train_acc.png"> | <img src="img/similarity.cnn.val_acc.png"> |
| Attention | <img src="img/similarity.attention.train_acc.png"> | <img src="img/similarity.attention.val_acc.png"> |

While we expected the CNN to have difficulty with this task because of its
limited receptive field, the attention model did not have this limitation.
Attention could incorporate information from anywhere in the sequence, but it
did not appear to learn which positions contained the information needed to
predict the masked base.

Attention weights reflect the model's estimate of the relevance of each
position to the current position. We can sum the attention weights assigned to
the unmasked motif to examine whether the model learned to identify the intact
copy of the motif. As a baseline, we can consider a naive model that assigns
equal relevance to every position. With an input sequence of 100 bases, each
position would receive a weight of 0.01, and a 6 bp motif would receive a total
weight of 0.06. If the model consistently assigned more than 0.06 of the total
attention weight to the unmasked motif, this would suggest that it had learned
to recognize the motif as relevant.

The average attention weight assigned to the unmasked motif was 0.0600 before
training and 0.0614 after 20 epochs, suggesting that the model had not learned
to identify the other copy of the motif. 

| Training loss | Validation loss | Attention on partner motif |
|---|---|---|
| <img src="img/similarity.attention.loss.png"> | <img src="img/similarity.attention.val_loss.png"> | <img src="img/similarity.attention.partner_weight.png"> |

<details>

```bash

# Smaller training set
python src/train.py \
    --train out/similarity.train.tsv \
    --val out/similarity.val.tsv \
    --test out/similarity.test.tsv \
    --model cnn \
    --epochs 20 \
    --out_prefix out/similarity.cnn
Model: cnn
Device: mps
Parameters: 41,900
Training sequences: 20000
Validation sequences: 4000
Test sequences: 4000
epoch	updates	loss	train_acc	val_loss	val_acc	val_partner_weight	val_decoy_weight	elapsed
0	0	nan	nan	1.39872	0.24025	nan	nan	0.15
1	157	1.38815	0.24925	1.38605	0.25650	nan	nan	0.75
2	314	1.38580	0.26240	1.38729	0.24825	nan	nan	1.28
3	471	1.38467	0.26865	1.38611	0.26600	nan	nan	1.81
4	628	1.38224	0.27715	1.38674	0.26025	nan	nan	2.34
5	785	1.37552	0.29540	1.38846	0.26250	nan	nan	2.89
6	942	1.36474	0.31105	1.39782	0.26400	nan	nan	3.43
7	1099	1.34551	0.34110	1.40969	0.27575	nan	nan	3.96
8	1256	1.31780	0.36435	1.44268	0.25825	nan	nan	4.49
9	1413	1.27310	0.40530	1.47846	0.26025	nan	nan	5.02
10	1570	1.22027	0.43765	1.51194	0.26450	nan	nan	5.55
11	1727	1.15528	0.47950	1.58342	0.26525	nan	nan	6.08
12	1884	1.08914	0.52075	1.67114	0.26425	nan	nan	6.65
13	2041	1.01715	0.55970	1.76846	0.27575	nan	nan	7.18
14	2198	0.94650	0.59540	1.89419	0.26825	nan	nan	7.71
15	2355	0.88414	0.62455	2.00624	0.25800	nan	nan	8.24
16	2512	0.82298	0.65485	2.16935	0.26050	nan	nan	8.76
17	2669	0.76524	0.68170	2.31437	0.25750	nan	nan	9.29
18	2826	0.71726	0.70360	2.48563	0.27050	nan	nan	9.82
19	2983	0.67379	0.72250	2.65425	0.26175	nan	nan	10.38
20	3140	0.63281	0.74015	2.88797	0.26275	nan	nan	10.90
Test loss: 2.9388
Test accuracy: 0.2430
Partner weight: nan
Decoy weight: nan

cat out/similarity.cnn.log.tsv \
| csvcut -t -c epoch,train_acc \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Training Accuracy" \
    -o img/similarity.cnn.train_acc.png

cat out/similarity.cnn.log.tsv \
| csvcut -t -c epoch,val_acc \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Validation Accuracy" \
    -o img/similarity.cnn.val_acc.png

python src/train.py \
    --train out/similarity.train.tsv \
    --val out/similarity.val.tsv \
    --test out/similarity.test.tsv \
    --model attention \
    --epochs 20 \
    --out_prefix out/similarity.attention
Model: attention
Device: mps
Parameters: 54,188
Training sequences: 20000
Validation sequences: 4000
Test sequences: 4000
epoch	updates	loss	train_acc	val_loss	val_acc	val_partner_weight	val_decoy_weight	elapsed
0	0	nan	nan	1.38705	0.25350	0.060022	nan	0.32
1	157	1.38695	0.24955	1.38385	0.26650	0.060204	nan	1.16
2	314	1.38379	0.26795	1.38361	0.27225	0.060091	nan	1.88
3	471	1.38135	0.27725	1.37976	0.28500	0.060753	nan	2.60
4	628	1.37923	0.28570	1.37998	0.27800	0.059992	nan	3.32
5	785	1.37700	0.28710	1.38358	0.27750	0.061098	nan	4.06
6	942	1.37510	0.29070	1.37988	0.28075	0.061079	nan	4.79
7	1099	1.37206	0.29490	1.39020	0.27525	0.055089	nan	5.51
8	1256	1.37173	0.29765	1.38865	0.27475	0.061900	nan	6.23
9	1413	1.36664	0.30700	1.38410	0.27900	0.061963	nan	6.94
10	1570	1.35982	0.31100	1.38658	0.28225	0.062571	nan	7.66
11	1727	1.35548	0.31835	1.39277	0.28225	0.063420	nan	8.39
12	1884	1.34825	0.32600	1.39880	0.28025	0.062462	nan	9.14
13	2041	1.33113	0.34300	1.40649	0.27975	0.061495	nan	9.86
14	2198	1.31985	0.35360	1.41004	0.28325	0.061257	nan	10.57
15	2355	1.30453	0.36805	1.43478	0.27400	0.063423	nan	11.29
16	2512	1.29795	0.37955	1.45741	0.27225	0.063058	nan	12.01
17	2669	1.26870	0.39730	1.49561	0.27725	0.062026	nan	12.73
18	2826	1.24254	0.41830	1.49925	0.26275	0.063000	nan	13.45
19	2983	1.20925	0.43790	1.54416	0.27475	0.062043	nan	14.20
20	3140	1.19972	0.44805	1.62627	0.27475	0.061444	nan	14.92
Test loss: 1.6083
Test accuracy: 0.2675
Partner weight: 0.060604
Decoy weight: nan

cat out/similarity.attention.log.tsv \
| csvcut -t -c epoch,train_acc \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Training Accuracy" \
    -o img/similarity.attention.train_acc.png

cat out/similarity.attention.log.tsv \
| csvcut -t -c epoch,val_acc \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Validation Accuracy" \
    -o img/similarity.attention.val_acc.png

cat out/similarity.attention.log.tsv \
| csvcut -t -c epoch,loss \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Cross-entropy loss" \
    --y_min 0 \
    --y_max 2 \
    -t "Training Loss" \
    -o img/similarity.attention.loss.png

cat out/similarity.attention.log.tsv \
| csvcut -t -c epoch,val_loss \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Cross-entropy loss" \
    --y_min 0 \
    --y_max 2 \
    -t "Validation Loss" \
    -o img/similarity.attention.val_loss.png

cat out/similarity.attention.log.tsv \
| csvcut -t -c epoch,val_partner_weight \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Attention weight" \
    --y_min 0 \
    --y_max 1 \
    -t "Attention on Partner Motif" \
    -o img/similarity.attention.partner_weight.png
```

</details>

This experiment illustrates the tradeoff of relaxing an inductive bias. An
inductive bias builds assumptions into a model that can limit the types of
relationships it can learn but also reduce the amount of training data it
needs. Relaxing an inductive bias gives the model more flexibility, but the
model must now learn relationships that would otherwise be built into its
architecture. By relaxing the locality assumption, the attention model gained
the ability to incorporate information from anywhere in the sequence, but it
also had to learn which positions were relevant. We hypothesized that 20,000
training sequences were not sufficient to learn this relationship and
increased the size of the training dataset to 200,000 sequences.

#### Training on 200,000 sequences

To examine whether the amount of training data was limiting what the
attention model could learn, we increased the size of the training dataset by
a factor of 10. We trained both models from scratch for 20 epochs using 200,000
training sequences and the same validation and test sequences as before. We
did not change the architecture of either model.

Increasing the size of the training dataset had very different effects on
the two models. After 20 epochs, the CNN's training and test accuracies
were 0.2668 and 0.2470, and the attention model's were 0.9906 and 0.9940.
While increasing the amount of training data reduced overfitting in the
CNN, it did not improve its ability to predict masked bases in the test
sequences. In contrast, the attention model learned to correctly predict
nearly all of the masked bases in both the training and test sequences.

| Model | Training accuracy | Validation accuracy |
|---|---|---|
| CNN | <img src="img/similarity.large.cnn.train_acc.png"> | <img src="img/similarity.large.cnn.val_acc.png"> |
| Attention | <img src="img/similarity.large.attention.train_acc.png"> | <img src="img/similarity.large.attention.val_acc.png"> |

Interestingly, the attention model's accuracy did not increase at a
constant rate throughout training. After 8 epochs, its validation accuracy
was 0.3935, but just four epochs later it had increased to 0.9565.

As with the smaller training dataset, we examined the attention weights
assigned to the unmasked motif to determine whether the model had learned
to identify the other copy of the motif. Before training, the average
attention weight assigned to the unmasked motif was 0.0600, which was
consistent with the uniform baseline. After 8 epochs, it had increased
to 0.1286, and after 12 epochs it had increased to 0.8707. By the end of
training, the model assigned nearly all of its attention weight (0.9697)
to the unmasked motif in the validation sequences.

| Training loss | Validation loss | Attention on partner motif |
|---|---|---|
| <img src="img/similarity.large.attention.loss.png"> | <img src="img/similarity.large.attention.val_loss.png"> | <img src="img/similarity.large.attention.partner_weight.png"> |

The increase in attention weight assigned to the unmasked motif coincided
with the increase in prediction accuracy, suggesting that the improvement
in prediction accuracy was related to the model learning to identify the
other copy of the motif.

<details>

```bash
python src/train.py \
    --train out/similarity.large.train.tsv \
    --val out/similarity.val.tsv \
    --test out/similarity.test.tsv \
    --model cnn \
    --epochs 20 \
    --out_prefix out/similarity.large.cnn
epoch	updates	loss	train_acc	val_loss	val_acc	val_partner_weight	val_decoy_weight	elapsed
0	0	nan	nan	1.39872	0.24025	nan	nan	0.30
1	1563	1.38672	0.25011	1.38685	0.24200	nan	nan	5.22
2	3126	1.38661	0.25156	1.38677	0.24100	nan	nan	10.07
3	4689	1.38635	0.25272	1.38620	0.26025	nan	nan	14.91
4	6252	1.38627	0.25464	1.38633	0.25675	nan	nan	19.75
5	7815	1.38613	0.25503	1.38629	0.24675	nan	nan	24.59
6	9378	1.38601	0.25853	1.38682	0.24075	nan	nan	29.49
7	10941	1.38588	0.25811	1.38685	0.25425	nan	nan	34.85
8	12504	1.38567	0.25928	1.38579	0.25475	nan	nan	39.80
9	14067	1.38569	0.25712	1.38527	0.26275	nan	nan	45.15
10	15630	1.38545	0.26089	1.38647	0.26475	nan	nan	50.53
11	17193	1.38550	0.25962	1.38515	0.25700	nan	nan	55.57
12	18756	1.38526	0.26219	1.38661	0.25425	nan	nan	60.90
13	20319	1.38500	0.26032	1.38622	0.25800	nan	nan	65.73
14	21882	1.38458	0.26145	1.38828	0.25475	nan	nan	70.57
15	23445	1.38429	0.26180	1.38759	0.25050	nan	nan	75.48
16	25008	1.38373	0.26391	1.38750	0.25725	nan	nan	80.52
17	26571	1.38324	0.26391	1.39006	0.25750	nan	nan	85.58
18	28134	1.38272	0.26578	1.38768	0.25175	nan	nan	90.50
19	29697	1.38218	0.26469	1.38809	0.26050	nan	nan	95.54
20	31260	1.38136	0.26677	1.38960	0.25825	nan	nan	100.62
Test loss: 1.3930
Test accuracy: 0.2470
Partner weight: nan
Decoy weight: nan

cat out/similarity.large.cnn.log.tsv \
| csvcut -t -c epoch,train_acc \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Training Accuracy" \
    -o img/similarity.large.cnn.train_acc.png

cat out/similarity.large.cnn.log.tsv \
| csvcut -t -c epoch,val_acc \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Validation Accuracy" \
    -o img/similarity.large.cnn.val_acc.png

python src/train.py \
    --train out/similarity.large.train.tsv \
    --val out/similarity.val.tsv \
    --test out/similarity.test.tsv \
    --model attention \
    --epochs 20 \
    --out_prefix out/similarity.large.attention
Model: attention
Device: mps
Parameters: 54,188
Training sequences: 200000
Validation sequences: 4000
Test sequences: 4000
epoch	updates	loss	train_acc	val_loss	val_acc	val_partner_weight	val_decoy_weight	elapsed
0	0	nan	nan	1.38705	0.25350	0.060022	nan	0.20
1	1563	1.38124	0.27882	1.37853	0.30125	0.060109	nan	7.53
2	3126	1.37253	0.30183	1.37593	0.30900	0.076493	nan	14.81
3	4689	1.36263	0.31718	1.35576	0.32800	0.091450	nan	21.51
4	6252	1.34772	0.33344	1.34629	0.32700	0.102270	nan	28.63
5	7815	1.33207	0.35028	1.32228	0.34550	0.114175	nan	35.04
6	9378	1.31803	0.36372	1.31130	0.36150	0.123969	nan	41.56
7	10941	1.30510	0.37654	1.30517	0.37200	0.120860	nan	48.25
8	12504	1.28888	0.39041	1.28604	0.39350	0.128628	nan	55.28
9	14067	1.25016	0.41867	1.19137	0.46325	0.184591	nan	61.93
10	15630	1.00648	0.55878	0.80945	0.66225	0.409827	nan	68.54
11	17193	0.52145	0.79309	0.27647	0.89925	0.744260	nan	75.07
12	18756	0.19956	0.93032	0.12447	0.95650	0.870678	nan	82.00
13	20319	0.10657	0.96569	0.09146	0.97075	0.913933	nan	89.17
14	21882	0.07067	0.97852	0.05625	0.98300	0.936134	nan	96.47
15	23445	0.05698	0.98298	0.04928	0.98575	0.943843	nan	103.15
16	25008	0.05195	0.98472	0.05457	0.98525	0.953252	nan	109.54
17	26571	0.04635	0.98714	0.04264	0.98975	0.959546	nan	116.00
18	28134	0.04274	0.98787	0.03845	0.98850	0.960105	nan	122.47
19	29697	0.03672	0.99001	0.04148	0.98925	0.965766	nan	128.96
20	31260	0.03579	0.99064	0.03502	0.99175	0.969747	nan	135.49
Test loss: 0.0254
Test accuracy: 0.9940
Partner weight: 0.972937
Decoy weight: nan

cat out/similarity.large.attention.log.tsv \
| csvcut -t -c epoch,train_acc \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Training Accuracy" \
    -o img/similarity.large.attention.train_acc.png

cat out/similarity.large.attention.log.tsv \
| csvcut -t -c epoch,val_acc \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Validation Accuracy" \
    -o img/similarity.large.attention.val_acc.png

cat out/similarity.large.attention.log.tsv \
| csvcut -t -c epoch,loss \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Cross-entropy loss" \
    --y_min 0 \
    --y_max 2 \
    -t "Training Loss" \
    -o img/similarity.large.attention.loss.png

cat out/similarity.large.attention.log.tsv \
| csvcut -t -c epoch,val_loss \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Cross-entropy loss" \
    --y_min 0 \
    --y_max 2 \
    -t "Validation Loss" \
    -o img/similarity.large.attention.val_loss.png

cat out/similarity.large.attention.log.tsv \
| csvcut -t -c epoch,val_partner_weight \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Attention weight" \
    --y_min 0 \
    --y_max 1 \
    -t "Attention on Partner Motif" \
    -o img/similarity.large.attention.partner_weight.png
```

</details>

| Training sequences | Model | Training accuracy | Test accuracy | Attention on partner motif (test) |
|---|---|---:|---:|---:|
| 20,000 | CNN | 0.7402 | 0.2430 | - |
| 20,000 | Attention | 0.4481 | 0.2675 | 0.0606 |
| 200,000 | CNN | 0.2668 | 0.2470 | - |
| 200,000 | Attention | 0.9906 | 0.9940 | 0.9729 |

These results illustrate two different limitations on what a model can learn.
For the CNN, the locality inductive bias limited the information available to
the model when making a prediction. Increasing the amount of training data did
not change its receptive field. For the attention model, the information needed
to make a prediction was available, but the model had to learn which positions
contained that information.

With the larger training dataset, the attention model learned to identify the
other copy of the motif without being explicitly told that similarity was a
good measure of relevance. These results were consistent with our hypothesis
that the query and key matrices would learn transformations that assigned high
relevance scores to positions with similar sequence contexts.

Since we trained both models for 20 epochs, increasing the size of the training
dataset also increased the number of gradient updates. We cannot yet
distinguish between the effects of increasing the amount of training data and
increasing the number of gradient updates.

### Association

#### Training on 200,000 sequences

For the association task, we trained both models on 200,000 sequences for 20
epochs using the same model architectures and training parameters as in the
similarity task.

After 20 epochs, the CNN's training and test accuracies were 0.3326 and
0.3040, and the attention model's were both 1.0000. While the CNN performed
slightly better than randomly guessing among the four bases, the attention
model correctly predicted every masked base in the test sequences.

| Model | Training accuracy | Validation accuracy |
|---|---|---|
| CNN | <img src="img/association.large.cnn.train_acc.png"> | <img src="img/association.large.cnn.val_acc.png"> |
| Attention | <img src="img/association.large.attention.train_acc.png"> | <img src="img/association.large.attention.val_acc.png"> |

The attention model learned the association task faster than the similarity
task. After just one epoch, the attention model correctly predicted every
masked base in the validation sequences. In contrast, it took the similarity
task 12 epochs to reach a validation accuracy of 0.9565.  After one epoch, the
average attention weights assigned to the associated and decoy motifs went from
approximately 0.06 to 0.8662 and 0.0077, and after 20 epochs they were 0.8787
and 0.0064. In the similarity task, it took 12 epochs for the average attention
weight assigned to the unmasked motif to reach a comparable value of 0.8707.

| Training loss | Validation loss |
|---|---|
| <img src="img/association.large.attention.loss.png"> | <img src="img/association.large.attention.val_loss.png"> |

| Attention on associated motif | Attention on decoy motif |
|---|---|
| <img src="img/association.large.attention.partner_weight.png"> | <img src="img/association.large.attention.decoy_weight.png"> |

<details>

```bash

python src/train.py \
    --train out/association.large.train.tsv \
    --val out/association.val.tsv \
    --test out/association.test.tsv \
    --model cnn \
    --epochs 20 \
    --out_prefix out/association.large.cnn
Model: cnn
Device: mps
Parameters: 41,900
Training sequences: 200000
Validation sequences: 4000
Test sequences: 4000
epoch	updates	loss	train_acc	val_loss	val_acc	val_partner_weight	val_decoy_weight	elapsed
0	0	nan	nan	1.39653	0.25525	nan	nan	0.29
1	1563	1.37961	0.27318	1.36701	0.28400	nan	nan	5.24
2	3126	1.35695	0.29301	1.35143	0.29875	nan	nan	10.11
3	4689	1.34663	0.30102	1.34673	0.30725	nan	nan	14.97
4	6252	1.34213	0.30444	1.34108	0.30850	nan	nan	19.83
5	7815	1.33939	0.30723	1.33884	0.30650	nan	nan	24.66
6	9378	1.33739	0.31030	1.33850	0.31600	nan	nan	29.47
7	10941	1.33609	0.31182	1.33743	0.32100	nan	nan	34.26
8	12504	1.33453	0.31300	1.33761	0.31500	nan	nan	39.17
9	14067	1.33315	0.31587	1.33814	0.31100	nan	nan	44.04
10	15630	1.33129	0.31891	1.33443	0.31025	nan	nan	642.57
11	17193	1.32998	0.31883	1.33574	0.31100	nan	nan	1640.29
12	18756	1.32861	0.32113	1.33823	0.31675	nan	nan	1645.56
13	20319	1.32747	0.32316	1.33894	0.31600	nan	nan	1761.75
14	21882	1.32655	0.32554	1.33954	0.30650	nan	nan	1767.60
15	23445	1.32540	0.32628	1.34283	0.31375	nan	nan	2677.60
16	25008	1.32415	0.32757	1.34010	0.31025	nan	nan	2686.29
17	26571	1.32306	0.32714	1.33915	0.31275	nan	nan	2697.62
18	28134	1.32236	0.33073	1.34434	0.31150	nan	nan	3625.88
19	29697	1.32098	0.33194	1.34586	0.31025	nan	nan	3640.37
20	31260	1.32032	0.33264	1.34480	0.30700	nan	nan	4580.64
Test loss: 1.3462
Test accuracy: 0.3040
Partner weight: nan
Decoy weight: nan

cat out/association.large.cnn.log.tsv \
| csvcut -t -c epoch,train_acc \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Training Accuracy" \
    -o img/association.large.cnn.train_acc.png

cat out/association.large.cnn.log.tsv \
| csvcut -t -c epoch,val_acc \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Validation Accuracy" \
    -o img/association.large.cnn.val_acc.png

python src/train.py \
    --train out/association.large.train.tsv \
    --val out/association.val.tsv \
    --test out/association.test.tsv \
    --model attention \
    --epochs 20 \
    --out_prefix out/association.large.attention
Test sequences: 4000
epoch	updates	loss	train_acc	val_loss	val_acc	val_partner_weight	val_decoy_weight	elapsed
0	0	nan	nan	1.38914	0.24600	0.059979	0.059976	0.40
1	1563	0.21508	0.88777	0.00005	1.00000	0.866211	0.007651	7.03
2	3126	0.00139	0.99968	0.00013	1.00000	0.859235	0.008749	13.74
3	4689	0.00546	0.99897	0.00002	1.00000	0.873854	0.007030	20.18
4	6252	0.00385	0.99928	0.00003	1.00000	0.869698	0.007147	26.63
5	7815	0.00280	0.99945	0.00001	1.00000	0.870192	0.007162	33.15
6	9378	0.00008	0.99999	0.00001	1.00000	0.870442	0.007121	39.76
7	10941	0.01057	0.99799	0.00300	0.99975	0.875753	0.007918	46.69
8	12504	0.00035	0.99994	0.00007	1.00000	0.877292	0.007368	53.22
9	14067	0.00001	1.00000	0.00000	1.00000	0.877567	0.007441	59.69
10	15630	0.00000	1.00000	0.00000	1.00000	0.877728	0.007328	66.26
11	17193	0.00000	1.00000	0.00000	1.00000	0.877853	0.007175	72.79
12	18756	0.00000	1.00000	0.00000	1.00000	0.878000	0.007070	79.25
13	20319	0.00000	1.00000	0.00000	1.00000	0.878124	0.006932	85.86
14	21882	0.00000	1.00000	0.00000	1.00000	0.878315	0.006789	92.48
15	23445	0.00000	1.00000	0.00000	1.00000	0.878436	0.006676	99.00
16	25008	0.00000	1.00000	0.00000	1.00000	0.878545	0.006544	105.53
17	26571	0.00000	1.00000	0.00000	1.00000	0.878528	0.006503	112.04
18	28134	0.00000	1.00000	0.00000	1.00000	0.878648	0.006441	118.58
19	29697	0.00000	1.00000	0.00000	1.00000	0.878687	0.006427	125.12
20	31260	0.00000	1.00000	0.00000	1.00000	0.878740	0.006350	131.70
Test loss: 0.0000
Test accuracy: 1.0000
Partner weight: 0.879566
Decoy weight: 0.006204

cat out/association.large.attention.log.tsv \
| csvcut -t -c epoch,train_acc \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Training Accuracy" \
    -o img/association.large.attention.train_acc.png

cat out/association.large.attention.log.tsv \
| csvcut -t -c epoch,val_acc \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Accuracy" \
    --y_min 0 \
    --y_max 1 \
    -t "Validation Accuracy" \
    -o img/association.large.attention.val_acc.png

cat out/association.large.attention.log.tsv \
| csvcut -t -c epoch,loss \
| csvformat -T \
| tail -n +2 \
| awk '$2 != "nan"' \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Cross-entropy loss" \
    --y_min 0 \
    --y_max 2 \
    -t "Training Loss" \
    -o img/association.large.attention.loss.png

cat out/association.large.attention.log.tsv \
| csvcut -t -c epoch,val_loss \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Cross-entropy loss" \
    --y_min 0 \
    --y_max 2 \
    -t "Validation Loss" \
    -o img/association.large.attention.val_loss.png

cat out/association.large.attention.log.tsv \
| csvcut -t -c epoch,val_partner_weight \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Attention weight" \
    --y_min 0 \
    --y_max 1 \
    -t "Attention on Associated Motif" \
    -o img/association.large.attention.partner_weight.png

cat out/association.large.attention.log.tsv \
| csvcut -t -c epoch,val_decoy_weight \
| csvformat -T \
| tail -n +2 \
| python src/plot_line.py \
    --line_style "o-" \
    --point_size 3 \
    -x "Epoch" \
    -y "Attention weight" \
    --y_min 0 \
    --y_max 1 \
    -t "Attention on Decoy Motif" \
    -o img/association.large.attention.decoy_weight.png
```

</details>

## Questions

1. Train the CNN with different convolutional kernel widths, keeping the
   training data the same. How does the receptive field of the CNN affect
   its ability to predict masked bases? How does this relationship differ
   between the two prediction tasks?

2. Train both models on the 20,000-sequence association dataset. Compare
   prediction accuracy and the attention weights assigned to the associated
   and decoy motifs with the results from 200,000 sequences. Did attention
   require as much training data for association as for similarity? How
   might the way we generated the motifs explain these results?

3. Examine the attention weights for several sequences from each task.
   Do the positions with the largest attention weights correspond to
   the positions you expected? Modify those positions and examine how
   the predictions change. Do the changes in the predictions support
   your interpretation of the attention weights?

## Questions


1. The CNN's receptive field limits which positions in the sequence can
   contribute to the prediction of the masked base. How do you expect the CNN's
   prediction accuracy to change as the distance between the masked motif and
   the relevant motif increases? How might this relationship differ between the
   similarity and association tasks?  Develop a hypothesis and explain your
   reasoning.

   The test output files contain a `distance` column, which records the
   distance between the two motifs, and a `correct` column, which indicates
   whether the masked base was correctly predicted (1 or 0).

   ```bash
   cat out/similarity.large.cnn.test.tsv \
   | csvcut -t -c distance,correct \
   | csvformat -T \
   | head
   distance	correct
   36	0
   74	0
   8	1
   28	0
   8	0
   50	0
   26	1
   27	1
   23	0
   ```

   Use these data to design an analysis that tests your hypothesis.
   Do the results support your hypothesis?

2. The attention model learned the association task much faster than the
   similarity task. Consider how we generated the training data for each
   task and what the model needed to learn to make accurate predictions.
   How much training data do you think is needed to learn each task?
   Develop a hypothesis and explain your reasoning.

   Generate training datasets of the sizes you think are necessary,
   train the models, and examine prediction accuracy and the attention
   weights assigned to the relevant motifs. Do the results support your
   hypothesis?
