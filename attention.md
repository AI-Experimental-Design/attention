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

One way to think about attention is that it separates two jobs performed by a
convolutional kernel. A kernel learns both what information to extract from
neighboring positions and how to combine that information based on their
relative positions. Attention separates these decisions. The value matrix is
most similar to a convolutional kernel in that it learns what information to
extract from a position. The query and key matrices introduce a new capability,
allowing the model to learn how relevant that information is to another
position. Rather than using a fixed set of weights to combine information from
neighboring positions, attention computes these weights based on the input
itself. In both cases, the model learns what information is useful, but
attention also learns where to look for that information and how much of it to
incorporate.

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

Combining the dot product, scaling, and softmax, we can compute the weight
assigned to position $j$ when determining the representation of position $i$.

$$a_{ij} = \frac{e^{q_i \cdot k_j / \sqrt{d_k}}}
{\sum_{m=1}^{n} e^{q_i \cdot k_m / \sqrt{d_k}}}$$

These weights are called attention weights, and this approach to computing
them is called scaled dot-product attention. Unlike the query and key
matrices, attention weights are not learned parameters. They are computed
from the input using learned parameters and can change from one position
to another and from one input to another.

### Extracting and combining information: Values

We now have a way to determine how much information each position should
contribute to the representation of the current position. The next question is
what information each position should contribute.

As with queries and keys, we learn a transformation of the representation at
each position. We call the output of this transformation the value
($v_i = W_Vh_i$), where $W_V$ is another learned weight matrix.

The key and the value serve different purposes. The key contains features
that help other positions determine whether a position is relevant, while
the value contains the information that is shared with those positions.
The features that make a position relevant are not necessarily the same
features that we want to incorporate into another position's representation.

To combine the information from across the sequence, we multiply the value at
each position by its attention weight and sum the results.

$$o_i = \sum_{j=1}^{n} a_{ij}v_j$$

Since the attention weights sum to 1, the output is a weighted average of
the value vectors. Positions with larger attention weights contribute more
of their value vectors to the output, while positions with smaller attention
weights contribute less.

We repeat this process for every position in the sequence, producing a new
set of representations that incorporate context from across the input.

### Putting it all together

For each position in the input, we apply three learned transformations to
its representation.

| Matrix | Output | Purpose |
|---|---|---|
| $W_Q$ | Query ($q_i$) | What is this position looking for? |
| $W_K$ | Key ($k_i$) | What makes this position relevant to other positions? |
| $W_V$ | Value ($v_i$) | What information should this position share? |

We compare the query at each position with the keys at every position, use
softmax to convert the relevance scores into attention weights, and compute
a weighted sum of the values.

All three matrices are learned through gradient descent, just as we learned
the weights of a neural network or the kernels of a CNN. We do not need to
provide training data that explicitly tells the model which positions are
relevant to one another or what information they should share. We only need
a task where incorporating the right information from other positions
improves the model's predictions.

One way to think about attention is that it separates two jobs performed by a
convolutional kernel. A kernel learns both what information to extract from
neighboring positions and how to combine that information based on their
relative positions. Attention separates these decisions. The value matrix is
most similar to a convolutional kernel in that it learns what information to
extract from a position. The query and key matrices allow the model to
determine how relevant that information is to another position.

Rather than using a fixed set of weights to combine information from
neighboring positions, attention computes these weights based on the input
itself.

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

In the example above, we defined the query, key, and value matrices ourselves.
In practice, we want the model to learn these matrices. To do that, we need
a task where learning which positions are relevant to one another improves
the model's predictions.

As we saw in the embeddings module, one way to learn from sequences is to
mask part of the input and ask the model to predict what was masked. The model
must learn to use the context of the masked position to make its prediction.

Here we will construct a dataset where the context needed to make a prediction
may be far away from the masked position.

We will generate random DNA sequences and insert two copies of a randomly
generated motif into each sequence. We will then mask one base in one of the
copies and ask the model to predict the masked base.

For example, suppose we generated the following sequence, where the two
copies of the motif are separated by a random sequence.

    ... GATTCA .................... GATTCA ...

After masking one base in the second copy, the input to the model would be

    ... GATTCA .................... GA?TCA ...

The model needs to predict that the masked base is T.

Since we generate a new random motif for each sequence, the model cannot
simply learn which base typically occurs at a particular position in a
particular motif. Instead, it needs to learn to find the other copy of the
motif and use information from that copy to make its prediction.

This is a task where we know which positions contain the information needed
to make a prediction. However, we will not provide this information to the
model. We will only provide the masked sequence and the base that was masked.

## Questions

1. In the attention by hand example, compute the attention outputs at
   positions 2 and 3.

2. Repeat the calculation for position 1 without scaling the dot products
   before applying softmax. How does this change the attention weights and
   the attention output?

3. How would you change the query and key matrices in the by-hand example
   so that the relevance of position 1 to position 2 is different from the
   relevance of position 2 to position 1?

4. How does the accuracy of the CNN change as the distance between the two
   copies of the motif increases? How does this relate to the receptive field
   of the CNN?

5. Examine the attention weights for several masked positions. Does the
   model consistently attend to the corresponding position in the unmasked
   copy of the motif? Modify that base and examine how the prediction changes.

6. We have discussed several inductive biases in this module. What inductive
   biases does attention still have? How might those biases help or limit
   the model?
