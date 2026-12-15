# Attention and Transformers

CNNs incorporate information from neighboring positions, but not all relevant
information is local. Attention relaxes this assumption by allowing the model
to learn which positions are relevant to one another and what information
should be shared between them. We explore how attention learns different types
of relationships through masked prediction tasks on synthetic DNA sequences. We
then build on attention to introduce the components of a transformer and
examine how each component affects what a model can learn.

## Lectures

- [Attention](./attention.md)
    - Locality and inductive biases
    - Queries, keys, values, and scaled dot-product attention
    - Computing attention by hand
    - Learning similarity and associations through masked prediction
    - Training set size and model generalization
    - Examining what attention learns during training
- [Transformers](./transformers.md)
    - Multi-head attention
    - Positional embeddings
    - Feed-forward networks
    - Residual connections and layer normalization
    - Stacking transformer blocks
    - Learning multiple, positional, and sequential relationships

## Reading

### Animal communication

- Schäfer-Zimmermann et al. 2026. animal2vec and MeerKAT: a self-supervised
  transformer for rare-event raw audio input. *Methods in Ecology and
  Evolution*. Using transformers to learn representations of animal calls.
- Sharma et al. 2024 (see Week 2). Combinatorial coda structure in sperm
  whales.

### Genetics

- Avsec et al. 2021. Effective gene expression prediction from sequence by
  integrating long-range interactions. *Nature Methods* 18:1196-1203.
  Enformer combines convolution and attention to learn relationships
  between distant genomic regions.
- Dalla-Torre et al. 2025. Nucleotide Transformer: building and evaluating
  robust foundation models for human genomics. *Nature Methods* 22:287-297.
  Learning genomic sequence representations through masked prediction
  with transformers.
