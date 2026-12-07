<div align="center">

# Llama 2 from Scratch

**A PyTorch study of decoder-only Transformers and token-by-token generation.**

</div>

> **Problem.** How does a decoder turn a prompt into its next token, and which work can it reuse as the sequence grows?
>
> **Approach.** Build the decoder pieces explicitly in PyTorch to follow the flow from embeddings through rotary attention, cached keys and values, and SwiGLU-style feed-forward layers to vocabulary scores.
>
> **Evidence.** RMSNorm, rotary embedding application, key/value head expansion, and the isolated top-p sampler passed small CPU checks. Full text generation remains unfinished.

<div align="center">

[Decoder design](#decoder-design) · [Try a component](#try-a-component) · [Repository guide](#repository-guide) · [Open work](#open-work)

</div>

## Decoder design

The diagram shows the intended generation path. The current model code expects one token per forward call and sketches a cache per attention layer.

```mermaid
flowchart TD
    P["Prompt text"] --> T["SentencePiece token IDs"]
    T --> E["Token embedding"]
    E --> A["RMSNorm → query, key, and value projections"]
    A --> R["Apply RoPE to queries and keys"]
    R --> H["Attention over current and cached positions"]
    K["Per-layer key/value cache"] <--> H
    H --> F["Residual connection → RMSNorm → gated feed-forward"]
    F --> O["Final RMSNorm and vocabulary projection"]
    O --> S["Greedy selection or top-p sampling"]
    S --> T
    classDef modelBlock fill:#e0e7ff,stroke:#4f46e5,color:#1e1b4b
    classDef generation fill:#cffafe,stroke:#0891b2,color:#164e63
    classDef cache fill:#fef3c7,stroke:#b45309,color:#451a03
    class E,A,R,H,F,O modelBlock
    class P,T,S generation
    class K cache
```

| Concept | Role in the design |
| --- | --- |
| **RMSNorm** | Rescales activations using their root mean square before attention and the feed-forward layer. |
| **RoPE** | Rotates query and key components according to their position. |
| **Grouped-query attention** | Lets several query heads share each key/value head. Multi-query attention is the one-key/value-head case. Meta used grouped-query attention in the larger Llama 2 variants. |
| **SwiGLU** | Multiplies a SiLU-activated projection by a second projection before mapping back to the model width. |
| **Top-p sampling** | Samples from the highest-probability tokens needed to reach a cumulative probability threshold. |

## Try a component

With PyTorch installed, run this from the repository root in Python. Three key/value heads expand to six for an attention operation with two query heads per group. No weights or GPU are needed.

```python
import torch

from model import RMSNorm, repeat_kv

values = torch.arange(1, 25, dtype=torch.float32).reshape(1, 2, 3, 4)
normalized = RMSNorm(4)(values)
torch.testing.assert_close(normalized.square().mean(dim=-1), torch.ones(1, 2, 3))

expanded = repeat_kv(values, 2)
torch.testing.assert_close(expanded[:, :, ::2], values)
torch.testing.assert_close(expanded[:, :, 1::2], values)
assert expanded.shape == (1, 2, 6, 4)
print("RMSNorm and key/value head expansion passed on CPU")
```

## Repository guide

| File | What to inspect |
| --- | --- |
| [model.py](model.py) | Model dimensions, rotary helpers, key/value head expansion, and the decoder blocks. |
| [inference.py](inference.py) | Draft checkpoint and SentencePiece loading, decoding loop, and top-p sampling. |
| [Handwritten notes](LLaMa2.pdf) | Three pages on gated feed-forward layers and decoding strategies, including temperature, top-k, and top-p. |
| [Llama 2 paper](https://arxiv.org/abs/2307.09288) | Original model family, architecture, and evaluation by Meta. |

## Open work

- **Model assembly.** A tiny CPU `Transformer` fails during attention initialization because the head dimension uses an unset attribute. The rotary frequency builder also calls `torch.arrange`, and the feed-forward constructor passes a floating-point layer width.
- **Checkpoint loading and generation.** The loader and completion loop are drafts. For example, a direct call to `text_completion` with a prompt list reaches an undefined `prompts` name. The repository has no checkpoint, tokenizer model, or saved end-to-end generation result.
- **Training and benchmarks.** The repository contains model and decoding code for study. It has no training pipeline or measured accuracy, speed, or checkpoint-compatibility result.
