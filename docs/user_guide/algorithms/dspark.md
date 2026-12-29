# DSpark

DSpark extends [DFlash](dflash.md) with two heads on top of the same block-parallel draft backbone: a low-rank Markov head that biases each draft position by the token before it, and a confidence head that predicts per-position acceptance probability. Pure block-parallel drafting has no dependency between tokens inside a block, so acceptance decays toward the end of the block -- the Markov head restores that dependency, and the confidence signal indicates how far a block is worth verifying. The draft model subclasses DFlash, so the architecture and training pipeline are otherwise unchanged, and it can be paired with any supported verifier. Serving uses vLLM's own `dspark` method (`"method": "dspark"` in `--speculative-config`).

## How It Works

### Markov Head

The head adds a low-rank logit bias `B = W1 @ W2` to the DFlash logits: `W1` embeds the previous block token (verifier vocabulary) into `markov_rank` dimensions and `W2` projects to the draft vocabulary. Three variants are available:

- **`vanilla` (default)**: bias from the previous token alone
- **`gated`**: bias gated by the backbone hidden state
- **`rnn`**: recurrent state carried across positions within the block

Setting `--markov-rank 0` disables the head, leaving pure DFlash drafting. It must be paired with `--no-confidence-head-with-markov`, since that option requires a Markov head.

### Confidence Head

A linear head predicts each position's acceptance probability from the backbone hidden state, concatenated with the Markov previous-token embedding when `--confidence-head-with-markov` is set. It is trained with a BCE term weighted by `--confidence-head-alpha`.

### Sample From Anchor

DSpark defaults to `sample_from_anchor: True` -- the anchor and all mask positions predict future tokens, producing `block_size` speculative tokens. See [DFlash](dflash.md#sample-from-anchor) for details.

## Key Parameters

| Parameter                       | Default   | Description                                                       |
| ------------------------------- | --------- | ----------------------------------------------------------------- |
| `--markov-rank`                 | 256       | Low-rank dimension of the Markov logit bias (0 disables the head) |
| `--markov-head-type`            | `vanilla` | Sequential head variant: `vanilla`, `gated`, or `rnn`             |
| `--enable-confidence-head`      | enabled   | Attach the per-position acceptance head                           |
| `--confidence-head-with-markov` | enabled   | Feed the Markov previous-token embedding into the confidence head |
| `--confidence-head-alpha`       | 1.0       | Weight of the confidence-head BCE term                            |

All DFlash parameters (`--block-size`, `--max-anchors`, `--num-layers`, ...) apply unchanged.

## MTP-style anchor fusion

Use `--mtp-anchor-fusion` with DSpark and `sample_from_anchor=True`. For anchor index `a`, take the cached pre-norm final verifier state at `a - 1` and apply the frozen verifier final norm. The state at `a` supplies the training target and must never be an input to this branch. At document starts and padding the original embedding is retained.

The anchor becomes `e + eh_proj(cat(enorm(e), hnorm(previous)))`. Both RMSNorms are trainable. The bias-free projection starts at zero. MASK embeddings and context features stay unchanged. This trains a residual input projection without loading a native MTP decoder. The same computation is required in the serving model before running the draft backbone.

For an existing B7 draft, replace `--draft-config` with `--from-pretrained /path/to/b7`, add `--mtp-anchor-fusion` and choose a fresh `--save-path`. For a fresh draft, keep `--draft-config` and add the flag. Saved fusion checkpoints restore the branch automatically. Rank 0 logs `DSpark MTP anchor fusion enabled`.

Start with all seven positions supervised and compare against a baseline continued from the same checkpoint, using a separate output directory for each run. Keep the data order, learning rate, update budget and loss schedule fixed. Track first-position accuracy and greedy EAL on the same validation anchors.

## Grouped position loss

For DSpark with `sample_from_anchor=True`, add these options to a B7 training run to allocate 45% of the prediction loss weight to the first token and 55% to the remaining six positions.

```bash
--block-size 7 \
  --dflash-decay-gamma 3 \
  --per-position-loss-weight grouped \
  --loss-group-sizes 1 6 \
  --loss-group-weights 45 55
```

Group sizes must sum to the block size. Relative weights are normalized, so `45 55` and `0.45 0.55` are equivalent. For three groups, try sizes `1 3 3` with weights `45 40 15`, or sizes `1 2 4` with weights `45 35 20`. Optionally pass one positive `--loss-group-gammas` value per group to override the shared gamma within groups.

Each group uses exponential decay from its first position. The full block retains the total weight of the original exponential schedule at `--dflash-decay-gamma`. Masked slots contribute zero without redistributing their weights. Confidence BCE and acceptance metrics keep their existing definitions. Compare first-position greedy accuracy and EAL against a fixed-decay run with the same initialization and training budget.

## Pretrained Models

Pretrained DSpark speculator models are available on HuggingFace from the [RedHatAI speculator models collection](https://huggingface.co/collections/RedHatAI/speculator-models):

| Verifier              | Speculator                                                                                                        |
| --------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `zai-org/GLM-5.2-FP8` | [`RedHatAI/GLM-5.2-speculator.dspark-preview`](https://huggingface.co/RedHatAI/GLM-5.2-speculator.dspark-preview) |

To train your own, see `examples/train/dspark_qwen3_0_6b_sharegpt_online.sh`.

## Research & Citation

DSpark is based on research from DeepSeek: [arXiv Paper](https://arxiv.org/abs/2607.05147)

```bibtex
@article{cheng2026dspark,
  title={DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation},
  author={Cheng, Xin and Yu, Xingkai and Shao, Chenze and Li, Jiashi and Xiong, Yunfan and Qian, Yi and Zhu, Jiaqi and Ma, Shirong and Zhang, Xiaokang and Ye, Jiasheng and others},
  journal={arXiv preprint arXiv:2607.05147},
  year={2026}
}
```

## See Also

- [DFlash](dflash.md) -- The base algorithm DSpark extends
- [Train a Speculator](../tutorials/train.md) -- Step-by-step training guide (select DSpark, then online or offline)
