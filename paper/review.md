# Editorial review of SNCM v3

Historical review of revision f8f6ffc. The [initial proposal](proposed-results.pdf) predates the reporting corrections in [v4](sncm.pdf) and the [updated excerpt](paper.md).

## Lead with the failed translator

The seven-level translator is the paper's clearest explanation of the problem. It has the best tokenizer in Table 11 and the weakest translations. Adding one coarse pass lowers reconstruction accuracy slightly and raises BLEU by 3.88 points. That reversal gives readers a reason to care about the diagnostic experiment in Figure 4.

The current paper introduces the reversal after a long training specification, a figure caption that gives away the answer, and a discussion of soft decoding. I would put the result first, explain the diagnostic intervention next, and then describe the changes it motivated. Keep the two translation comparisons separate. Seven versus eight levels explains how the design evolved. Eight versus eleven tests it against the baseline.

## Proposed edit map

The draft replaces the prose from §4.4 through §5. It is an excerpt for review. Keep the earlier motivation, citations and method definitions when integrating it into [main.tex](main.tex).

| Current PDF | Reading problem | Proposed change |
| --- | --- | --- |
| pp. 9–12, §§4.4–4.6 | The reader encounters three separate arguments about when sparsity works before seeing the cost of a pass. | Start with the six-level comparison at fixed depth. Keep the three-seed XSum rows together. Move gradient details and the full EMA ablation grid to an appendix. |
| pp. 13–16, §4.7 | Table 7 appears after §4.7 begins. Table 10 arrives after the next translation section begins. | Place the small speed table beside the XSum result. Keep Figure 3a there. Put Figure 3b with the sampling ablations. Move the larger XSum comparison to the start of the summarization discussion. |
| pp. 15–18, §4.8 | Training, model selection, calibration and reranking compete for attention. | Use separate sections for the hierarchy and the decoder. Place Figure 4a after the substitution experiment. Retain the learning curves in the supplement. |
| pp. 18–19, §4.9 | Table 12 switches between BLEU and ROUGE in one column and introduces tiers in order 2, 1, 3. | Give each metric its own column. Keep transfer results next to translation. Compare both summarization datasets at the same temperature. |
| pp. 20–21, §5 | The conclusion repeats the numerical results and introduces several new directions. | End with a decision procedure and one experiment that could test the proposed explanation. |

## Checks before publication

- **Define the reported contrast.** Table 11 reports 21.79 vs. 21.12 with guidance. The calibrated comparison with duplicate removal reports 22.34 vs. 21.33. Both are useful. Label the decoding conditions wherever either pair appears. Reconcile the initial unguided SNCM score of 21.25 in Table 11 with the calibration paragraph's starting value of 21.31.
- **Label the timing protocol.** Table 10 lists 111.1 ms end to end and 152.8 ms for the generator alone for XSum EMA. Explain the measurement setups or correct the labels before presenting these as a breakdown. The draft uses the reported end-to-end ratio. Keep full-set BLEU separate from the 512-sentence MPS timing comparison.
- **Identify the statistic behind each uncertainty estimate.** The [translation evaluator](../scripts/eval_wmt14_fren_ood_control.py#L234-L260) reports corpus deltas but bootstraps mean sentence-level differences. A reader could interpret Table 12 as providing uncertainty on the corpus differences. Label the two quantities explicitly or resample and recompute corpus scores.
- **Report the resolution of the bootstrap.** The [summarization](../evaluation/summarization.py#L64-L87) and translation routines double the smaller empirical tail proportion. With 1,000 resamples the smallest positive result is 0.002. Zero observed tail events cannot justify the printed precision of *p* < 0.0001. Prefer the paired intervals for the statistic tested. For XSum, *p* = 0.086 does not demonstrate equivalence. Name the metric for each interval or test.
- **Qualify causal claims.** The German-to-English comparison changes both vocabulary and encoder. The French-to-English redesign changes several model and training choices together. The summarization intervention changes both dropout and loss weighting. Present these as comparisons of configurations. Treat a vocabulary threshold and the benefit of another coarse level as hypotheses.
- **Retain the negative results.** Keep greedy and sampled decoding separate. Table 8 gives lower greedy perplexity to EMA on XSum. The sampling result with deterministic later atoms belongs in its own comparison. Keep Python parse rates alongside BLEU. They tell different stories.

## Suggested replacement for the abstract's closing paragraph

Sparse concepts let a generator predict several dictionary entries in one Transformer pass. On WMT14 French-to-English translation, an eight-pass model translated a sentence in 3.14 ms on an L40S, compared with 4.23 ms for an eleven-pass baseline. With calibrated decoding, duplicate removal and light guidance, the models scored 22.34 and 21.33 BLEU, respectively. On held-out news summarization, the shorter models also reduced latency, although the deeper baseline retained higher ROUGE scores. The central design question is how much information the generator can reliably predict at each pass.

## Material to preserve in the supplement

Keep the complete results of Tables 6–12, exact level schedules, training budgets, checkpoint identifiers and citations. Include the TinyStories utilization probes, the straight-through estimator derivation, slot truncation, deterministic tail sampling, memory measurements, the decoder fine-tuning experiment and domain-specific decoding sweeps. Use descriptive model names in the main text and map them to checkpoint identifiers in the supplement.
