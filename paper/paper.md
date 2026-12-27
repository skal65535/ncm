Results and conclusion from [SNCM v4](sncm.pdf). The full source is [main.tex](main.tex) with [supplement.tex](supplement.tex).

# 4.4 Can a richer concept replace a Transformer pass?

During reconstruction, the tokenizer sees the entire target sentence before it chooses its codes. A generator faces a harder problem. It must predict those codes from the source and its own earlier predictions. **A finer representation saves work only if the generator can predict the extra detail.**

On XSum, we started with a nine-level baseline that selects one code per position and updates its codebooks by exponential moving average (EMA). Replacing the fine codes with single atoms whose weights can vary raised greedy ROUGE-1 from 11.52 to 13.85. A simpler alternative, varying EMA codebook size by level and reviving unused entries away from the root, reached 12.08. Could we use the extra capacity of sparse codes to remove entire levels?

The number of levels $K$ determines how many times the Transformer runs. The number of atoms $s$ determines how many dictionary entries describe a position at a sparse level. A small prediction head selects the atoms in sequence, reusing the hidden state from one Transformer pass.

## What changes when we shorten the hierarchy?

On XSum, reducing the baseline from nine levels to six lowered greedy ROUGE-1 from 11.52 to 10.77. At the same six-level depth, using two atoms at each fine position raised the score to 15.90.

**XSum, 256 articles.** Greedy scores are averaged over three seeds except for the six-level EMA control, which uses one. Times measure generator rollout on Apple MPS and exclude the article encoder.

| Representation | Passes | ROUGE-1 | ROUGE-2 | ms/summary |
|:---|---:|---:|---:|---:|
| EMA | 9 | 11.52 | 1.60 | 12.2 |
| EMA | 6 | 10.77 | 1.34 | 8.2 |
| SNCM, two atoms | 6 | 15.90 | 1.48 | 8.4 |
| SNCM, four atoms | 5 | 16.83 | 1.82 | 7.2 |

The six-level comparison illustrates the cost of the extra detail. Sparse prediction added 0.2 ms per summary at fixed depth. Removing three Transformer passes saved 4.0 ms in the EMA model. This difference explains why a more elaborate prediction head can reduce total generation time.

## Which details should the generator predict together?

The first atom explains part of the residual. Its identity changes what remains for the second atom to explain. We therefore condition the second prediction on the first. In the nine-level XSum experiment, this change raised second-atom accuracy by 3.2 percentage points. We also limited the cosine similarity of atom pairs to 0.60 to discourage nearly redundant selections.

With four atoms, three coarse EMA levels followed by two sparse levels gave the highest mean greedy ROUGE-2 among the three-seed runs. Removing another coarse level reduced rollout time to 5.8 ms, but greedy ROUGE-2 fell to 1.30 in the single-seed run. Appendices A–D detail the controls and timing measurements. How much of a sentence must the coarse levels establish before sparse refinement begins?

# 4.5 Where translation lost information

We trained standalone French-to-English translators on 4.5 million WMT14 sentence pairs. Each model reads French tokens through a learned embedding table and generates an English sequence of up to 64 positions. Each generator has 12 Transformer layers. The translators use no external language model at inference.

**The tokenizer with the highest reconstruction accuracy produced the weakest translations.** The seven-level model reconstructed 97.26% of target tokens. When we let each model generate its own codes, the seven-level model trailed the eleven-level EMA baseline by 3.59 BLEU.

| Model | Token accuracy | Cased BLEU | ms/sentence |
|:---|---:|---:|---:|
| EMA, 11 levels | 93.90% | 20.96 | 4.23 |
| SNCM, 7 levels, four atoms | 97.26% | 17.37 | 2.83$^*$ |
| SNCM, 8 levels, two atoms | 96.80% | 21.25 | 3.14 |

We report the best unguided soft decoding setting for each model. BLEU covers all 3,003 sentences in *newstest2014*, before temperature calibration and duplicate removal. We timed unguided inference on an L40S. $^*$For the seven-level model, the timed run used soft decisions throughout (16.48 BLEU). Keeping the first decision hard gave the reported 17.37 BLEU. The seven-level model trained for 60,000 steps. The other models trained for 50,000.

## Locating the error

On a diagnostic subset of 256 sentences, we supplied the generator with the correct codes from the target sentence and progressively asked it to predict more levels itself. This lets us measure where errors first become costly.

Predicting the continuous mixing weights while providing the correct atoms cost just 0.17 BLEU. Asking the generator to predict the first sparse level cost 32.24 BLEU at that step of the experiment. Errors in the preceding coarse levels accounted for a further 28.23 BLEU. The five coarse levels alone reconstructed only 58.9% of the tokens. Adding the first sparse level raised accuracy by 30.5 percentage points. The generator had to predict much of the missing detail in a single pass.

## Restoring a coarse level

We gave the model six coarse levels instead of five. We also reduced the fine dictionaries from 4,096 to 2,048 entries, used two atoms instead of four, and weighted training loss by the number of positions at each level.

The revised model gave up 0.46 percentage points of reconstruction accuracy relative to the seven-level model and gained 3.88 BLEU. It also translated faster than the eleven-level baseline. Because we changed several features together, this comparison establishes the performance of the combined design. The contribution of each change remains open. Figure 4 shows the diagnostic and learning curves.

# 4.6 What decoding adds

We next held the French-to-English checkpoints fixed. This separates the benefit of changing the hierarchy from the gains available when decoding a trained model.

## One translation per source

A hard decision selects one dictionary entry. A soft decision averages embeddings according to their predicted probabilities. For the eleven-level EMA model, keeping the first decision hard and averaging subsequent decisions raised BLEU from 17.72 to 20.96. For the eight-level SNCM model, averaging from the first level worked best.

In a separate Apple MPS sweep, the initial soft scores were 20.95 for EMA and 21.31 for SNCM. We calibrated the temperatures on 512 sentences from *newstest2013*. For SNCM, we used 0.85 on the EMA levels and 0.70 on the sparse levels. This raised SNCM to 21.63 BLEU. We then collapsed runs of identical tokens in the output. For the guided run we returned to the original SNCM temperatures (1.00 and 0.50) and kept duplicate removal. All scores are cased BLEU on the full *newstest2014* set.

| Decoding condition | EMA, 11 levels | SNCM, 8 levels |
|:---|---:|---:|
| Hard decisions (L40S) | 17.72 | 17.81 |
| Initial soft decisions (L40S) | 20.96 | 21.25 |
| Initial soft decisions (MPS) | 20.95 | 21.31 |
| Calibrated, duplicates removed (MPS) | 20.97 | 21.82 |
| Guidance 0.25, duplicates removed (MPS) | 21.33 | 22.34 |

Classifier-free guidance strengthens predictions that become more likely when the French source is present. With guidance, the difference reached 1.01 BLEU. The corresponding chrF++ scores were 47.74 for EMA and 49.19 for SNCM. The 1.01-point gap includes the effect of decoding choices. Under hard decisions, the gap was 0.09.

## Several translations per source

A faster generator can spend the time it saves on alternative translations. We sampled the first three levels to generate a set of alternatives. Minimum Bayes risk (MBR) decoding then selects the candidate with the lowest estimated loss against the other translations. With eight candidates and guidance, SNCM reached 22.86 BLEU on the full test set.

We measured the time trade-off separately on 512 sentences using Apple MPS. With guidance, eight SNCM candidates took 337.4 ms per sentence and six EMA candidates took 342.9 ms. At these similar latencies, SNCM scored 0.95 BLEU higher. These timings include candidate selection and should be compared within this experiment.

# 4.7 Does the translation result transfer?

We evaluated the eight-level SNCM and eleven-level EMA French-to-English models on 5,509 additional sentences without retuning them. We used one translation per source, with duplicate removal and no classifier-free guidance. BLEU measures word-sequence overlap with reference translations. The chrF++ score also accounts for matches within words.

**SNCM had higher chrF++ on all three sets. The BLEU result depended on the domain.** The largest BLEU gain appeared on FLORES-200. On OPUS-100, the two BLEU scores differed by just 0.05 points, favoring EMA.

| Test set | Sentences | EMA BLEU | SNCM BLEU | EMA chrF++ | SNCM chrF++ |
|:---|---:|---:|---:|---:|---:|
| FLORES-200 | 2,009 | 24.38 | 25.65 | 50.10 | 51.76 |
| WMT15 | 1,500 | 22.39 | 23.08 | 46.13 | 47.34 |
| OPUS-100 | 2,000 | 18.44 | 18.39 | 42.00 | 42.59 |

For WMT15, the corpus gain of 0.69 BLEU corresponds to a mean sentence gain of 0.19. The interval for that mean includes zero (Appendix H).

Duplicate removal illustrates why the distinction matters. It improved BLEU by 1.02 points on FLORES-200 but reduced it by 0.34 points on OPUS-100. Dialogue can contain deliberate repetition, so a rule that improves prose can damage a subtitle.

## Reference overlap and language-model likelihood

BLEU and chrF++ measure overlap with a reference translation. We also measured how probable the generated English was under GPT-2 Medium. Lower perplexity means the scoring model assigned higher probability to the text. It does not establish that the translation preserved the source meaning.

Under single-output decoding, EMA had lower perplexity on all three sets. The difference was small on FLORES-200 (167 for EMA and 169 for SNCM) and larger on OPUS-100 (187 and 208). On OPUS-100, SNCM therefore improved character overlap while producing English that the external scorer found less likely.

Candidate selection changed the comparison on a 512-sentence FLORES-200 subset. With eight SNCM candidates and six EMA candidates, SNCM achieved higher BLEU (25.39 versus 24.21) and lower perplexity (171.5 versus 181.6). These results compare the two systems on that subset. They cannot establish the effect of reranking on the full 2,009 sentences.

# 4.8 A smaller-scale distillation follow-up

After the experiments above, we tested whether OPUS-MT teacher translations could improve a smaller SNCM student. This pilot used 99,536 retained WMT14 French-to-English training pairs, rather than the 4.5 million pairs used in the standalone comparison. We also reduced the English output layer from 151,680 rows to 32,768. The seed 43 student was selected by validation BLEU from two seeds.

On the same 3,003-sentence *newstest2014* set used by the earlier experiments, the full seed 43 model scored 24.067 BLEU and 50.069 chrF++; the compact output-layer model scored 24.057 BLEU and 50.079 chrF++. The reported original baseline scored 21.872 BLEU and 48.632 chrF++. The full student therefore gained 2.195 BLEU over that baseline, with a paired-bootstrap 95% interval of +1.830 to +2.533. Pruning changed 172 predictions, with nearly unchanged aggregate scores. The compact ONNX graph occupied 236.9 MB.

These results are a follow-up pilot, not a replacement for the 4.5-million-pair comparison. They use a much smaller training set and teacher-generated targets, and *newstest2014* had already been used in earlier experiments. They therefore do not establish an independent test-set gain or isolate the effects of distillation and output-layer pruning. See [the experiment record](../benchmarks/fren/SCALE.md#seed-43-test-evaluation) for commands and further diagnostics.

# 4.9 Summarization changes the trade-off

The smaller XSum experiments favored a five-level sparse model. When we scaled the generators to approximately 100 million parameters, the nine-level EMA model pulled ahead on reference overlap. On 256 articles, it scored 18.87 ROUGE-L against 17.62 for five-level SNCM. SNCM still generated summaries 1.62 times as fast end to end.

## How much weight should the coarse levels receive?

We tested a six-level model with four coarse levels and two sparse levels, each using two atoms per position. We first reused the translation settings. During tokenizer training, we dropped fine levels with probability 0.50. During generator training, we weighted each level in proportion to its number of positions. Together these choices ask the coarse levels to carry substantial information while assigning them relatively little weight in the generator loss.

We reduced dropout to 0.15 and weighted levels by the square root of their position count. On 1,000 held-out XSum articles, ROUGE-1 rose from 22.81 to 24.56 and perplexity fell from 235.1 to 172.7. Both settings changed together.

**Held-out summarization results.** Each dataset uses 1,000 articles and soft decoding at 0.70 for EMA levels and 0.50 for sparse levels. Higher ROUGE and lower GPT-2 Medium perplexity are preferable. Perplexities are rounded.

| Dataset and model | ROUGE-1 | ROUGE-2 | ROUGE-L | Perplexity |
|:---|---:|---:|---:|---:|
| XSum, EMA | 26.08 | 6.32 | 20.91 | 227 |
| XSum, revised SNCM | 24.56 | 5.94 | 20.12 | 173 |
| CNN/DailyMail, EMA | 17.24 | 2.31 | 12.91 | 169 |
| CNN/DailyMail, SNCM | 16.35 | 1.96 | 12.41 | 207 |

In a separate Apple MPS benchmark, SNCM generated summaries 1.43 times as fast end to end at batch size one. It also achieved lower perplexity. EMA retained higher scores on all three ROUGE measures. The estimated ROUGE-2 difference was $-0.39$ points. Its 95% paired bootstrap interval ($-0.88$ to $+0.04$) includes zero and also allows for a loss of nearly a point (Appendix H).

## Longer summaries

We trained both models from scratch on CNN/DailyMail using the revised settings. SNCM reconstructed more tokens correctly (98.21% versus 96.37%) and generated summaries 1.38 times as fast end to end at batch size 16. Here EMA achieved both higher ROUGE and lower perplexity. Better reconstruction again failed to predict the quality of generated text.

# 4.10 Where additional atoms stop helping

The remaining experiments help distinguish two reasons a shorter hierarchy can fail. The baseline may already reconstruct almost every token, leaving little room for a richer code. Alternatively, the generator may struggle to predict the extra detail that the tokenizer can represent.

## When the baseline already reconstructs the input

On Large TinyStories, the EMA tokenizer already reconstructed 99.68% of tokens. A hybrid with 2,048 entries per fine dictionary raised accuracy to 99.93%. At sampling temperature 1.0, GPT-2 Medium perplexity rose from 225.7 to 300.3. On this task, we would retain the simpler EMA model.

## When the task requires precise structure

In the Python code generation experiment, two atoms improved greedy BLEU from 9.82 to 10.84 and reduced word repetition from 18.4% to 4.9%. Four atoms raised reconstruction accuracy again, yet BLEU fell to 6.97. Even the two-atom model produced parseable Python in just 1.0% of cases, compared with 1.5% for EMA. A plausible function header is a poor measure of a complete program.

Table 9 reports the full comparison. German-to-English translation gives a related caution. With a larger target vocabulary and a pretrained source encoder, the five-level sparse model improved greedy chrF++ from 13.04 to 14.30 but scored lower on BLEU. Changing both the vocabulary and the encoder leaves their individual effects unresolved.

# 5 Conclusion

A coarse-to-fine generator can save time by selecting several dictionary atoms from a single Transformer state. The practical limit is how much information the generator can reliably predict at each level. The seven-level French-to-English model made this limit visible. Restoring one coarse pass improved translation even though reconstruction accuracy fell.

For a new task, we would begin with an EMA baseline and measure both reconstruction and free-running generation. If considerable reconstruction error remains, we would test two atoms on the final levels and measure end-to-end latency at the intended batch size. Before removing another pass, we would check where generation errors first accumulate.

The most useful next experiment is to vary the number of coarse levels while holding the sparse dictionaries, training loss and decoding procedure fixed. On longer summaries, this would test whether an additional coarse pass recovers reference coverage and how much of the speed advantage it costs.
