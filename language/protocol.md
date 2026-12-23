# Frozen language-model experiments

Plan recorded before the first score run. This is exploratory research.

* WikiText-2 raw. Score the first four sentences of filtered paragraphs by summed causal log likelihood over all 24 permutations. The source order has index zero. Use 48 validation paragraphs to calibrate one coefficient per model and 192 test paragraphs for evaluation. Use all 120 orders for 40 further five-sentence paragraphs from distinct test articles. Paragraphs are disjoint across the two test panels, articles may overlap. The goal is recovery of the observed order, which may not be the only coherent order.
* SST-2. Use 128 balanced validation queries, each with four fresh training examples, two per class. Encode the two classes as A and B in both mappings. Evaluate all 24 orders and all ordered two-example subsets using the restricted A/B conditional probability. The gold sentiment is invariant under demonstration reordering. The two-shot comparison is secondary and uses only balanced pairs. Check mapping use by comparing to swapping the mapping without changing the examples.
* Decompose each full score vector over permutations into mean, arbitrary additive item-by-slot terms, centered signed area and orthogonal remainder. Test exact area removal on full orbits. For paragraphs test an independently evaluated area direction from two-sentence likelihoods, fitted on validation only. Include a position-independent nearest-neighbor transition control. For five sentences also remove arbitrary position-dependent neighbor interactions. No claim that the Gaussian asymptotics apply to discrete prompts.
* Planned models are Pythia-160m, Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, subject to local compute. All are frozen. No task fine-tuning or generated answers. Bootstrap articles on WikiText and queries on SST-2. Treat additional probes motivated by the data separately.

## Follow-up comparisons

After seeing Pythia and the four-sentence Qwen panel, test (i) the cyclic reversal identity on all four-sentence orbits, (ii) the change in rank with the transferred pair component subtracted or restored to the remaining score, (iii) a norm-matched negative control using all nonidentity relabelings of the blocks, (iv) calibration on the smaller model's pair scores as a predictor of another model's area, and (v) a nested observation. In the last task compare the independent likelihoods of each pair in both orders with the two complete paragraphs that differ only by exchanging that pair. The other sentences stay in their original slots. Compare accuracy and the binary log loss. These are supplementary diagnostic comparisons. They use the same frozen scores.

## Out-of-domain check

After WikiText four-sentence results on Pythia and Qwen, add 128 four-sentence abstracts from ACL 2025 long papers with clean sentence boundaries. Freeze the WikiText validation scales and use the identical 24 full and 12 pair score rule. Report accuracy, exact and transferred removal, restoration, and the energy explained. Include a random relabeling control and the binary exchange task. No calibration on abstracts.

## Separated sentences

The five-sentence WikiText panel does not establish an accuracy benefit for the residual after controlling all position-specific neighbor scores in Qwen. On 256 further ACL abstracts disjoint from the four-sentence panel, take the first five sentences. For each permutation of sentences 1, 3 and 5, score both that triple alone and the five-sentence passage with sentences 2 and 4 fixed. For comparison also permute the first three positions of the same five-sentence passage. The alternating contrast across the six separated permutations annihilates every sum of single-slot and neighboring-slot functions. Primary diagnostics are its average signed margin in the original order and the change in exact order recovery when subtracted. Compare short vs long and contiguous vs separated. These tests are motivated by the four- and five-sentence results and are not a test on a previously selected subset of the original paragraphs.

After the first SST results, use a supplementary test of transfer within sentiment classification. Pool the two mappings and calibrate the area coefficient on the first 32 shuffled validation queries, withholding the remaining 96. Measure the exact squared-error improvement for the unclipped prediction on those 96 full orbits. The ideal area removal is an upper bound for any correction in that subspace. Check whether the pair prediction captures a meaningful share of that bound.

## Four-pass classification

Prompted by the large slot component on SST-2, use the already computed orbits for an offline comparison. Average the conditional probability over four cyclic shifts of a uniformly chosen order or over the initial order, its half turn and their reversals. Compare with four random orders without replacement and all orders. Evaluate all possible starting orders. Report both squared error and threshold accuracy, paired by query. The four-pass rule is a follow-up chosen after inspecting the position shares.

## Fresh four-pass test

The selection of the paired rule was informed by 128 SST-2 queries. Hold out 384 other validation reviews with 192 of each label. Draw four new demonstrations per query from the same training split, excluding texts used in the first experiment and reusing none. One random starting order, both code assignments. Compare a single pass, four distinct random orders (including the start), all four rotations, and the starting order, its half-turn and both reversals. Use exactly four scores per four-pass method and average restricted probabilities before thresholding. Compare paired minus random and paired minus cyclic on accuracy and Brier loss, clustering at the query. Run Qwen and SmolLM2. Do not select the better rule by query.

## Ranking using just the pair scores

As an exploratory test on the existing evaluation paragraphs, use only the ordered two-sentence scores to rank the full set. Sum the skew pair differences across all pairs with no fitted scale. Compare with its gradient component alone (sorting by net pairwise wins), with the sum of skew scores on adjacent pairs, and with the full language model. This tests whether the area direction matters for the ordering decision without an oracle edit or full-paragraph scores. Evaluate all three models on both four-sentence sets and the five-sentence panel. This comparison reuses the same cases and is not an independent replication.

## Longer abstracts with a fixed prediction target

On 256 further ACL abstracts excluded from the two previous panels, score only the 56 ordered pairs of the first eight sentences. Use Qwen and SmolLM2. No tuning on this set. Decode by sorting net preferences, maximizing total skew preference over all pairs, and maximizing the sum on consecutive pairs. Compare full-order recovery and the fraction of correctly ordered pairs among all 28, with the all-pairs versus net comparison isolating the signed-area term. For the path score, also subtract its exact area projection. Average uniformly over maximizing orders in case of ties.

For every one of the 70 four-element subsets, predict its relative order directly or restrict the eight-sentence prediction to it. Average over subsets before resampling papers. Compare both pair accuracy and exact four-item accuracy. These nested tasks keep the prediction target unchanged. The short decoder uses a subset of the observed pair scores. We do not assume that more input helps. This is a follow-up motivated by the earlier shorter tests and uses a distinct set of papers.

## Diagnosing the loss under Path

The eight-sentence Qwen results showed a loss for Path when additional sentences were introduced. Before reading SmolLM2 on these cases, compare max-completion scores with the average score across completions. For the skew adjacent-pair score the latter equals one half of the four-sentence score, pointwise. Split the difference between maximum and mean over completions into position, area, and remainder on the 24 orders of the target subset. Remove each component separately from the maximum. Also compare with keeping each component alone above the mean. This is an exploratory decomposition. The eight-sentence scores already suffice for every edit.
