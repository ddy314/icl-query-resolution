# Continuation experiment

The Qwen pilot is the 48 WikiText validation paragraphs. All scoring arms are fixed before testing. Each paragraph supplies a lead and three continuation sentences. Use the 192 WikiText test paragraphs (shared with the previous four-sentence analysis) and all eligible ACL 2025 **short** papers (86, separate from the long-paper study). No checkpoint updates. Keep all six candidates, even when the bank happens to be in source order. Select a shuffled, approximately balanced list of bank orders, shared between models. Treat source order as the reference. Use raw text, independent sentence tokenization and natural log likelihood summed over every continuation token. Repeat excluding sentence-initial tokens.

For each model and text compare the following paired conditions.

- Short has a newline prefix and no lead. Lead adds just the preceding source sentence.
- Copy puts the three sentences in bank order before the lead. Other substitutes the next eligible paragraph from another article, repeated or truncated to the same number of tokens.
- Cut in either condition masks the bank columns for all positions predicting a scored continuation token, including the last lead token, at every layer. Retain the initial newline token(s), separator, positions and earlier lead states.

Primary quantities are the full-score accuracy differences copy minus short, cut minus copy, cut minus short, and the difference in cut effects between copy and other. Compute paired percentile intervals from 4,000 article resamples, conditional on the displayed banks, donor assignment and models. Also compare to lead. For all short papers repeat the copy and cut comparison under each of the six bank orders, weighting each paper equally. This includes the original order in the first test.

Decompose the cut-induced score change into signed and centered position components. Count exact decision switches, the signed-only ceiling and the component replacements. Fit a mean centered copy penalty indexed by candidate order relative to bank order on validation only, separately by model. Subtract this penalty from new uncut scores without labels. Report top-choice agreement with the cut, changes in accuracy, and squared error relative to zero correction. No claim of independent evidence from reusing cases across diagnostics.

## Follow-up on short papers

The pilot and the unmarked Qwen scores suggest strong repetition. On the same 86 short papers check an explicit shuffled list (one sentence per line) followed by an original paragraph heading. Use the same assigned bank and full likelihood. Compare the complete cut with a cut restricted to the three prediction rows at sentence starts, its complementary cut, and a three-row control at second tokens. Recompute every layer after each mask. Include the unmarked copy as a separate condition for the row tests. Verify that the ordinary causal forward pass reproduces the winning order with an explicit triangular mask. This is an exploratory check on the same data.
