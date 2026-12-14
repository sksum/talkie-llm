# Probe-study corrections (Dec 14, post-audit)

1. P3 majority anchors (CORRECTION to the first report): at fixed L20, MAP and
   FILTER transfer is AT or BELOW the OOD majority class for both models
   (1930: .697/.667 vs maj .737/.770; web: .733/.773 vs .737/.770). Only
   REORDER transfers above majority (web .623 vs .507; 1930 .540). The honest
   reading: under novel combinations the linear family signal largely
   collapses to base rates for 2 of 3 families; the representational
   comp-gap is more severe than first stated. Cross-model deltas
   (web > 1930 by +3.6/+10.6/+8.3) are unchanged but web's advantage is
   "less collapsed", not "robust". Best-layer numbers are optimistic
   (layer selected on OOD) and must not be quoted alone (ISSUES #14).
2. P2 order probe originally used stratified CV with templates mixed across
   folds. Re-run with GroupKFold holding out entire unordered op-pairs:
   1930 = 0.957 (L20), web = 0.994 (L24), base 0.52. The dissociation claim
   (order computed into the generation state, unused by decoding) SURVIVES
   the proper control and is now the citable number.
3. The advertised paraphrase holdout was not implemented in run_probes.py
   (ISSUES #10 overstated). Open item; do not cite it.
4. Probe->SFT linkage is a correlation/hypothesis, not an established cause.
