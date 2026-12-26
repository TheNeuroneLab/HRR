# Hidden in the ratio: recovering binned mortgage amounts from published ratios
Frozen 2026-12-24 after development on 2023 only. The 2018-2022, 2024 and 2025 files had been converted to parquet (row counts seen) but no field had been tabulated.

## Problem
Since 2018 the public HMDA file replaces loan amount L and property value V by the midpoint of a $10,000 bin, but publishes the combined loan-to-value ratio r and dollar fees as reported. The regulator (84 FR 649, p. 662) wrote that r "feasibly could be used to narrow the possible values"; nobody has measured by how much. The notice does not discuss fees.

## Sample
Originated, closed-end, forward, 1-4 unit, first-lien, non-business CONVENTIONAL loans, L and V midpoints >= 25,000, V < 10m, 5 < r < 110, ratio consistent with the two bins. FHA/VA/USDA excluded: the financed fee breaks L/V = r (2023: exact share 2% FHA/USDA, 17% VA). Random sample of at most 400,000 per year and category (purchase / refinance and other); every loan in the limit bin for the limit tests.

## Method (code/core.py)
Blind mixture model: digit habits of V and L (10,000 endings by 3 leading-digit classes), ratio-first component, background component; EM on 30,000 loans per year-category, 10 iterations, smoothing 0.02. It never reads fees or the conforming flag.

## Truth
A. Menu lenders: >= 50 loans with points, > 95% of which fit points = k/8 % of an integer amount in the bin. Certified amount = the unique fit. L midpoint >= 100,000.
B. The published conforming flag, computed from the exact amount (loans in the bin that contains the limit; one unit; county at the baseline limit).

## Hypotheses for the seven unopened years (each year judged separately)
H1 Exact recovery (to the rounding of points) on truth A >= 35% for purchases and >= 60% for refinances, and above the best guess that ignores r (most frequent ending of the class).
H2 Accuracy >= 0.95 where the posterior is >= 0.97. Refinance accuracy within 0.10 of the posterior in every bin with 200+ loans. Purchases are expected to be overconfident by 0.05-0.10 in the middle bins (seen in 2023).
H3 For ALL lenders with points, the share whose points fit the 1/8 menu at the recovered amount rises with the posterior and exceeds the share at a wrong amount (recovered + 1,000k, k = +-1..3).
H4 Truth B: the posterior probability of L <= limit separates flagged from unflagged loans, AUC >= 0.85, against 0.5 for the public midpoint.
H5 Blind discovery: among the 100-dollar and 50-dollar endings, the ending of that year's baseline limit has the largest weight in excess of its mean over the other years. Endings: 2018 3100, 2019 4350, 2020 0400, 2021 8250, 2022 7200, 2023 6200 (seen), 2024 6550, 2025 6500.
H6 Recovered mass sits at the exact limit of the year and not at the limit endings of other years in the same bin.
H7 Recovery falls when r has fewer decimals and when r is a fraction with a small denominator.

## Tried on 2023 and dropped
Lender-specific digit priors (exact share 45.7 -> 45.0% purchases, 68.1 -> 67.7% refinances). Larger EM samples and weaker smoothing (no gain). A first truth set that required non-whole-dollar points (it selects against round amounts).

## Privacy
Only aggregates are reported. No linkage to deeds or persons. No recovered loan-level file is to be released.

## Log after the freeze
- H1: passes in all seven years for purchases (0.393-0.482) and in six for refinances (0.702-0.773); 2018 refinances FAIL (0.575 < 0.60).
- H2: passes (top-bin accuracy 0.958-0.992; refinance bins within 0.07).
- H3: passes; the fit rate levels off above a posterior of 0.9.
- H4: passes in six years (0.853-0.920); 2018 FAILS (0.847).
- H5: hits 2018-2022; MISSES 2024 and 2025 (2023, seen in development, would also miss under this criterion): the weight of endings 0000 and 5000 rose in those years.
- H6: first run returned NaN for 2018-19 (loans with a ratio of many decimals that no whole-dollar pair can produce); recomputed with those loans counted as unresolved. Passes in all years.
- H7: passes for refinances in all years; for purchases 2 and 3 decimals differ little in 2018-19.
- Added after the freeze: maximum-likelihood distribution inside each bin near the limit (04), degradation experiment (05), points and flag combined (06), uniqueness (07), lender-clustered intervals (10).
- 05: first version let the attacker assume that a coarse published value is the exact target ratio; that made coarse rules look safer. Now the stronger of two attackers is reported.
- Known one-sided error: when the blind posterior puts a limit-bin loan above the limit, the flag disagrees about half of the time. The published ratio includes subordinate debt, which pushes recovered first-lien amounts up.
- 05b replaces the rule experiment of 05 in the paper. In 05 the attacker relearned the habits from the coarse data and did worse than the best guess without a ratio under coarse rules, so it overstated the protection (it suggested that no loan is recoverable with 90% confidence under whole per cent). In 05b the attacker already knows the habits and target ratios. Whole per cent: 0.0-0.8% of loans at 90% confidence, best guess right for 28-43%. The shuffle test and entropies of 05 are still used.
- core.py after the freeze: functions added (kern, local, theta, adapt/recover unused) and an optional argument om0 in fit; the frozen functions used by 03_confirm.py are unchanged in behaviour.
- 2024 frozen test rerun with the final code: compared with the stored output (see final report).

# Stage 2 (for a security or risk journal). Written 2026-12-25 before any stage-2 result except the 2023 matching run
## New data
- FHLBank Acquired Member Assets public file, 2018-2025 (FHFA): EXACT note amount, tract, note rate, term, purpose, LTV. No names. External truth.
- FHFA Enterprise single-family census tract file: the same $10,000 midpoints, LTV in whole per cent, discount points in whole dollars.
## Matching rule (fixed on 2023 notes; the amount is not a key)
Conventional first liens; same tract, note rate (3 decimals), term, purpose class (purchase or not), principal-residence class; |HMDA ratio - FHLBank LTV| <= 1; HMDA purchaser code 9; one-to-one. 2023: 16,805 matches, 99.4% of exact amounts in the HMDA bin. Loans outside the bin are dropped as false matches and counted.
## Hypotheses (judged on 2018-2022, 2024, 2025, each year separately; 2023 shown but not counted)
H8 External truth, to the dollar: exact recovery >= 35% purchases and >= 60% refinances; accuracy >= 0.90 where the posterior is >= 0.90.
H9 The blind habits of L are closer (total variation over 10,000 endings) to the exact FHLBank endings than the hand-made round-number prior used to start EM.
H10 Re-identification: the adversary knows tract, year and exact amount and that the loan is a conventional first lien. In cells (tract x bin) with two or more candidates, picking the record with the highest posterior at that amount succeeds >= 1.5 times as often as the bins allow (1/k). Tested on FHLBank loans and on certified loans.
H11 The learned attacker beats every non-learning baseline (mode, midpoint x ratio, uniform endings, $1,000/$50 lattice) in every year and category.
H12 Defence: whole per cent WITH exact fees still leaves >= 10% of point-paying loans recoverable at 90% confidence; whole per cent WITH points as a per cent of the loan leaves <= 1%.
H13 Cost: 1,000 public records reach >= 90% of the accuracy obtained with 30,000; habits learned in another year lose <= 5 percentage points.
H14 Enterprise file: ratio alone <= 1% of loans at 90% confidence; ratio and points together more.
## Privacy, stage 2
Two public files without names are matched to each other for validation. No deed, address or person is searched. Aggregates only; the matched file is not stored.

## Log of stage 2 (2026-12-25)
- H8 passes in 7 of 7 years for both categories (44.0-57.7% purchases, 68.6-78.7% refinances, to the dollar; accuracy where >= 90% sure 0.979-0.991). Without the LTV key in the match: 43-58% and 68-79%.
- H9 FAILS for purchases (holds in 2 of 7 years) and holds for refinances (7 of 7). The learned habits put too much weight on whole thousands for purchases.
- H10 passes as written (2.4-4.8 times 1/k). BUT 1/k turned out to be a weak baseline. The first placebo (random ratio of the same two bins) did not fall to 1/k, which showed that both bins and the habits already identify many records. A clean placebo (amount of an unrelated loan) does fall to chance (0.17-0.36). Against the attacker with both bins and no ratio, which is now the main comparison, the factor is 1.2-2.2 and is >= 1.5 in only 3 of 7 years.
- The same stronger baseline replaces "most frequent ending of the loan bin" in the main tables: 26-38% purchases and 18-29% refinances exact without a ratio, never 90% sure (highest posterior 0.79).
- H11 passes (7-11 points over the best attacker without learning). Digit classes add nothing. Supervised habits change accuracy by <= 0.9 points.
- H12 passes. The stage-1 recommendation (coarsen the ratio only) is WITHDRAWN: with fees in cents 29-50% of loans with points stay known at 90%.
- H13 passes (>= 93%; transfer loss <= 2.1 points). H14 passes in the four years run (2019, 2021, 2024, 2025; for 2019 and 2021 every 3rd / 6th record).
- An early draft said that a ratio of midpoints returns re-identification to 1/k. That was wrong and was corrected: the floor is about 50% right and 16% sure on certified loans.
- Fixed bug: 33_reid.py first used a tolerance that excluded every loan (n = 0).
- Freddie Mac points are positive for 99.7% of loans and probably measure something wider than discount points; not used.
- Re-run of 32_external.py for 2024 reproduced all stored numbers (max difference 2e-16).

## Log of stage 3, manuscript (2026-12-25)
- Paper rewritten without the literature review (earlier draft: `tex/related_work_draft.tex`; previous version: `archive_stage2/`). Limitations and missed predictions are discussed in one paragraph at the end of the Discussion; Table `tab:hyp` still lists every prediction with its true outcome.
- CORRECTED: earlier text said the attack was "checked against 2.3 million certified amounts" and gave "evidence on 39 million loans". In fact at most 50,000 (Table recovery) or 100,000 (other certified figures) certified loans per year and category, and at most 400,000 loans of the whole sample, had been scored. `44_population.py` now scores every certified loan and all loans with the same frozen habits; recovery and calibration on certified loans use these runs. Baselines (12,000), defences, shuffle test, recovery by denominator (100,000) and fee/flag tests (60,000) remain on samples, as stated in the notes.
- New: `43_habits.py` compares learned with exact endings (Figure habits) and pools calibration on FHLBank loans. Purchases are overstated by the model on certified loans and slightly understated on FHLBank loans.
- New proposition (Matching): the re-identification score is the exact posterior under a uniform target. The earlier text called it an approximation, which was unnecessary.

## Stage 4 predictions (written 2026-12-25 after development on 2023, before scripts 45-51 were run on any other year)
Seen on 2023 only. All other years had been used in stages 1-3 for other tests.
- H15 Origination charges. With ratio rounded up and points rounded to $100, origination charges in cents (fee schedules learned from the previous year's file) leave >= 8% of borrowers with points known at 90% in each category; with these charges rounded to $100 too, <= 2%.  THE STAGE-2/3 RECOMMENDATION (ratio and points only) IS THEREFORE INCOMPLETE and will be corrected whatever the holdout years show.
- H16 Lender credits. For FHLBank purchases with credits and no points, adding credits raises the share known at 90%, and >= 95% of these answers are right.
- H17 Open world. If the target is absent with prior probability 0.1 or 0.25, the ratio attack still names some records at 90% with precision >= 0.90 (exact amount known), and the attacker without a ratio names none at 0.25.
- H18 Approximate amounts. With the amount known to +-50, 500 or 1,000 dollars, the ratio attack finds the right record more often than the attacker without a ratio.
- H19 Bins ten times wider ($100,000) lower refinance recovery by less than removing two decimals does, and leave it >= 45%.
- H20 The hidden home value, where known at 90%, is right in >= 95% of cases.
- H21 Loans at exactly 80%: <= 1% known at 90% from the ratio, >= 10% with the fee.
- H22 Synthetic data with known truth: at 30,000 records exact recovery is within 2.5 points of an attacker who knows the true habits. (2018, 2020, 2022, 2024)
- H23 The attack recovers more amounts than a random forest and nearest neighbours trained on certified amounts of other lenders.
Dropped in development: gradient boosting with 100 classes did not train properly (18-22% exact, not calibrated); not a fair baseline, not reported as one. Predicted number of impostors on the $1,000/$50 lattice does not order the accuracy of real purchase loans (theory.json, "real"): ties dominate.
Known from the 2023 runs: in a closed world (target surely in the file) the attacker is also "sure" in 64% (FHLBank) and 52% (certified) of cases when the true record is taken away. Closed-world confidence needs the assumption that the loan is in the file; this must be said in the paper.

## Stage 4 outcomes (2026-12-25, after scripts 45-51 had run on all holdout years)
- H15-H21 and H23 hold in 7 of 7 holdout years. H22 holds in 3 of 4: refinances 2018 miss by 0.07 points (2.57 against 2.5). Reported in Table hyp and in the Limitations paragraph.
- CORRECTION of the stage-2/3 recommendation: ratio + points is not enough (15-30% of borrowers with points still known at 90%). Three fields: <= 0.8% in every year and category.
- Dropped claim: "sixteen bin designs fall on one curve" is false for exact recovery (purchases R2 0.51) and true for the share known at 90% (R2 0.98 and 0.99, quartic in log N). Text and figure changed accordingly. This statement was not predicted in advance.
- Dropped claim: "bins ten times wider help little". They leave about 42% (purchases) and 38% (refinances) of the confident recoveries.
- Not used in the paper: gradient boosting (did not train), impostor counts as predictor of accuracy for real purchase loans (fails).
- Exhibits from earlier stages now included: rule frontier (fig:rules), bunching (fig:excess), exposure by tract (tab:unique).
- `code/24_claims.py` checks sentences that state a pattern.

## Stage 5 (2026-12-25): introduction, critical analysis, limitations
No new experiment and no change of method. New descriptive numbers computed from stored results, AFTER all results were known (exploratory, no prediction was registered): recovery by reported decimals and the 2018 rate at the 2025 precision mix (closes about two thirds of the 2018-2025 gap, refinances); share of target-ratio loans in the fitted model; gain from points by ratio class; share of 2020-21; re-identification in the boom against later years; error of the bunching excess (15 points) and of the model with flag (7 points) at the limit.
Corrected while writing: (1) "the gain from the ratio is no smaller on FHLBank amounts" is false for refinances in 2022 and 2024, now "similar"; (2) reason given for bin width against decimals (N is proportional to W, not logarithmic); (3) the upper-bound caveat for certified re-identification moved to the Limitations paragraph; (4) the blind model's understatement at the limit (7-14 points) moved there too.

## Stage 6 (2026-12-25): literature review
No new experiment, no change of method or result. Literature review added (106 references; 113 in the paper). Proofs moved to `online_appendix.tex`; other sections shortened to stay within 10,000 words.
Closest precedents found and cited: Wang and Liu 2011 (functional dependencies as adversary knowledge; known to us from abstract-level information only); Yezer 2017 (exact amount and exact ratio give the value); the regulator's own remarks of 2017 and 2019. No study found that recovers binned amounts from a published ratio.
Introduction corrected to say that the regulator called the extent "uncertain". Discussion now answers the three reasons given in the 2019 guidance.
Ouazad and Kahn (2022) was retracted in 2025 (10.1093/rfs/hhaf003); it is not cited as evidence, the retraction notice is. The reason for the retraction was not visible to us and the paper does not state one.

## Stage 7 predictions (reviewer round; written 2026-12-25 after development on 2023, before the results of scripts 55-58 and 62-63 for any other year were read)
Seen before this note: scripts 52 (stronger attackers), 53 (second loans), 54 (UK tables), 60 (income ratio) in ALL years, without a registered prediction: these are exploratory. 55-58 seen on 2023 only.
- H24 Five coarsened fields (ratio up to whole per cent; points, origination charges, credits, total costs to $100), all fields combined, habits relearned from the repaired file: <= 2% of ALL loans known at 90% in both categories, and <= 3% in each fee group (neither, points, credits, both).
- H25 The three-field repair of the first submission leaves >= 5% of loans with credits and no points known at 90%. (It is therefore incomplete and is replaced whatever H24 gives.)
- H26 Relearning the habits from the repaired file raises the share known by at most 0.5 points.
- H27 Missing target (pi0 = 0.1 and 0.25), tract and amount known: at coverage 10, 20 and 50% the ratio attacker is more precise than the no-ratio attacker even when the latter uses its best q at each coverage.
- H28 Confident answers of the ratio+points attack on FHLBank loans, reweighted to all confident loans, are >= 95% right.
- H29 Boosted trees given the ratio-implied candidate pairs and labels: exact recovery on held-out lenders not above ours by more than 2 points, and their answers at 90% are right less often than ours.
- H30 Usefulness: coefficients of the replicated regressions (race and ethnicity gaps in rate and denial, rate-points trade-off) move by less than one standard error under the five-field repair; the bunching share at 80% is kept.

## Stage 7 changes after the predictions (2026-12-25)
- 57 and 63 (boosted trees): the first version turned scores into confidence among the candidate pairs only, so loans whose true pair is no candidate made it overconfident (right in 73-86% of "sure" cases in 2023). This favoured our attack. Changed before the holdout results were used (one category each of 2018 and 2024 had been printed): confidence is now calibrated by isotonic regression on held-out lenders, with all their loans; faster settings (two tree sizes, 150 trees, 63 bins). H29 is judged on the calibrated version.
- 55: sample per category reduced from 12,000 to 6,000 loans and the fee loop rewritten for speed (same formula; 2023 results agree with the earlier run).
- 56 (missing loans): with q proportional to the mean no-ratio score of the candidates themselves, the factor g never changes the order in which the no-ratio attacker names records, so its "best q" was empty. Found after the first run on all years; it favoured our attack (precision at 20% coverage in 2023: 0.75 then, 0.91 now, against 0.97 with the ratio). q is now the mean no-ratio score of the amount over 40 random records of its bin in the country, the same rule for both attackers, and the no-ratio attacker may pick the best of 15 choices at each coverage. H27 is judged on this version.

## Stage 7 outcomes (2026-12-25, all holdout years)
- H24-H28 and H30 hold in 7 of 7 years. H29 holds in 5 of 7 (2024, 2025: the trees' few confident answers on certified purchases were right slightly more often than ours). In 2019 and 2021 the calibrated trees were never sure of a certified purchase; counted as holding.
- Lender known (exploratory): gain of the ratio falls from 16-43 to 1.6-11.2 points. Stated in results and limitations.
- WITHDRAWN: three-field repair (8-14% of loans with credits and no points stay known). Five fields: at most 1.0% of all loans to our attack; trees trained on true amounts are sure of up to 6.5% in one year and sample, 83% right. Better-than-even guesses remain for 11-34%.
- Repairing HMDA alone fails for loans linked to the Enterprise file (5-15% known again).
- Record search in 52 is 1-2 points below 32 because records without a usable ratio may win in 52 (checked: identical when they may not).
