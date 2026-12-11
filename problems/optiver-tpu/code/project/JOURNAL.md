# TPU research journal

All conclusions below come from black-box experiments against `tpu.wasm` (the simulator inside `tpu.html`),
run headlessly with `tools/tpu.mjs` (one simulated day ≈ 0.6 s). The embedded day file is encrypted
(byte entropy 8.000 across the whole data segment); I did not try to decrypt it.

Key tool: **oracle schedules**. The test day is fixed, so a program can carry a precomputed table
`clock -> output value` and place every order field at an exact clock. That turns each question about the
exchange into a controlled experiment (`tools/tpulib.py: schedule_program / schedule_orders`).

Notation: a quote's 8 fields arrive on clocks c0..c0+7 (seq, len, type, bid_price, bid_qty, ask_price,
ask_qty, symbol). An order "completes" on the clock its price field is on the output line; k = completion − c0.

## Market facts

| # | Finding | Evidence |
|---|---|---|
| F1 | 4 symbols, 17,986 quotes, 500k clocks. Quote fields always contiguous; quotes ≥ 8 clocks apart; 30 % arrive back-to-back. Inter-arrival ≈ 8 + exponential (Poisson source queued on one line). | `data/quotes.csv`, a6 |
| F2 | Quote mid = theo(now) + iid noise (std: GPUNV 2.3, LIBAI 5.5, SPCE 0.95, ZAI 0.59). No lag, no autocorrelation, symbol sequence iid. Mispricing is not predictable before the quote. | a1, a6 |
| F3 | theo moves every clock (random walk, LIBAI σ ≈ 0.17–0.20 per clock). | theo dump |
| F4 | Price ranges do not overlap, so the symbol is known at bid_price (offset 3), four clocks before the symbol field. | quotes |
| F5 | Rejected orders still pay $25. qty above the quote's qty fills partially (min). | probes B, C, e100 |
| F6 | **Fills happen at the quote's price**, not at our limit (a more aggressive limit leaves edge unchanged). | o6 P1 |
| F7 | **Quotes rest on the book until replaced** by the next quote of the same symbol (replacement is live at c0 − 1). Late orders keep filling at the same rate from c0+15 to c0+40. | o6 L1 |

## Race facts

| # | Finding | Evidence |
|---|---|---|
| R1 | With perfect information, P(win) by completion k: ≤6: **1.00**, 7: 0.88, 8: 0.86, 9: 0.72, 10: 0.46, 11: 0.19. k = −1 still fills, so the quote is live at the exchange one clock before its seq reaches us. | o1 |
| R2 | **Any idle clock inside an order costs exactly +3 clocks**, wherever the gap is and however long or many. A prestaged order is treated as completing 3 clocks later. | o3, o4 |
| R3 | The competitor's arrival is a deterministic time per race (99.5 % of races are monotone in k). | o5 |
| R4 | ~~Two competitor types, a fast one at k = 7 in ~11 % of races~~ **Wrong, corrected Dec 10 (see v5 section, C2).** There is one competitor. The losses at k = 7 are quotes that were **replaced** by the next same-symbol quote arriving back-to-back (live at c0 + 7). The single competitor's arrival is a step function of edge measured in spreads: k = 8 above 151 spreads, 9 above 38, 10 above 16, 11 above 7.4, 12 above 1.9, else 13. It races even tiny edges, so it does not face our fee. | o5, a3, c2 |
| R5 | The competitor only races at quote arrival. Resting quotes that later become mispriced because theo drifted are not raced. | o6 L1 |

## Consequences for strategy (first principles)

1. Informed decisions start at offset 3 (bid). A contiguous order then completes at k = 9 (P ≈ 0.78, and far worse for big edges).
2. Prestaging everything except the price lets the price leave at c0+4, so with the gap penalty k = 7 (P ≈ 0.886, capped by the fast competitor).
3. There is one output line, so at most one partially sent order exists: **one prestaged slot = one (symbol, side)**.
4. bid precedes ask in the quote schema. A sell (hitting the bid) is fully informed at offset 3; a buy is not until offset 5. ~~The slot should be a sell slot.~~ **Revised in v3 (F8, R6):** the buy side holds more edge and fires more often, and that wins despite the worse information.
5. The value concentrates where |noise| × qty is largest, which is LIBAI. Chosen online from accumulated sell-side value.
6. Since fills are at the quote's price, a sell limit above theo can only fill at a price ≥ the limit. Firing the slot on a stale resting bid is therefore always safe.
7. Crossing a resting quote is optimal stopping with killing: theo is a random walk with variance σ² per clock, and the quote is replaced at rate λ. The value-matching and smooth-pasting conditions give the barrier
   `edge* = FEE + σ·q / √(2λ)`, evaluated squared in the DSL because the DSL has no sqrt.
8. After each fire the line is free. A **contiguous header speculated at offset 1** reaches k = 7 for *any* symbol's sell, and when there is no opportunity it turns into the slot at no cost.

## Results (in-sample day, net = edge − fees)

| Strategy | Trades / msgs | Net |
|---|---|---|
| Provided example (`take.tpu`) | 34 / 2371 | −$54,239 |
| Contiguous after full quote, prestaged header (naive "faster") | ~33 / 2369 | −$54k |
| Sell committed at bid, header prestaged | 537 / 1070 | +$5,822 |
| Contiguous-only at k = 9 (offline sim) | | ≈ +$69k |
| Prestaged LIBAI sell slot (v1) | 395 / 432 | +$84,861 |
| v1 + crossing | 427 / 468 | +$88,533 |
| **v2**: adaptive slot, free shot, optimal-stopping crossing, online thresholds | 414 / 461 | **+$87,791** |
| v2 first half / second half of day | | $48.1k / $39.7k |
| v2 with U ×0.6 / ×1.5, X ×0.7 / ×1.4 | | $87.3k – $88.9k (flat) |

Theoretical ceiling (win every race with perfect information, k ≤ 6): ≈ $360k. The gap to it is structural: one slot.

## Negative results (things that do NOT work — each one closes an escape route)

| # | Idea | Result | Evidence |
|---|---|---|---|
| N1 | One order covering several symbols/sides (list-valued symbol, side or price; empty symbol) | 0 fills, fee still charged | o7 |
| N2 | A "filler" value to hold a prestaged order without an idle gap (data(idle), nested data, [], "idle", "", false) | every data value is parsed as a field → framing errors | o8 |
| N3 | Predict the fast competitor from what is visible by the bid (back-to-back, parity, seq) | weak: 13.8 % vs 10.2 % on back-to-back quotes; GPUNV 14.8 %, LIBAI 9.2 % | o7 |
| N4 | Wait one clock for bid_qty before firing (T = 8) on small unit edges | +$560 in-sample — not worth the complexity | offline sim |
| N5 | Blind full order (limit = theo + m) timed to complete before the bid is seen (T = 6) | EV ≈ P(LIBAI)·P(bid ≥ L)·E[edge] − 25 ≈ $10 − $25 < 0 | arithmetic |
| N6 | Speculative contiguous header on every quote, dump when no opportunity | dumps cost $25 × 87 % of quotes ≈ $390k ≫ extra edge | arithmetic |
| N7 | Combine slot with dump-and-send-contiguous for other symbols | dump + T = 10 loses big edges; net below slot-only | a5 |

Binding constraints: (1) one output line ⇒ one open order; (2) every data value is a field and any idle inside an order costs +3;
(3) the first informative field is the bid (offset 3); (4) every completed message pays $25; (5) quote content is iid.
Under (1)–(5) the open order can serve one (symbol, side), and the sell side is the only one fully informed at the bid.

## v3: re-examination (Dec 10)

Re-checking every assumption from scratch turned up two things that v2 had missed.

| # | Finding | Evidence |
|---|---|---|
| F8 | **Quote mids sit ≈ 0.12σ below theo**, for all four symbols (GPUNV −0.29, LIBAI −0.69, SPCE −0.11, ZAI −0.07). The offset is the same in every quarter of the day and does not depend on which clock's theo is used (lag −20 … +50). So the **buy side holds more edge**: perfect-info k = 7 net is LIBAI buy $112k vs sell $87k, and GPUNV buy $69k vs sell $50k. | bias check, value decomposition |
| F9 | Given the bid, the ask is predictable only through corr(b, a) = 0.80 (residual std 3.5 LIBAI, 1.5 GPUNV). Adding the previous quote, the inter-arrival gap, theo's fractional part, parity or back-to-back moves R² from 0.641 to 0.642. Buys fired at the bid carry irreducible misfire risk. | regression |
| R6 | **Firing frees the line.** The next quote is then met in Mode F, where it can be sold (any symbol), bought (any symbol: side leaves at c0+5, price at c0+7 after the ask is seen, protected by the limit), or deferred on the slot symbol: wait for the ask, fire if good, otherwise stall so the partial order becomes the staged slot (no fee). The value of meeting a quote free vs. staged, FB = E[V_F − V_S], is estimated online at ≈ $12 (range 9–17). The best constant in-sample is 14. All fire decisions therefore use an effective fee 25 − FB. | FB sweep, online estimate |

**Online counterfactual policy selection.** Each completed quote shows what every candidate rule would have earned. That covers the sell rule and a grid of buy thresholds b < mean_b − κ·mean_spread. The slot (symbol, side) and κ are the running leaders, so nothing is hard-coded to this day. κ converges to 0.3 for LIBAI and 0.4 for GPUNV. The slot starts as LIBAI sell and switches to LIBAI buy at clock 151,570.

Attribution (v3, online FB): LIBAI buy slot $59.0k (784 fires, 356 wins), LIBAI sell slot $26.7k (early day), Mode F $13.5k over ≈1,100 free quotes (≈ $12 each, consistent with FB), crossings $4.4k.

| Strategy | Trades / msgs | Net |
|---|---|---|
| v3, FB = 0 (v2 logic + buys in Mode F + adaptive side) | 494 / 655 | $88,785 |
| v3 buy-only slot, FB = 0 | 579 / 1061 | $98,130 |
| v3 adaptive, FB = 14 constant | 700 / 1221 | $105,205 |
| **v3 adaptive, FB estimated online** | 686 / 1195 | **$103,529** |
| ablations at FB = 14: no Mode F buys / no crossing / no defer | | −$5.8k / −$4.2k / −$1.6k |

More negative results:

| # | Idea | Result |
|---|---|---|
| N8 | Dump the slot and chase another symbol at k = 10, re-checked with FB and by edge bucket | P(win at k=10): 0.87 for $25–50 edges, 0.32 for $100–200, 0.03 above $400; best net ≈ $0 |
| N9 | Defer buys on *any* symbol in Mode F (a failed deferral becomes a temporary slot) | +$0.7k, within noise |
| N10 | Speculate (6, order, SLOT) from the seq field: k = 6 on the slot symbol, both sides informed | −$17k: loses the any-symbol free shot |
| N11 | P(win) assumption 0.95 / 1.0 instead of 0.88 | +$1.3k / −$0.7k, noise |

Final `strategies/v3.tpu` uses the online FB (initial value 10) and qty 100000. Quote qty never exceeds 100 in-sample, so this changes nothing here, but it does not cap fills if the out-of-sample day has larger quotes; qty 1000 was checked to be accepted.
Net **$103,529**: first half $54.9k, second half $48.8k (v2: $48.1k / $39.7k). Robustness: UMULT 0.8–1.2, XMULT 0.7–1.4, WARM 10–100, the variance EWMA 0.005–0.05, the dump rule 1.15–1.6× and FBMAX 15–25 all land in $102.8k–$104.5k. The one weaker setting is a tight symbol-inference cutoff (4 spreads), at $101.1k.

## v4: the staged slot stops wasting what it sees (Dec 10)

Starting point: v3 only acts on a staged slot at one clock (the bid, offset 3) and on one side. Everything else the
quote reveals afterwards is thrown away. v4 uses the later fields too, and prices each extra action with the
competitor's measured reaction time.

New facts:

| # | Finding | Evidence |
|---|---|---|
| F10 | **Framing rule:** the exchange cuts the output stream into messages of 6 data values, whatever the idles between them. A message whose first value is not 6 is a framing error and still costs $25. There is no free abort of a partial order. | b2, b5 |
| R7 | **The slow competitor is a step function of edge measured in mean spreads** (spread: LIBAI 12.0, GPUNV 5.0, SPCE 2.0, ZAI 1.5). We win at k = 8 iff edge < ≈140 spreads, k = 9 iff < ≈40, k = 10 iff < ≈16, k = 11 iff < ≈6. One table fits all four symbols. | o5 re-fit |
| R8 | Value of the day by the speed needed to win (edge > $25, net of fee, total $363.5k): only k ≤ 6 wins $39.6k (fast competitor), k ≤ 7 $29.6k, k ≤ 8 $150.1k, k ≤ 9 $89.2k, k ≤ 10 $37.8k, k ≤ 11 $17.3k. The big LIBAI buy value sits in ~100 events above $500. | b1 |

Three mechanisms, all on top of the v3 state machine:

1. **Second chance.** A staged buy slot that did not fire blind at the bid is still open when the ask arrives two clocks
   later. Firing then is fully informed (no misfire) and completes at k = 9. It wins whenever the edge is below ≈40 spreads,
   which is most small and medium buys. The blind rule at the bid is now kept only for bids so low that the edge is
   likely large, and κ moves from 0.3 to 0.5 by itself, because the counterfactual grid now credits each κ with the
   second-chance value it leaves behind (capped at 40 spreads, above which the competitor wins).
2. **Capped chase with abort.** Staged buy slot, slot symbol quotes a high bid: close the slot with a harmless price
   (one fee), then send a contiguous sell, k = 10. Step 1 is committed at the bid; one clock later bid_qty shows the
   true edge, and the sell is sent only if $30 < edge < 16 spreads. Otherwise we stop: the line is free, which is worth
   FB. N8 said chasing nets ≈ 0; that was without the edge cap, the qty abort, and the value of the free line.
3. **Cross-side crossing.** The optimal-stopping barrier is evaluated on both resting sides of the slot symbol. The
   side opposite to the slot costs dump + order (threshold fee + $25).

| Strategy (real simulator) | Trades / msgs | Net |
|---|---|---|
| v3 | 686 / 1195 | $103,529 |
| + second chance | | $110,647 |
| + chase | | $115,182 |
| + capped second-chance counterfactual (κ → 0.5) | | $117,916 |
| + chase value in the counterfactual | | $121,899 |
| + chase abort on bid_qty | | $121,998 |
| **v4** = + cross-side crossing | 880 / 1366 | **$124,787** |

Ablations from v4: no second chance $112.6k, no free shot $113.3k, no chase $115.9k, no crossing $117.2k,
no Mode-F buys $119.4k, no cross-side $122.0k, no defer $123.4k. Forcing the buy slot all day gives $123.0k
(the early-day sell slot is worth keeping, so the online side selection stays).

Attribution: blind slot buys 471 fires / 281 wins / $63.8k; second-chance buys 230 / 193 / $13.3k; sell slot (early day)
79 / $19.2k; crossings 119 / $6.9k; chase 107 / 93 wins / $3.5k, aborted chases 50 / −$1.25k; Mode F ≈ $19k.

Robustness: by quarter of the day v4 earns $27.8k / 37.8k / 29.0k / 30.1k against v3's $26.5k / 28.3k / 24.2k / 24.6k.
One-at-a-time sweeps (CH3 10–35, CHI 12–20, CL4 20–45, CPW 0.7–1.15, PW9 0.7–0.9, SCM 0.7–1.5, CAP9 25–70,
XMULT 0.7–1.2, κ ± 0.1, FBMAX 15/25, PW 0.85/0.92, UMULT 0.8/1.2, WARM 10/100, VA 0.005/0.05, CUT 4, M 0.5,
FB constant 8/12/16) all land in $120.5k–$126.0k. I kept the base values and did not pick the in-sample best.
The program cannot see its own fills, so win probabilities cannot be learned online. The competitor constants
(0.88, 40 and 16 spreads) are the only numbers taken from this day, and they are expressed in spreads, not dollars.

Where the rest is (b6): of $363.5k at k = 7, the quotes v4 trades hold $129.6k. Missed while the LIBAI buy slot is
staged: GPUNV $101.6k (both sides), LIBAI sells $62.5k (of which $43k needs k ≤ 9, and the chase is k = 10),
"fast-competitor" races $30k (really quotes replaced at c0 + 7, see C2: unreachable by any informed order). The LIBAI buy slot itself captures $83.4k of $95.1k.

More negative results:

| # | Idea | Result |
|---|---|---|
| N12 | Stage only (6, order, SYM): both sides at k = 9, side chosen at the bid, price at the ask | −$2.5k offline: loses the large buys that need k = 7 |
| N13 | Stage 2 or 4 fields; lazy staging; stay free and send the header only after the bid (F9) | all ≤ v4 offline |
| N14 | Blind limit buy at theo − m timed before the bid | EV ≈ $0 even if the symbol were known (E[edge⁺] ≈ $24.9 vs $25 fee), × 25 % symbol odds |
| N15 | Chase on GPUNV, or chase for buys | band 25…16 spreads is too narrow at spread 5; adverse selection on qty |
| N16 | Encodings: negative qty to flip side, other side strings, type "quote", 8-field messages | 0 fills, fee charged (fractional qty is accepted) |
| N17 | Predict the symbol from seq | seq is a global counter, no information |
| N18 | Cross resting quotes of the other symbols (dump + order) | upper bound $10 over the day: only LIBAI's theo moves far enough between quotes | 

## v5: probing the exchange once more (Dec 10)

Question: is there exchange behaviour I have not seen that would open the one-slot bottleneck?
Method: read the matching routine in the decompiled wasm as a list of hypotheses, then test each one black-box.
Only black-box results are used below. The embedded day data was not decrypted.

| # | Finding | Evidence |
|---|---|---|
| C0 | No hidden door. Message types: quote, order. Sides: bid, ask. Reject codes 1–8 (bad type, side, qty, price type, unknown symbol, not marketable, lost race, nothing left), all charged $25. The builtin list has nothing undocumented. `inputframe()` returns only the current field, no look-ahead. | code reading, N16, probe |
| C1 | A quote is live from c0 − 1 for every back-to-back chain depth: k = −1 fills 100 %, k = −2 fills 0 %. No earlier window exists. | c1_live_time.py |
| C2 | **The "fast competitor" is quote replacement.** An order is matched against the latest quote of its symbol at its effective time. All 429 races lost at k = 7 are exactly the quotes whose next same-symbol quote B arrives back-to-back and goes live at c0 + 7. Test on 415 of them: k = 5, 6 fill A 415 times; k = 7, 8 with A's price as limit fill 26 times, every one of them on B; with a generous limit 415 fills, all on B, total edge −$68k. | c2_replacement.py |
| C3 | P(win at k = 7) = 1 − P(next quote is back-to-back and same symbol): GPUNV 0.839, LIBAI 0.900, SPCE 0.981, ZAI 0.985. It needs no fill feedback, so it is learnable online from arrival times. The 0.88 constant was the LIBAI/GPUNV mix. | quotes.csv |
| C4 | Arrivals have queue memory: P(next back-to-back) is 0.386 after a back-to-back quote and 0.261 otherwise. | quotes.csv |
| C5 | With replacement removed there is one competitor: arrival k = 8: 22 races, 9: 317, 10: 578, 11: 660, 12: 871, 13: 623. Thresholds in spreads 151 / 38 / 16 / 7.4 / 1.9 classify 93–99.9 % of races. | o5 refit |
| C6 | v4 had 95 of 1052 arrival orders (9.0 %) replaced in flight; 12 of them filled B by accident, and 11 times v4 sent a second order at B on the side the first one had already taken. | c3_v4_replaced.py |

Consequences.
- The $30k bucket is not a faster rival that a cleverer encoding could beat. The quote is gone at c0 + 7 and no informed order
  completes before k = 7, so the ceiling for every candidate is lower by that amount.
- A limit price is free insurance: an order that lands on the replacing quote only fills if that quote is also good.
- v4's rule "never send a blind limit" (N5, N14) stays right: the 415-race test with a generous limit loses $68k.

Changes in v5 (flags in gen_v4.py, all default off):
- NODH: remember the symbol, side and effective time of the last order; if the next quote of that symbol arrives within the
  replacement window, treat that side of it as already taken.
- SELLTH: sell limit = theo + margin instead of the bid, so a replaced order still fills a better bid.
- DUMPL: a dump is sent as a break-even limit instead of an unfillable price.

| Variant | Trades / msgs | Net |
|---|---|---|
| v4 | 880 / 1366 | $124,787 |
| + NODH | 878 / 1354 | $125,420 |
| **v5** = + NODH + SELLTH + DUMPL | 879 / 1354 | **$125,420** |
| v5 + PWAUTO (per-symbol win probability learned online from C3) | 870 / 1293 | $123,786 |
| v5 + PWAUTO, PW9M 0.9, CPWM 1.03 | 881 / 1360 | $125,778 |
| v5 + PWAUTO, PW9M 0.9 | 866 / 1335 | $124,299 |
| v5, PW9 0.88 instead of 0.80 | 871 / 1291 | $123,885 |

PWAUTO is not adopted. Its results swing by ±$1k with small multiplier changes, which is the size of single-day noise, and the
one winning combination is surrounded by losing neighbours. The gain of v5 over v4 ($633) is 12 messages not wasted, which is
mechanical and not a fit.

Honest summary: the probing found a wrong belief (R4), a cleaner model (one competitor, replacement, thresholds in spreads)
and $633. It did not find a way past the one-slot bottleneck, and the code reading says there is none on the exchange side.

Earlier note on the free-line value FB: the constant 8–16 sweep is flat ($124k–$126k); the online estimate sits near 11.3.
