**Table 1.** Where C2C's gain over the receiver comes from (MMLU-Redux / ARC-C). Rows (a)-(b) and (i): released fuser at full data; (c)-(g): the 10% recipe, reference gain = own fuser C.

| component | how it is isolated | MMLU-Redux | ARC-C | share of the reference gain (MMLU / ARC) |
|---|---|---|---|---|
| (a) C2C gain over the receiver, released fuser, our harness | A − receiver | +7.83 | +14.61 | 100% (reference for (b)) |
| (b) item-level sharer content at test time | A − E (one greedy run each) | −0.07 | +0.87 | −1% / 6% |
| (b′) same, pooled over 19,624 items of all four sets, paired SE | A − E, E split | +0.18 (0.12) pooled | | 2% of +10.55 (derived) |
| (c) C2C gain at 10% data, own fuser C (3 seeds) | C − receiver | +3.74 | +8.35 | 100% (reference for (d)-(g)) |
| (d) second model replaced by a copy of the receiver | S − receiver (3 seeds) | +4.84 | +9.25 | 129% / 111% (derived) |
| (e) item-matched sharer caches removed from training | N − receiver (3 seeds) | +4.42 | +8.61 | 118% / 103% (derived) |
| (f) sharer and projector removed, parameter-matched LoRA r768 on the receiver | L768 − receiver (3 seeds) | +2.42 | +9.31 | 65% / 111% (derived) |
| (g) sharer and projector removed, LoRA r32 (4% of the projector) | L32 − receiver (3 seeds) | +4.81 | +9.69 | 129% / 116% (derived) |
| (h) sharer removed from the text channel | T − A two-stage (receiver writes its own text) | +0.92 | +0.09 | — |
| (i) sharer and projector removed at full data, LoRA r32 (1 seed) | L32-full − receiver vs (a) | +7.48 | +12.00 | 96% / 82% (derived) |

Source: `writeup/01-c2c-note.md` Section 4.1 (each cell cites `experiments/c2c/results.jsonl`).
