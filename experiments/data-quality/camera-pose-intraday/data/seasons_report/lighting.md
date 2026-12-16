# Time of day vs lighting (data/alerts)

7884 pairs of day frames of the same pose, < 7 days apart, 23 poses. Cells: share registered (cc >= 0.5) and number of pairs.

## Hour gap, frames with a similar contrast (< 15 % apart)

| hour_gap   | registered   |
|:-----------|:-------------|
| [0, 1)     | 96% (969)    |
| [1, 2)     | 93% (687)    |
| [2, 3)     | 91% (615)    |
| [3, 4)     | 87% (512)    |
| [4, 6)     | 89% (778)    |
| [6, 12)    | 82% (930)    |

## Contrast gap, frames less than 1 h apart in time of day

| contrast_gap   | registered   |
|:---------------|:-------------|
| < 15 %         | 96% (969)    |
| 15-30 %        | 95% (359)    |
| 30-60 %        | 87% (126)    |
| > 60 %         | 71% (34)     |

## Brightness gap, frames less than 1 h apart in time of day

| bright_gap   | registered   |
|:-------------|:-------------|
| < 15 %       | 97% (985)    |
| 15-30 %      | 92% (254)    |
| 30-60 %      | 85% (168)    |
| > 60 %       | 83% (81)     |

## Hour gap x contrast gap

| hour_gap   | < 15 %    | 15-30 %   | 30-60 %   | > 60 %   |
|:-----------|:----------|:----------|:----------|:---------|
| [0, 1)     | 96% (969) | 95% (359) | 87% (126) | 71% (34) |
| [1, 2)     | 93% (687) | 97% (273) | 88% (142) | 62% (24) |
| [2, 3)     | 91% (615) | 94% (299) | 95% (145) | 95% (19) |
| [3, 4)     | 87% (512) | 90% (235) | 86% (147) | 59% (32) |
| [4, 6)     | 89% (778) | 88% (414) | 79% (188) | 47% (60) |
| [6, 12)    | 82% (930) | 80% (516) | 80% (279) | 49% (68) |

## One frame at 11-13 h UTC, by the hour of the other (UTC), all / similar contrast

|   other | all       | similar contrast   |
|--------:|:----------|:-------------------|
|       5 | 84% (58)  | 88% (33)           |
|       6 | 79% (174) | 88% (80)           |
|       7 | 85% (208) | 91% (106)          |
|       8 | 93% (199) | 93% (128)          |
|       9 | 95% (169) | 93% (112)          |
|      10 | 90% (279) | 90% (185)          |
|      11 | 97% (229) | 98% (156)          |
|      12 | 96% (257) | 97% (182)          |
|      13 | 99% (240) | 99% (136)          |
|      14 | 94% (268) | 92% (168)          |
|      15 | 89% (240) | 92% (135)          |
|      16 | 85% (232) | 83% (109)          |
|      17 | 92% (124) | 93% (75)           |
|      18 | 65% (17)  | 64% (11)           |

## Slots of the two frames (UTC: morning < 10 h, midday 10-14 h, evening >= 14 h)

| hours                  | registered   |
|:-----------------------|:-------------|
| ('evening', 'evening') | 93% (917)    |
| ('evening', 'midday')  | 90% (1787)   |
| ('evening', 'morning') | 80% (1566)   |
| ('midday', 'midday')   | 95% (1020)   |
| ('midday', 'morning')  | 86% (1688)   |
| ('morning', 'morning') | 89% (906)    |
