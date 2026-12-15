# Bank size vs corrected frames

Frames 4926 (pose changes > 100 px excluded: 1.4%).

## How often the camera is off its API image

|         |   frames |
|:--------|---------:|
| > 1 px  |    0.874 |
| > 2 px  |    0.724 |
| > 5 px  |    0.436 |
| > 10 px |    0.154 |
| > 20 px |    0.045 |
| > 50 px |    0.016 |

Offset change (corrected frames, px): share above threshold

|         |   vs_pose_median |   vs_previous_frame |
|:--------|-----------------:|--------------------:|
| > 1 px  |            0.781 |               0.724 |
| > 2 px  |            0.580 |               0.537 |
| > 5 px  |            0.249 |               0.285 |
| > 10 px |            0.065 |               0.075 |
| > 20 px |            0.024 |               0.033 |

Poses with no frame > 5 px: 10%; poses with > 50 % of frames > 5 px: 38%

## Policies

| policy                |   size |   corrected |   corrected_night |   risk_moved_>2px |   risk_moved_>5px |   risk_moved_>10px |   unknown_shift |
|:----------------------|-------:|------------:|------------------:|------------------:|------------------:|-------------------:|----------------:|
| API only              |      1 |       0.650 |             0.246 |             0.149 |             0.097 |              0.042 |           0.157 |
| midday, last 1        |      2 |       0.709 |             0.362 |             0.100 |             0.066 |              0.027 |           0.157 |
| midday+night, last 1  |      3 |       0.715 |             0.464 |             0.095 |             0.061 |              0.022 |           0.157 |
| midday, last 2        |      3 |       0.718 |             0.406 |             0.092 |             0.059 |              0.025 |           0.157 |
| midday, last 3        |      4 |       0.722 |             0.435 |             0.088 |             0.056 |              0.022 |           0.157 |
| midday+night, last 2  |      5 |       0.723 |             0.464 |             0.088 |             0.056 |              0.021 |           0.157 |
| 4 slots, last 1       |      5 |       0.759 |             0.493 |             0.059 |             0.038 |              0.016 |           0.157 |
| midday+night, last 3  |      7 |       0.725 |             0.464 |             0.086 |             0.055 |              0.021 |           0.157 |
| midday, last 6        |      7 |       0.726 |             0.435 |             0.086 |             0.055 |              0.022 |           0.157 |
| 4 slots, last 2       |      9 |       0.765 |             0.493 |             0.055 |             0.036 |              0.015 |           0.157 |
| midday, last 12       |     13 |       0.727 |             0.435 |             0.084 |             0.054 |              0.022 |           0.157 |
| midday+night, last 6  |     13 |       0.728 |             0.464 |             0.084 |             0.054 |              0.020 |           0.157 |
| 4 slots, last 3       |     13 |       0.766 |             0.493 |             0.055 |             0.035 |              0.015 |           0.157 |
| midday+night, last 12 |     25 |       0.729 |             0.464 |             0.083 |             0.053 |              0.020 |           0.157 |
| 4 slots, last 6       |     25 |       0.768 |             0.493 |             0.053 |             0.034 |              0.014 |           0.157 |
| 4 slots, last 12      |     49 |       0.769 |             0.493 |             0.053 |             0.034 |              0.014 |           0.157 |
