# Crop: top (fixed 45 % vs skyline) and bottom cut (800 frames vs API image)

Sky model on 252 API images: 50 ms median (this machine), skyline found and used on 227, too low (> 60%) on 22; skyline top cut: median 0.37, p10 0.25, p90 0.47 of the height; below 45 %: 16% of poses

|                     |   valid |   valid_night |   disagree_3px |   disagree_median_px |
|:--------------------|--------:|--------------:|---------------:|---------------------:|
| ('fixed 45%', 0.0)  |   0.641 |         0.571 |          0.002 |                0.089 |
| ('fixed 45%', 0.05) |   0.625 |         0.143 |          0.000 |                0.057 |
| ('fixed 45%', 0.1)  |   0.621 |         0.143 |          0.000 |                0.052 |
| ('fixed 45%', 0.15) |   0.626 |         0.143 |          0.000 |                0.096 |
| ('skyline', 0.0)    |   0.677 |         0.714 |          0.002 |                0.072 |
| ('skyline', 0.05)   |   0.667 |         0.286 |          0.000 |                0.050 |
| ('skyline', 0.1)    |   0.674 |         0.286 |          0.002 |                0.056 |
| ('skyline', 0.15)   |   0.684 |         0.429 |          0.002 |                0.093 |
