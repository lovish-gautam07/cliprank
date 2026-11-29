N = 25 videos from 12 channels (languages: en 21, hi 4); k = 3 clips per video, true peaks = top 3 replay buckets after the intro cut-off; 95% bootstrap intervals over videos (2000 resamples, seed 0).

| method | Hit@3 | 95% CI | NDCG@3 | 95% CI | mean clip s |
|---|---|---|---|---|---|
| rules (all features) | 0.20 | 0.04 to 0.36 | 0.091 | 0.051 to 0.137 | 28.2 |
| position (earliest first) | 0.24 | 0.08 to 0.44 | 0.195 | 0.132 to 0.263 | 24.0 |
| heatmap (oracle) | 1.00 | 1.00 to 1.00 | 0.908 | 0.859 to 0.951 | 23.7 |
| only hook | 0.24 | 0.08 to 0.40 | 0.171 | 0.103 to 0.252 | 24.0 |
| only energy | 0.24 | 0.08 to 0.40 | 0.151 | 0.087 to 0.232 | 23.7 |
| only energy_var | 0.28 | 0.12 to 0.48 | 0.164 | 0.097 to 0.243 | 24.5 |
| only pace | 0.08 | 0.00 to 0.20 | 0.089 | 0.053 to 0.134 | 23.4 |
| only questions | 0.32 | 0.16 to 0.52 | 0.160 | 0.104 to 0.218 | 22.8 |
| only first_person | 0.24 | 0.08 to 0.40 | 0.142 | 0.088 to 0.209 | 24.1 |
| only second_person | 0.28 | 0.12 to 0.48 | 0.146 | 0.091 to 0.208 | 24.1 |
| only dangling_start | 0.28 | 0.12 to 0.48 | 0.194 | 0.126 to 0.270 | 23.6 |
| only pause_ratio | 0.40 | 0.20 to 0.60 | 0.158 | 0.098 to 0.226 | 23.5 |
| only length_fit | 0.32 | 0.12 to 0.52 | 0.126 | 0.080 to 0.178 | 35.0 |
| random (1000 draws) | 0.33 | 0.28 to 0.39 | 0.139 | 0.138 to 0.141 | 39.7 |

| paired difference | mean | 95% CI (videos) | 95% CI (channels) |
|---|---|---|---|
| rules - random (1000 draws), hit | -0.134 | -0.263 to +0.014 | -0.244 to +0.018 |
| rules - random (1000 draws), ndcg | -0.048 | -0.086 to -0.004 | -0.097 to -0.004 |
| rules - position (earliest first), hit | -0.040 | -0.200 to +0.120 | -0.143 to +0.154 |
| rules - position (earliest first), ndcg | -0.104 | -0.187 to -0.024 | -0.192 to -0.019 |
