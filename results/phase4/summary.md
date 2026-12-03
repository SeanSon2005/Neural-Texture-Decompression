# Phase 4 results

Platform: SimX, 1 cluster x 1 core, 4 warps, 8 threads, TEX + int8 TCU; H=32; 4 decoder warps; 1024 requests per point; capacity C = 1.828 requests/kcycle (batched tensor, 8 materials, saturated). Every point decoded bit-exactly and retired every request exactly once. repo bea797ea, vortex ad75fcb57.

### E1 baselines

| path | workload | load | req/kcyc | occupancy | P95 (kcyc) | mean (kcyc) | TCU uops/kcyc | useful uops/kcyc | LSU wt B/req | DRAM wt B/req |
|---|---|---|---|---|---|---|---|---|---|---|
| scalar | mix1 | sat | 0.202 | 0.970 | 4888.6 | 2657.0 | 0.0 | 0.0 | 2592 | 122.5 |
| unbatched tensor | mix1 | sat | 1.848 | 0.970 | 529.0 | 290.8 | 68.6 | 66.5 | 446 | 18.4 |
| batched tensor, W = inf | mix1 | sat | 1.907 | 1.000 | 518.7 | 277.8 | 68.7 | 68.7 | 432 | 18.3 |
| scalar | mix8 | sat | 0.179 | 0.970 | 5527.1 | 2998.0 | 0.0 | 0.0 | 2592 | 1215.1 |
| unbatched tensor | mix8 | sat | 0.290 | 0.141 | 3361.2 | 1774.4 | 73.7 | 10.4 | 3054 | 1333.4 |
| batched tensor, W = inf | mix8 | sat | 1.828 | 0.977 | 526.6 | 282.3 | 67.3 | 65.8 | 442 | 262.3 |


### E2 batch size

| B | load | req/kcyc | occupancy | P95 (kcyc) | mean (kcyc) | TCU uops/kcyc |
|---|---|---|---|---|---|---|
| 8 | 0.6C | 1.054 | 0.977 | 83.4 | 42.2 | 38.8 |
| 16 | 0.6C | 1.035 | 0.977 | 145.1 | 75.1 | 38.1 |
| 32 | 0.6C | 1.003 | 0.977 | 276.0 | 144.2 | 37.0 |
| 64 | 0.6C | 0.920 | 0.977 | 511.1 | 283.7 | 33.9 |
| 8 | sat | 1.828 | 0.977 | 526.6 | 282.3 | 67.3 |
| 16 | sat | 1.837 | 0.977 | 524.6 | 281.5 | 67.7 |
| 32 | sat | 1.827 | 0.977 | 528.2 | 284.7 | 67.3 |
| 64 | sat | 1.845 | 0.977 | 522.6 | 280.6 | 68.0 |


### Answer: batching gain within the latency bound (E3, 8 interleaved materials)

Bound: P95 <= 2x unbatched-tensor P95 at the same arrival rate and mix (docs/PROPOSAL.md). Best = the lowest-P95 batched point within the bound whose throughput is within 1% of the best such point.

| load | unbatched req/kcyc | unbatched P95 (kcyc) | best W | batched req/kcyc | throughput gain | batched P95 (kcyc) | P95 ratio | occupancy |
|---|---|---|---|---|---|---|---|---|
| 0.1C | 0.181 | 29.5 | 4096.0 | 0.181 | 1.00x | 30.6 | 1.04 | 0.136 |
| 0.3C | 0.288 | 1576.0 | 65536.0 | 0.527 | 1.83x | 81.9 | 0.05 | 0.630 |
| 0.6C | 0.289 | 2475.2 | 65536.0 | 1.055 | 3.65x | 75.5 | 0.03 | 0.927 |
| 0.9C | 0.289 | 2806.2 | 65536.0 | 1.609 | 5.57x | 61.6 | 0.02 | 0.977 |
| sat | 0.290 | 3361.2 | 65536.0 | 1.828 | 6.30x | 526.6 | 0.16 | 0.977 |

### E3 wait vs load

| path | W | load | req/kcyc | occupancy | P95 (kcyc) | mean (kcyc) | buffer wait (kcyc) | service (kcyc) |
|---|---|---|---|---|---|---|---|---|
| batched tensor | 0.0 | 0.1C | 0.181 | 0.125 | 32.3 | 19.4 | 0.0 | 19.4 |
| batched tensor | 1024.0 | 0.1C | 0.181 | 0.127 | 32.7 | 20.1 | 1.0 | 19.0 |
| batched tensor | 4096.0 | 0.1C | 0.181 | 0.136 | 30.6 | 21.3 | 3.9 | 17.4 |
| batched tensor | 16384.0 | 0.1C | 0.181 | 0.172 | 32.7 | 29.8 | 14.1 | 15.8 |
| batched tensor | 65536.0 | 0.1C | 0.180 | 0.303 | 81.4 | 62.2 | 46.5 | 15.7 |
| batched tensor | 262144.0 | 0.1C | 0.180 | 0.771 | 278.3 | 141.7 | 125.2 | 16.5 |
| batched tensor | inf | 0.1C | 0.180 | 0.977 | 414.5 | 169.8 | 153.2 | 16.6 |
| unbatched tensor | - | 0.1C | 0.181 | 0.129 | 29.5 | 18.6 | 3.1 | 15.5 |
| batched tensor | 0.0 | 0.3C | 0.256 | 0.125 | 1996.1 | 1063.9 | 0.0 | 249.2 |
| batched tensor | 1024.0 | 0.3C | 0.262 | 0.128 | 1902.9 | 1000.1 | 1.0 | 241.4 |
| batched tensor | 4096.0 | 0.3C | 0.294 | 0.144 | 1504.8 | 807.1 | 3.9 | 211.9 |
| batched tensor | 16384.0 | 0.3C | 0.515 | 0.258 | 95.1 | 64.1 | 12.0 | 52.1 |
| batched tensor | 65536.0 | 0.3C | 0.527 | 0.630 | 81.9 | 52.4 | 35.8 | 16.6 |
| batched tensor | 262144.0 | 0.3C | 0.528 | 0.977 | 157.3 | 68.9 | 52.3 | 16.6 |
| batched tensor | inf | 0.3C | 0.528 | 0.977 | 157.3 | 68.9 | 52.3 | 16.6 |
| unbatched tensor | - | 0.3C | 0.288 | 0.141 | 1576.0 | 843.7 | 206.0 | 15.6 |
| batched tensor | 0.0 | 0.6C | 0.256 | 0.125 | 2905.9 | 1540.0 | 0.0 | 254.4 |
| batched tensor | 1024.0 | 0.6C | 0.266 | 0.130 | 2775.5 | 1447.2 | 1.0 | 244.8 |
| batched tensor | 4096.0 | 0.6C | 0.300 | 0.147 | 2361.0 | 1181.8 | 3.8 | 215.8 |
| batched tensor | 16384.0 | 0.6C | 0.599 | 0.301 | 733.7 | 350.4 | 11.2 | 102.1 |
| batched tensor | 65536.0 | 0.6C | 1.055 | 0.927 | 75.5 | 41.2 | 24.1 | 17.1 |
| batched tensor | 262144.0 | 0.6C | 1.054 | 0.977 | 83.4 | 42.2 | 24.8 | 17.3 |
| batched tensor | inf | 0.6C | 1.054 | 0.977 | 83.4 | 42.2 | 24.8 | 17.3 |
| unbatched tensor | - | 0.6C | 0.289 | 0.141 | 2475.2 | 1314.1 | 211.4 | 15.6 |
| batched tensor | 0.0 | 0.9C | 0.255 | 0.125 | 3240.7 | 1713.8 | 0.0 | 256.1 |
| batched tensor | 1024.0 | 0.9C | 0.267 | 0.130 | 3079.8 | 1609.3 | 1.0 | 244.8 |
| batched tensor | 4096.0 | 0.9C | 0.301 | 0.148 | 2646.7 | 1306.0 | 3.8 | 214.7 |
| batched tensor | 16384.0 | 0.9C | 0.611 | 0.308 | 1016.4 | 480.6 | 11.4 | 102.3 |
| batched tensor | 65536.0 | 0.9C | 1.609 | 0.977 | 61.6 | 35.8 | 15.9 | 19.9 |
| batched tensor | 262144.0 | 0.9C | 1.609 | 0.977 | 61.6 | 35.8 | 15.9 | 19.9 |
| batched tensor | inf | 0.9C | 1.609 | 0.977 | 61.6 | 35.8 | 15.9 | 19.9 |
| unbatched tensor | - | 0.9C | 0.289 | 0.141 | 2806.2 | 1488.1 | 212.9 | 15.6 |
| batched tensor | 0.0 | sat | 0.255 | 0.125 | 3804.4 | 2011.3 | 0.0 | 257.2 |
| batched tensor | 1024.0 | sat | 0.308 | 0.151 | 3134.1 | 1464.3 | 0.9 | 214.5 |
| batched tensor | 4096.0 | sat | 0.352 | 0.173 | 2750.4 | 1235.4 | 3.5 | 187.2 |
| batched tensor | 16384.0 | sat | 0.593 | 0.295 | 1632.2 | 784.3 | 11.0 | 108.3 |
| batched tensor | 65536.0 | sat | 1.828 | 0.977 | 526.6 | 282.3 | 13.5 | 36.0 |
| batched tensor | 262144.0 | sat | 1.828 | 0.977 | 526.6 | 282.3 | 13.5 | 36.0 |
| batched tensor | inf | sat | 1.828 | 0.977 | 526.6 | 282.3 | 13.5 | 36.0 |
| unbatched tensor | - | sat | 0.290 | 0.141 | 3361.2 | 1774.4 | 213.3 | 15.6 |


### E4 capacity

| Q | S | req/kcyc | occupancy | P95 (kcyc) | mean (kcyc) | backpressure cyc |
|---|---|---|---|---|---|---|
| 16 | 1 | 0.290 | 0.141 | 2793.7 | 1474.4 | 3513624 |
| 32 | 1 | 0.290 | 0.141 | 2793.7 | 1474.4 | 3513624 |
| 64 | 1 | 0.290 | 0.141 | 2793.7 | 1474.4 | 3513624 |
| 128 | 1 | 0.290 | 0.141 | 2793.7 | 1474.4 | 3513624 |
| 256 | 1 | 0.290 | 0.141 | 2793.7 | 1474.4 | 3513624 |
| 16 | 2 | 0.330 | 0.162 | 2396.1 | 1256.1 | 3081559 |
| 32 | 2 | 0.330 | 0.162 | 2396.1 | 1256.1 | 3081559 |
| 64 | 2 | 0.330 | 0.162 | 2396.1 | 1256.1 | 3081559 |
| 128 | 2 | 0.330 | 0.162 | 2396.1 | 1256.1 | 3081559 |
| 256 | 2 | 0.330 | 0.162 | 2396.1 | 1256.1 | 3081559 |
| 16 | 4 | 0.500 | 0.248 | 1399.1 | 740.4 | 2008435 |
| 32 | 4 | 0.499 | 0.248 | 1400.1 | 739.7 | 2012326 |
| 64 | 4 | 0.499 | 0.248 | 1400.1 | 739.7 | 2012326 |
| 128 | 4 | 0.499 | 0.248 | 1400.1 | 739.7 | 2012326 |
| 256 | 4 | 0.499 | 0.248 | 1400.1 | 739.7 | 2012326 |
| 16 | 8 | 0.893 | 0.456 | 514.2 | 281.5 | 1089064 |
| 32 | 8 | 1.571 | 0.865 | 61.8 | 42.7 | 516518 |
| 64 | 8 | 1.609 | 0.977 | 61.6 | 35.8 | 0 |
| 128 | 8 | 1.609 | 0.977 | 61.6 | 35.8 | 0 |
| 256 | 8 | 1.609 | 0.977 | 61.6 | 35.8 | 0 |


### E5 access patterns (and E6 weight traffic)

| path | workload | load | req/kcyc | occupancy | P95 (kcyc) | mean (kcyc) | TCU uops/kcyc | useful uops/kcyc | LSU wt B/req | DRAM wt B/req |
|---|---|---|---|---|---|---|---|---|---|---|
| batched tensor, W = inf | mix1 | 0.6C | 1.075 | 1.000 | 24.6 | 19.6 | 38.7 | 38.7 | 432 | 19.0 |
| batched tensor, W = 65536 | mix1 | 0.6C | 1.075 | 1.000 | 24.6 | 19.6 | 38.7 | 38.7 | 432 | 19.0 |
| unbatched tensor | mix1 | 0.6C | 1.066 | 0.559 | 30.2 | 22.8 | 68.7 | 38.4 | 773 | 26.7 |
| batched tensor, W = inf | mix1 | sat | 1.907 | 1.000 | 518.7 | 277.8 | 68.7 | 68.7 | 432 | 18.3 |
| unbatched tensor | mix1 | sat | 1.848 | 0.970 | 529.0 | 290.8 | 68.6 | 66.5 | 446 | 18.4 |
| batched tensor, W = inf | mix2 | 0.6C | 1.075 | 0.992 | 32.7 | 22.7 | 39.0 | 38.7 | 435 | 69.6 |
| batched tensor, W = 65536 | mix2 | 0.6C | 1.075 | 0.992 | 32.7 | 22.7 | 39.0 | 38.7 | 435 | 69.6 |
| unbatched tensor | mix2 | 0.6C | 0.480 | 0.235 | 1149.6 | 621.0 | 73.4 | 17.3 | 1836 | 294.7 |
| batched tensor, W = inf | mix2 | sat | 1.859 | 0.992 | 520.9 | 279.8 | 67.5 | 66.9 | 435 | 71.8 |
| unbatched tensor | mix2 | sat | 0.478 | 0.235 | 2049.8 | 1091.4 | 73.1 | 17.2 | 1836 | 285.4 |
| batched tensor, W = inf | mix4 | 0.6C | 1.058 | 0.992 | 50.7 | 29.4 | 38.4 | 38.1 | 435 | 127.4 |
| batched tensor, W = 65536 | mix4 | 0.6C | 1.058 | 0.992 | 50.7 | 29.4 | 38.4 | 38.1 | 435 | 127.4 |
| unbatched tensor | mix4 | 0.6C | 0.336 | 0.164 | 1995.9 | 1071.4 | 73.7 | 12.1 | 2629 | 602.1 |
| batched tensor, W = inf | mix4 | sat | 1.852 | 0.992 | 521.7 | 280.0 | 67.2 | 66.7 | 435 | 133.1 |
| unbatched tensor | mix4 | sat | 0.337 | 0.165 | 2877.6 | 1530.5 | 73.8 | 12.1 | 2626 | 599.1 |
| batched tensor, W = inf | mix8 | 0.6C | 1.054 | 0.977 | 83.4 | 42.2 | 38.8 | 38.0 | 442 | 263.2 |
| batched tensor, W = 65536 | mix8 | 0.6C | 1.055 | 0.927 | 75.5 | 41.2 | 40.9 | 38.0 | 466 | 278.1 |
| unbatched tensor | mix8 | 0.6C | 0.289 | 0.141 | 2475.2 | 1314.1 | 73.6 | 10.4 | 3058 | 1330.1 |
| batched tensor, W = inf | mix8 | sat | 1.828 | 0.977 | 526.6 | 282.3 | 67.3 | 65.8 | 442 | 262.3 |
| unbatched tensor | mix8 | sat | 0.290 | 0.141 | 3361.2 | 1774.4 | 73.7 | 10.4 | 3054 | 1333.4 |
| batched tensor, W = inf | zipf8 | 0.6C | 1.047 | 0.970 | 104.9 | 41.4 | 38.9 | 37.7 | 446 | 214.6 |
| batched tensor, W = 65536 | zipf8 | 0.6C | 1.048 | 0.831 | 81.4 | 38.8 | 45.4 | 37.7 | 520 | 275.6 |
| unbatched tensor | zipf8 | 0.6C | 0.312 | 0.152 | 2239.5 | 1198.3 | 73.6 | 11.2 | 2835 | 1043.9 |
| batched tensor, W = inf | zipf8 | sat | 1.820 | 0.970 | 527.7 | 283.4 | 67.6 | 65.5 | 446 | 214.0 |
| unbatched tensor | zipf8 | sat | 0.311 | 0.153 | 3122.9 | 1660.4 | 73.5 | 11.2 | 2832 | 1030.7 |
| batched tensor, W = inf | run4 | 0.6C | 1.075 | 1.000 | 88.4 | 32.7 | 38.7 | 38.7 | 432 | 215.6 |
| batched tensor, W = 65536 | run4 | 0.6C | 1.057 | 0.921 | 79.1 | 32.3 | 41.3 | 38.1 | 469 | 238.5 |
| unbatched tensor | run4 | 0.6C | 1.054 | 0.536 | 39.4 | 29.9 | 70.9 | 38.0 | 807 | 354.9 |
| batched tensor, W = inf | run4 | sat | 1.875 | 1.000 | 523.1 | 281.9 | 67.5 | 67.5 | 432 | 223.4 |
| unbatched tensor | run4 | sat | 1.076 | 0.547 | 909.0 | 484.3 | 70.8 | 38.7 | 790 | 349.9 |
| batched tensor, W = inf | run16 | 0.6C | 1.075 | 1.000 | 24.6 | 19.6 | 38.7 | 38.7 | 432 | 114.4 |
| batched tensor, W = 65536 | run16 | 0.6C | 1.075 | 1.000 | 24.6 | 19.6 | 38.7 | 38.7 | 432 | 114.4 |
| unbatched tensor | run16 | 0.6C | 1.073 | 0.556 | 29.4 | 22.3 | 69.4 | 38.6 | 776 | 159.3 |
| batched tensor, W = inf | run16 | sat | 1.874 | 1.000 | 523.4 | 282.6 | 67.5 | 67.5 | 432 | 111.9 |
| unbatched tensor | run16 | sat | 1.844 | 0.970 | 532.2 | 293.6 | 68.5 | 66.4 | 446 | 111.6 |
| batched tensor, W = inf | run64 | 0.6C | 1.075 | 1.000 | 24.6 | 19.5 | 38.7 | 38.7 | 432 | 63.4 |
| batched tensor, W = 65536 | run64 | 0.6C | 1.075 | 1.000 | 24.6 | 19.5 | 38.7 | 38.7 | 432 | 63.4 |
| unbatched tensor | run64 | 0.6C | 1.075 | 0.554 | 28.2 | 21.2 | 69.8 | 38.7 | 780 | 100.1 |
| batched tensor, W = inf | run64 | sat | 1.909 | 1.000 | 515.9 | 277.4 | 68.7 | 68.7 | 432 | 61.3 |
| unbatched tensor | run64 | sat | 1.844 | 0.970 | 536.9 | 294.2 | 68.5 | 66.4 | 446 | 61.2 |
| batched tensor, W = inf | screen8 | 0.6C | 1.056 | 0.977 | 72.9 | 34.2 | 38.9 | 38.0 | 442 | 109.8 |
| batched tensor, W = 65536 | screen8 | 0.6C | 1.073 | 0.941 | 65.9 | 27.3 | 41.0 | 38.6 | 459 | 116.3 |
| unbatched tensor | screen8 | 0.6C | 1.064 | 0.533 | 40.3 | 27.8 | 71.8 | 38.3 | 810 | 177.5 |
| batched tensor, W = inf | screen8 | sat | 1.903 | 0.977 | 504.3 | 270.5 | 70.1 | 68.5 | 442 | 112.8 |
| unbatched tensor | screen8 | sat | 1.192 | 0.595 | 833.1 | 437.5 | 72.1 | 42.9 | 726 | 170.2 |


### E7 quality and size (1024^2 textures, 8 channels, full-resolution reference decode)

| H | mean PSNR all (dB) | albedo | normal | roughness | AO | height | feature bytes | weight bytes | total bytes | compression vs raw |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 26.96 | 27.67 | 25.32 | 30.07 | 27.22 | 30.74 | 3481600 | 8448 | 3490112 | 19.23x |
| 32 | 27.45 | 28.12 | 25.74 | 30.69 | 27.85 | 31.18 | 3481600 | 20736 | 3502400 | 19.16x |
| 64 | 27.79 | 28.42 | 26.34 | 30.84 | 27.93 | 31.39 | 3481600 | 57600 | 3539264 | 18.96x |

Per-channel means skip values above 80 dB (Metal032's constant AO decodes exactly). Per-material values: results/ntc_quality_size.csv; 128^2 images decoded on Vortex: results/phase2_images/.
