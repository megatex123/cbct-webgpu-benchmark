# CBCT WebGL2 vs WebGPU benchmark report

Runs: 540 total, 540 successful, 0 failed.


## WebGL2 vs WebGPU (frame time, paired by condition)

speedup = WebGL frame time / WebGPU frame time (above 1 = WebGPU faster)

| device       | mode   |   pairs |   webgl_fps_median |   webgpu_fps_median |   speedup_geomean |   webgpu_faster_pct |   wilcoxon_p |   rank_biserial |
|:-------------|:-------|--------:|-------------------:|--------------------:|------------------:|--------------------:|-------------:|----------------:|
| ideapad-680m | bone   |      30 |            164.11  |              161.46 |            0.9818 |             36.6667 |       0.7669 |         -0.0677 |
| ideapad-680m | mip    |      30 |            208.33  |              212.77 |            0.963  |             40      |       0.713  |         -0.0782 |
| ideapad-680m | teeth  |      30 |            183.505 |              170.95 |            0.9868 |             43.3333 |       0.7822 |          0.0608 |
| ideapad-680m | all    |      90 |            181.82  |              172.41 |            0.9771 |             40      |       0.8156 |         -0.0298 |


## Median idle time between frames (ms); should be similar for both APIs

| device       |   webgl |   webgpu |
|:-------------|--------:|---------:|
| ideapad-680m |     0.6 |     0.13 |


## Share of conditions at 30 FPS or more

|                                 |   webgl |   webgpu |
|:--------------------------------|--------:|---------:|
| ('ideapad-680m', 0.5, 'bone')   |       1 |        1 |
| ('ideapad-680m', 0.5, 'mip')    |       1 |        1 |
| ('ideapad-680m', 0.5, 'teeth')  |       1 |        1 |
| ('ideapad-680m', 0.75, 'bone')  |       1 |        1 |
| ('ideapad-680m', 0.75, 'mip')   |       1 |        1 |
| ('ideapad-680m', 0.75, 'teeth') |       1 |        1 |
| ('ideapad-680m', 1.0, 'bone')   |       1 |        1 |
| ('ideapad-680m', 1.0, 'mip')    |       1 |        1 |
| ('ideapad-680m', 1.0, 'teeth')  |       1 |        1 |


## Image fidelity, WebGPU vs WebGL2

| mode   |   ssim_mean |   ssim_min |   psnr_mean |
|:-------|------------:|-----------:|------------:|
| bone   |           1 |          1 |     81.8959 |
| mip    |           1 |          1 |     86.1871 |
| teeth  |           1 |          1 |     82.4167 |
