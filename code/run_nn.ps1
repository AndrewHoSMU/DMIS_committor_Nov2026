# Network round (N1, N2, N3), two queues sharing the GPU.  usage: powershell -File run_nn.ps1 <1|2>
# Common: mixed points, batch 16384, 20k steps, EMA, float32 (float64 at h = 1e-5).
param([int]$queue = 1)
Set-Location $PSScriptRoot
$common = "--batch 16384 --dtype 32 --eval_every 2000"
if ($queue -eq 1) {
    # N1: the additive ansatz on the three systems, 3 seeds; then N2 on the triple-well
    foreach ($s in "tw", "mb", "rmb") {
        python nn.py $s --h 1e-3 --seeds 0,1,2 $common.Split(" ") > "results/nn_${s}_N1_lin_log.txt"
    }
    foreach ($h in "1e-3", "1e-4") {
        foreach ($c in "none", "cv", "cv+mult") {
            python nn.py tw --h $h --ctrl $c --seeds 0 $common.Split(" ") > "results/nn_tw_N2_${c}_h${h}_log.txt"
        }
    }
    python nn.py tw --h 1e-4 --ctrl mult --seeds 0 $common.Split(" ") > "results/nn_tw_N2_mult_h1e-4_log.txt"
    foreach ($c in "mult", "none") {
        python nn.py tw --h 1e-5 --ctrl $c --seeds 0 --batch 16384 --dtype 64 --eval_every 2000 > "results/nn_tw_N2_${c}_h1e-5_log.txt"
    }
    # N3-lite: point distributions on the triple-well
    foreach ($p in "uniform", "rho", "paths") {
        python nn.py tw --h 1e-3 --pts $p --seeds 0 $common.Split(" ") > "results/nn_tw_N3_${p}_log.txt"
    }
} else {
    # N1: the paper's ansatz on the three systems, 3 seeds; then N2 on Mueller-Brown
    foreach ($s in "tw", "mb", "rmb") {
        python nn.py $s --h 1e-3 --ansatz paper --seeds 0,1,2 $common.Split(" ") > "results/nn_${s}_N1_paper_log.txt"
    }
    foreach ($h in "1e-3", "1e-4") {
        foreach ($c in "none", "cv", "cv+mult") {
            python nn.py mb --h $h --ctrl $c --seeds 0 $common.Split(" ") > "results/nn_mb_N2_${c}_h${h}_log.txt"
        }
    }
    python nn.py mb --h 1e-4 --ctrl mult --seeds 0 $common.Split(" ") > "results/nn_mb_N2_mult_h1e-4_log.txt"
    # N3-lite on Mueller-Brown; rugged MB with doubled width
    foreach ($p in "uniform", "rho", "paths") {
        python nn.py mb --h 1e-3 --pts $p --seeds 0 $common.Split(" ") > "results/nn_mb_N3_${p}_log.txt"
    }
    python nn.py rmb --h 1e-3 --width 2 --seeds 0 $common.Split(" ") > "results/nn_rmb_N1_w2_log.txt"
}
