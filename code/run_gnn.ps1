# Network round on the non-overdamped systems (gnn.py), GPU queues.  usage: powershell -File run_gnn.ps1 <1|2|3>
# Main line: cv+mult, h = 1e-3, batch 2^14, EMA, layer exclusion dcut (the chain's committor is not the continuous one
# within ~sigma sqrt(h) of an absorbing set; see RESULTS2.md).
param([int]$queue = 1)
Set-Location $PSScriptRoot
$common = "--batch 16384 --dtype 32 --eval_every 2000"
if ($queue -eq 1) {
    $dc = "--bridge 1"       # udw: the Brownian-bridge absorption is the fix here (the layer exclusion is harmful, RESULTS2.md)
    python gnn.py udw --ctrl cv+mult --seeds 0,1,2 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_main_lin_log.txt"
    python gnn.py udw --ctrl cv+mult --ansatz paper --seeds 0,1,2 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_main_paper_log.txt"
    foreach ($c in "none", "mult", "cv") {
        python gnn.py udw --ctrl $c --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_ctrl_${c}_log.txt"
    }
    foreach ($c in "cv+mult", "mult", "none") {
        python gnn.py udw --ctrl $c --h 1e-4 --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_h1e-4_${c}_log.txt"
    }
    python gnn.py udw --pts uniform --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_pts_uniform_log.txt"
    python gnn.py udw --pts paths --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_pts_paths_log.txt"
    python gnn.py udw --w boltz:2 --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_w_boltz2_log.txt"
    python gnn.py udw --Ucut 20 --tag Ucut20 --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_Ucut20_log.txt"
    python gnn.py udw --ctrl cv+mult --dcut 0.05 --seeds 0 $common.Split(" ") > "results/gnn_udw_dcut_log.txt"
    python gnn.py udw --ctrl cv+mult --seeds 0 --tag nofix $common.Split(" ") > "results/gnn_udw_nofix_log.txt"
    python gnn.py udw --ctrl cv+mult --steps 40000 --tag s40k --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_udw_s40k_log.txt"
} elseif ($queue -eq 2) {
    $dc = "--dcut 0.05"
    python gnn.py ms --pts uniform --ctrl cv+mult --seeds 0,1,2 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_main_lin_log.txt"
    python gnn.py ms --pts uniform --ctrl cv+mult --ansatz paper --seeds 0,1,2 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_main_paper_log.txt"
    foreach ($c in "none", "mult", "cv") {
        python gnn.py ms --pts uniform --ctrl $c --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_ctrl_${c}_log.txt"
    }
    foreach ($c in "cv+mult", "mult", "none") {
        python gnn.py ms --pts uniform --ctrl $c --h 1e-4 --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_h1e-4_${c}_log.txt"
    }
    python gnn.py ms --pts paths --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_pts_paths_log.txt"
    python gnn.py ms --pts uniform --ctrl cv+mult --bridge 1 --seeds 0 $common.Split(" ") > "results/gnn_ms_bridge_log.txt"
    python gnn.py ms --pts uniform --ctrl cv+mult --steps 40000 --tag s40k --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_s40k_log.txt"
} else {
    $dc = "--dcut 0.05"
    $c40 = "--batch 16384 --dtype 32 --eval_every 4000 --steps 40000"
    python gnn.py ptw --pts uniform --ctrl cv+mult --seeds 0,1,2 $dc.Split(" ") $c40.Split(" ") > "results/gnn_ptw_main_lin_log.txt"
    python gnn.py ptw --pts uniform --ctrl cv+mult --ansatz paper --seeds 0,1,2 $dc.Split(" ") $c40.Split(" ") > "results/gnn_ptw_main_paper_log.txt"
    foreach ($c in "none", "mult", "cv") {
        python gnn.py ptw --pts uniform --ctrl $c --seeds 0 $dc.Split(" ") $c40.Split(" ") > "results/gnn_ptw_ctrl_${c}_log.txt"
    }
    python gnn.py ptw --pts uniform --ctrl cv+mult --h 1e-4 --seeds 0 $dc.Split(" ") $c40.Split(" ") > "results/gnn_ptw_h1e-4_cvmult_log.txt"
    python gnn.py ptw --pts paths --seeds 0 $dc.Split(" ") $c40.Split(" ") > "results/gnn_ptw_pts_paths_log.txt"
    python gnn.py ptw --pts uniform --ctrl cv+mult --seeds 0 $c40.Split(" ") --tag nodcut > "results/gnn_ptw_nodcut_log.txt"
}
