# Second pass of the network queues (after the findings in RESULTS2.md): paper ansatz needs the bridge, not the
# layer exclusion (with the band around B removed from the loss q = 0 is a near-minimizer of the paper's ansatz);
# the periodic triple-well uses neither (deep wells).   usage: powershell -File run_gnn2.ps1 <A|B>
param([string]$queue = "A")
Set-Location $PSScriptRoot
$common = "--batch 16384 --dtype 32 --eval_every 2000"
if ($queue -eq "A") {
    $dc = "--dcut 0.05"
    python gnn.py ms --pts uniform --ctrl cv+mult --seeds 1,2 --tag s12 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_main_lin_s12_log.txt"
    python gnn.py ms --pts uniform --ctrl cv+mult --ansatz paper --bridge 1 --seeds 0,1,2 $common.Split(" ") > "results/gnn_ms_main_paper_log.txt"
    python gnn.py ms --pts uniform --ctrl cv+mult --bridge 1 --seeds 0 $common.Split(" ") > "results/gnn_ms_bridge_log.txt"
    foreach ($c in "none", "mult", "cv") {
        python gnn.py ms --pts uniform --ctrl $c --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_ctrl_${c}_log.txt"
    }
    python gnn.py ms --pts uniform --ctrl cv+mult --h 1e-4 --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_h1e-4_cvmult_log.txt"
    python gnn.py ms --pts uniform --ctrl mult --Kw 10 --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_K10_log.txt"
    python gnn.py ms --pts uniform --ctrl cv+mult --lr 3e-4 --tag lr3e-4 --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_lr3e-4_log.txt"
    python gnn.py ms --pts paths --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_pts_paths_log.txt"
    python gnn.py ms --pts uniform --ctrl cv+mult --steps 60000 --tag s60k --seeds 0 $dc.Split(" ") $common.Split(" ") > "results/gnn_ms_s60k_log.txt"
} else {
    $c40 = "--batch 16384 --dtype 32 --eval_every 4000 --steps 40000"
    python gnn.py ptw --pts uniform --ctrl cv+mult --seeds 0,1,2 $c40.Split(" ") > "results/gnn_ptw_main_lin_log.txt"
    python gnn.py ptw --pts uniform --ctrl cv+mult --ansatz paper --seeds 0,1,2 $c40.Split(" ") > "results/gnn_ptw_main_paper_log.txt"
    foreach ($c in "none", "mult", "cv") {
        python gnn.py ptw --pts uniform --ctrl $c --seeds 0 $c40.Split(" ") > "results/gnn_ptw_ctrl_${c}_log.txt"
    }
    python gnn.py ptw --pts uniform --ctrl cv+mult --h 1e-4 --seeds 0 $c40.Split(" ") > "results/gnn_ptw_h1e-4_cvmult_log.txt"
    python gnn.py ptw --pts paths --seeds 0 $c40.Split(" ") > "results/gnn_ptw_pts_paths_log.txt"
    python gnn.py ptw --pts uniform --ctrl cv+mult --bridge 1 --seeds 0 $c40.Split(" ") > "results/gnn_ptw_bridge_log.txt"
    python gnn.py ptw --pts uniform --ctrl cv+mult --dcut 0.05 --seeds 0 $c40.Split(" ") > "results/gnn_ptw_dcut_log.txt"
}
