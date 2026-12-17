# Revision CPU queue (sequential: never two multi-threaded torch jobs at once).
# 1) component ablations, seeds 123 and 2026;  2) benchmark LSTM, 30-min horizon, trained to convergence (seed 123).
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:CGM_THREADS = '6'
py notebooks/cgm_train.py outputs/configs/ablation_seeds.json *> outputs/logs/ablation_seeds.log
"ABLATION_DONE $(Get-Date -Format s)" | Out-File -Append outputs/logs/revision_queue.txt
py notebooks/cgm_lstm.py 6 200 15 123 1 *> outputs/logs/lstm_conv_h6_s123.log
"LSTM_DONE $(Get-Date -Format s)" | Out-File -Append outputs/logs/revision_queue.txt
