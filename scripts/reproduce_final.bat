@echo off
setlocal

if "%VAD_DATA_ROOT%"=="" (
  echo Set VAD_DATA_ROOT before running this script.
  exit /b 1
)

python cascade.py --dataset ucf --mode strat --budget 0.5 --pilot-context 4 --smooth 21 --beta-list=-1 --eval-only --ckpt best_cascade_ucf_focus256_lr1e3_ucf_strat_0.5.pt
if errorlevel 1 exit /b 1

python cascade.py --dataset xd --mode strat --budget 0.5 --pilot-context 4 --teacher-key s1w8 --smooth 11 --beta-list=-1 --eval-only --ckpt best_cascade_xd_focus256_lr8e4_nosem_s1w8_xd_strat_0.5.pt
endlocal
