cd /c/Users/Leon/Downloads/Observer_MLCSE_work/repo/experience-informed-structural-fusion
until grep -q "heat volatile 109" results/gen_heat_confirm.log; do sleep 30; done
python -u experiments/e2_streams.py heat confirm confirm_heat > results/confirm_heat.log 2>&1
python -u experiments/posthoc.py heat > results/posthoc_heat.log 2>&1
echo CHAIN_DONE >> results/confirm_heat.log
