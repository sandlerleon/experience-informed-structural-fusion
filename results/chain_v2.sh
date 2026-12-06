cd /c/Users/Leon/Downloads/Observer_MLCSE_work/repo/experience-informed-structural-fusion
python -u experiments/v2_gen.py rd > results/v2_gen_rd.log 2>&1
python -u experiments/v2_gen.py burgers > results/v2_gen_burgers.log 2>&1
python -u experiments/v2_gen.py heat > results/v2_gen_heat.log 2>&1
python -u experiments/v2_streams.py rd confirm2 v2_confirm_rd > results/v2_confirm_rd.log 2>&1
python -u experiments/v2_streams.py burgers confirm2 v2_confirm_burgers > results/v2_confirm_burgers.log 2>&1
python -u experiments/v2_streams.py heat confirm2 v2_confirm_heat > results/v2_confirm_heat.log 2>&1
python -u experiments/v2_memory_causality.py > results/v2_memory_causality.log 2>&1
python -u experiments/v2_e1_noninf.py > results/v2_e1_noninf.log 2>&1
python -u experiments/v2_dsim_v1.py heat > results/v2_dsim_v1_heat.log 2>&1
python -u experiments/v2_dsim_v1.py burgers > results/v2_dsim_v1_burgers.log 2>&1
python -u experiments/v2_scaling.py > results/v2_scaling.log 2>&1
echo CHAIN_V2_DONE > results/chain_v2.done
