ms-pred glacier train --config configs/glacier/train_nist20.yaml --seed 1

# contrastive finetune
python launcher_scripts/run_from_config.py configs/glacier/joint_contr_finetune_nist20.yaml
