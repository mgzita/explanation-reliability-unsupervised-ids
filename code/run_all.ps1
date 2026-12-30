# run_all.ps1 -- end-to-end workflow for the explainability study. Run from C:\MLProject\explainability\code.
# Every step is resumable: finished models and files are skipped, so it is safe to start it again after an interruption.
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$d  = "C:\MLProject\explainability\data"
$r  = "C:\MLProject\zero_day_project\artefacts_v3_foldscale"
$ie = "C:\MLProject\zero_day_project\data\raw\IEC 60870-5-104 IDS\Balanced_IEC104_Train_Test_CSV_Files\iec104_train_test_csvs\tests_cic_120"
$logcols = "flow_bytes_s,flow_duration,fwd_iat_mean,bwd_iat_mean,bwd_packet_length_mean,fwd_packet_length_mean"

# 0. check that the Paper 1 checkpoints load and reproduce their recorded AUROCs
python verify_loading.py

# 1. data preparation (global dedup, source-only scalers, clipping at +-10)
python prepare_smd.py --smd-root "C:\MLProject\zero_day_project\data\raw\SMD\ServerMachineDataset" --out $d --target 2
python prepare_iec104.py --train-csv "$ie\iec104_CICFLOWMETER_train_final.csv" --test-csv "$ie\iec104_CICFLOWMETER_test_final.csv" --out $d --scaler single_A="$r\src_cic17\iqr_scaler.npz" --scaler diverse="$r\src_cic17_cic18\iqr_scaler.npz" --source-train single_A="$r\src_cic17\data\train_benign_cic17.npz" --log-cols $logcols

# 2. models that do not exist yet (Paper 1 checkpoints are reused and never overwritten)
python train_models.py --dataset smd --cond single lodo3 indomain --families ae dae svdd flow
python train_models.py --dataset unsw --cond indomain --families ae svdd
python train_models.py --dataset unsw --cond single lodo3 indomain --families flow

# 3. attributions (KernelSHAP and Integrated Gradients), injection test, faithfulness and reference rankings
foreach ($ds in "unsw","iec104","smd") {
    python explain_attr.py   --dataset $ds
    python explain_inject.py --dataset $ds
    python explain_faith.py  --dataset $ds
}

# 4. all tables
python analyze.py
