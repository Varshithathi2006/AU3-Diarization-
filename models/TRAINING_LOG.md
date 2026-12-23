# Speech detector training log (Day 2, 22 Dec 2026)

Command: `python scripts/train_vad.py` (defaults: 16 epochs, 400
steps/epoch, batch 32, 5 s crops, lr 5e-4, seed 20261222) with the
validation parquet and feature cache in gitignored `data/`.
Machine: 4-core CPU VM, torch 2.5.1+cpu, Python 3.12. Wall time
~12 minutes. An earlier run at lr 2e-3 (24 epochs) peaked at epoch 1
with 9.83% pooled tune error after post-processing sweep and then
overfit; this lower-LR run was kept (9.72%).

The fixed training meetings are IB4010, IB4011, IS1008a, and IB4001;
tuning uses TS3004d and ES2011c. Reading only the validation parquet's
meeting paths and speaker-code annotations gave 10 training speaker codes
and 8 tuning speaker codes, with no intersection. Epoch count is fixed at
16 (there is no early stopping); epoch 4 was selected by the lowest tune
error over the coarse threshold sweep, then threshold and post-processing
were selected on those same tune meetings. The held-out test parquet is
not opened.

The saved `vad_tcn.npz` is the checkpoint loaded by the evaluation script.
Its weights are the 44,401-parameter TCN; the model uses per-recording CMVN
from the current audio rather than a global scaler fitted across meetings.

```
cache hit IB4010
cache hit IB4011
cache hit TS3004d
cache hit IS1008a
cache hit ES2011c
cache hit IB4001
device=cpu torch=2.5.1+cpu params=44401
train frames=810241 speech=84.8% pos_weight=0.179
{"epoch": 1, "train_loss": 0.0725, "tune_pooled_vad_error_at_0.5": 0.1323, "tune_missed_at_0.5": 0.0917, "tune_false_alarm_at_0.5": 0.0406, "tune_best_swept_error": 0.1323, "tune_best_threshold": 0.5, "seconds": 43.5}
{"epoch": 2, "train_loss": 0.0629, "tune_pooled_vad_error_at_0.5": 0.1294, "tune_missed_at_0.5": 0.0846, "tune_false_alarm_at_0.5": 0.0448, "tune_best_swept_error": 0.1294, "tune_best_threshold": 0.5, "seconds": 45.7}
{"epoch": 3, "train_loss": 0.06, "tune_pooled_vad_error_at_0.5": 0.1355, "tune_missed_at_0.5": 0.0879, "tune_false_alarm_at_0.5": 0.0476, "tune_best_swept_error": 0.1345, "tune_best_threshold": 0.6, "seconds": 44.0}
{"epoch": 4, "train_loss": 0.0571, "tune_pooled_vad_error_at_0.5": 0.126, "tune_missed_at_0.5": 0.0944, "tune_false_alarm_at_0.5": 0.0316, "tune_best_swept_error": 0.1238, "tune_best_threshold": 0.35, "seconds": 42.4}
{"epoch": 5, "train_loss": 0.0554, "tune_pooled_vad_error_at_0.5": 0.1334, "tune_missed_at_0.5": 0.0807, "tune_false_alarm_at_0.5": 0.0527, "tune_best_swept_error": 0.1317, "tune_best_threshold": 0.6, "seconds": 44.0}
{"epoch": 6, "train_loss": 0.0528, "tune_pooled_vad_error_at_0.5": 0.1318, "tune_missed_at_0.5": 0.1, "tune_false_alarm_at_0.5": 0.0319, "tune_best_swept_error": 0.1287, "tune_best_threshold": 0.45, "seconds": 43.6}
{"epoch": 7, "train_loss": 0.0519, "tune_pooled_vad_error_at_0.5": 0.1314, "tune_missed_at_0.5": 0.0954, "tune_false_alarm_at_0.5": 0.0359, "tune_best_swept_error": 0.1291, "tune_best_threshold": 0.4, "seconds": 42.5}
{"epoch": 8, "train_loss": 0.0523, "tune_pooled_vad_error_at_0.5": 0.1338, "tune_missed_at_0.5": 0.0739, "tune_false_alarm_at_0.5": 0.0598, "tune_best_swept_error": 0.1308, "tune_best_threshold": 0.6, "seconds": 38.8}
{"epoch": 9, "train_loss": 0.0505, "tune_pooled_vad_error_at_0.5": 0.1378, "tune_missed_at_0.5": 0.076, "tune_false_alarm_at_0.5": 0.0617, "tune_best_swept_error": 0.1336, "tune_best_threshold": 0.7, "seconds": 41.6}
{"epoch": 10, "train_loss": 0.049, "tune_pooled_vad_error_at_0.5": 0.1363, "tune_missed_at_0.5": 0.0828, "tune_false_alarm_at_0.5": 0.0535, "tune_best_swept_error": 0.1343, "tune_best_threshold": 0.55, "seconds": 45.5}
{"epoch": 11, "train_loss": 0.0485, "tune_pooled_vad_error_at_0.5": 0.1407, "tune_missed_at_0.5": 0.0839, "tune_false_alarm_at_0.5": 0.0569, "tune_best_swept_error": 0.1379, "tune_best_threshold": 0.7, "seconds": 41.1}
{"epoch": 12, "train_loss": 0.0483, "tune_pooled_vad_error_at_0.5": 0.1354, "tune_missed_at_0.5": 0.0847, "tune_false_alarm_at_0.5": 0.0507, "tune_best_swept_error": 0.1354, "tune_best_threshold": 0.5, "seconds": 48.8}
{"epoch": 13, "train_loss": 0.0474, "tune_pooled_vad_error_at_0.5": 0.1348, "tune_missed_at_0.5": 0.0834, "tune_false_alarm_at_0.5": 0.0514, "tune_best_swept_error": 0.1341, "tune_best_threshold": 0.55, "seconds": 45.9}
{"epoch": 14, "train_loss": 0.0478, "tune_pooled_vad_error_at_0.5": 0.137, "tune_missed_at_0.5": 0.0807, "tune_false_alarm_at_0.5": 0.0563, "tune_best_swept_error": 0.1339, "tune_best_threshold": 0.55, "seconds": 43.8}
{"epoch": 15, "train_loss": 0.0468, "tune_pooled_vad_error_at_0.5": 0.1419, "tune_missed_at_0.5": 0.0782, "tune_false_alarm_at_0.5": 0.0637, "tune_best_swept_error": 0.1356, "tune_best_threshold": 0.65, "seconds": 42.3}
{"epoch": 16, "train_loss": 0.0467, "tune_pooled_vad_error_at_0.5": 0.1396, "tune_missed_at_0.5": 0.0786, "tune_false_alarm_at_0.5": 0.061, "tune_best_swept_error": 0.1362, "tune_best_threshold": 0.65, "seconds": 44.4}
best epoch 4 tune swept error 0.1238 (default post-processing)
top 5 tune configurations:
{"threshold": 0.6, "min_silence_s": 0.5, "min_speech_s": 0.3, "pad_s": 0.1, "missed_rate": 0.063, "false_alarm_rate": 0.0342, "vad_error_rate": 0.0972, "total_ref_s_after_collar": 2362.7}
{"threshold": 0.55, "min_silence_s": 0.5, "min_speech_s": 0.3, "pad_s": 0.1, "missed_rate": 0.0589, "false_alarm_rate": 0.0386, "vad_error_rate": 0.0974, "total_ref_s_after_collar": 2362.7}
{"threshold": 0.65, "min_silence_s": 0.5, "min_speech_s": 0.3, "pad_s": 0.1, "missed_rate": 0.0664, "false_alarm_rate": 0.0311, "vad_error_rate": 0.0975, "total_ref_s_after_collar": 2362.7}
{"threshold": 0.5, "min_silence_s": 0.5, "min_speech_s": 0.3, "pad_s": 0.1, "missed_rate": 0.0546, "false_alarm_rate": 0.0431, "vad_error_rate": 0.0977, "total_ref_s_after_collar": 2362.7}
{"threshold": 0.6, "min_silence_s": 0.5, "min_speech_s": 0.1, "pad_s": 0.1, "missed_rate": 0.063, "false_alarm_rate": 0.0354, "vad_error_rate": 0.0984, "total_ref_s_after_collar": 2362.7}
chosen on tune: {"threshold": 0.6, "min_silence_s": 0.5, "min_speech_s": 0.3, "pad_s": 0.1, "missed_rate": 0.063, "false_alarm_rate": 0.0342, "vad_error_rate": 0.0972, "total_ref_s_after_collar": 2362.7}
numpy-vs-torch max logit diff: 3.34e-06
wrote models/vad_tcn.npz (166787 bytes) and models/vad_tcn_metrics.json
```
