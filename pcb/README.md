# PCB integration and handwriting recognition

The first PCB experiment will measure how changing the hardware affects recognition of the same large air gestures. PCB measurements are pending. Keep board-specific firmware, setup notes and test results under this directory, separate from the original MPU6050 data.

## Reference run

[MPU6050 report](../results/continuous_50ms/pre_pcb_20261227/MPU6050_Final_v2.md) · [Attempt audit](../results/continuous_50ms/pre_pcb_20261227/MPU6050_Final_v2_Audit.csv) · [Recordings and traces](../results/continuous_50ms/pre_pcb_20261227/MPU6050_Final_v2.zip)

| Measure | MPU6050 | PCB |
|---|---:|---:|
| Accepted captures | 61/72 | Pending |
| First capture correct, counting rejected first captures as failures | 44/61 | Pending |
| Top-1 after capture retries | 49/61 | Pending |
| Top-3 after capture retries | 60/61 | Pending |
| Exact prompted blocks | 1/7 | Pending |

## Six steps

1. **Connect over USB-C.** Confirm the board revision, MCU, IMU, power requirements, USB interface and installed firmware from the board documentation. Record the detected device and serial settings before changing firmware.
2. **Match the sensor inputs.** Document mounting, axis order and signs, acceleration and angular velocity units, ranges, filtering and timestamps. Check gravity and single-axis rotations. Confirm 20 Hz sampling and 80 samples per four-second window before using the existing models.
3. **Check stream reliability.** Log startup separately. Record 30 seconds stationary and 30 seconds drawing, then repeat over a full session to catch intermittent faults. Count missing samples, timeouts, resets, recovery events and spikes. Keep rejected attempts and raw traces.
4. **Repeat the reference run.** Use the same writer, grip, vertical orientation, large gestures, manual start per character and supplied spaces. Use the frozen models with the same preprocessing and digit or letter mode. Retry only invalid captures. Retain scored mistakes.
5. **Compare boards.** Report the table above by session and by task. Examine 9 versus other digits and D/P/R with balanced prompts. Repeat on different days and use unseen sequences to check generalization before tuning.
6. **Progress to personal handwriting.** Establish repeatable results on multi-digit numbers, words and sentences first. Reduce gesture size in stages, then collect natural pen-on-paper writing in separate sessions. Test automatic boundaries and spaces separately from manual prompts. Report character error rate, word error rate and exact sequence accuracy on held-out days, both with and without language correction. Agree on accuracy and retry targets before evaluating the held-out data.

### Reference prompts in order

```text
7193058264
008811
VXQDBWTGPKFAC
OINRJHUZLSEMY
CLOUD
GREEN
WE CAN DRAW
```

For each new run, record the board and firmware revision, sensor configuration, model version, gesture size, surface, input mode and date. Keep training and evaluation sessions separate. The reference run used prompted characters and supplied spaces. Its Top-3 result measures candidate coverage, not automatic transcription.
