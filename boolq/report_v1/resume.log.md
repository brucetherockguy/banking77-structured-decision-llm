```text
Qwen3-1.7B 2561 78.318 72.6 13
1.7B_S_L_s101 2653 81.131 65.44 24
1.7B_L_L_s101 2655 81.193 66.67 20
1.7B_R_R17_s101 2651 81.07 64.89 10
1.7B_C_C17_s101 2660 81.346 64.37 23
1.7B_D_D17_s101 2654 81.162 71.16 7
1.7B_SC_C17_s101 2661 81.376 62.2 23
1.7B_S_L_s102 2644 80.856 67.61 19
1.7B_L_L_s102 2658 81.284 63.39 8
1.7B_R_R29_s102 2656 81.223 60.03 16
1.7B_C_C29_s102 2647 80.948 62.94 17
1.7B_D_D29_s102 2672 81.713 64.07 15
1.7B_SC_C29_s102 2650 81.04 59.36 23
1.7B_S_L_s103 2643 80.826 67.34 27
1.7B_L_L_s103 2646 80.917 68.41 22
1.7B_R_R43_s103 2678 81.896 64.07 12
1.7B_C_C43_s103 2652 81.101 64.07 18
1.7B_D_D43_s103 2680 81.957 64.62 26
{"time": "2026-12-23T19:34:27+08:00", "phase": "resuming", "reason": "FP32 reference matched; preserve original BF16 protocol for all", "probe": {"bf16": {"index": 3240, "batch_logits": [39.75, 38.5], "single_logits": [39.25, 40.0], "margin_difference": 2.0}, "fp32": {"index": 3240, "batch_logits": [39.4854850769043, 39.54828643798828], "single_logits": [39.48548126220703, 39.548091888427734], "margin_difference": 0.00019073486328125}}}

Loading checkpoint shards:   0%|          | 0/2 [00:00<?, ?it/s]
Loading checkpoint shards: 100%|██████████| 2/2 [00:00<00:00, 131.22it/s]
{"time": "2026-12-23T19:34:29+08:00", "phase": "evaluating", "run": "1.7B_SC_C43_s103", "index": 19, "pad_check_delta": 1.5}
{"time": "2026-12-23T19:34:47+08:00", "phase": "progress", "run": "1.7B_SC_C43_s103", "index": 19, "rows": 2366, "seconds": 19.5}
{"time": "2026-12-23T19:35:00+08:00", "phase": "scored", "index": 19, "run": "1.7B_SC_C43_s103", "correct": 2652, "accuracy": 0.811009, "ece": 0.1562, "peak_gib": 4.05, "seconds": 32.82}
{"time": "2026-12-23T19:35:00+08:00", "phase": "predictions_complete", "models": 19, "predictions": 62130, "resumed": true}

```
