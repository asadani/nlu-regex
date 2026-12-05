# P1/P3 comparison (measured locally, Apple M5 Pro 24 GB)

Bootstrap 95% CIs over documents (synthetic: over letter families). Synthetic test uses all 7 descriptions; other splits use d1. LLM latency p50 is per call; the qwen runs shared the GPU with verifier training, so use the quiet-machine latency table at the end for comparisons.

## test

| system | kind | recall | worst | absent FP | F1 | swap | p50 s |
|---|---|---|---|---|---|---|---|
| 142M verifier (offer-trained) t=0.97 | verifier | 0.862 [0.85, 0.88] | 0.781 | 0.080 [0.05, 0.11] | 0.905 [0.89, 0.92] | 563/896 |  |
| Qwen3-0.6B fine-tuned, as returned t=0.5 | fine-tuned generative | 0.963 [0.95, 0.97] | 0.948 | 0.013 [0.00, 0.03] | 0.972 [0.96, 0.98] | 751/896 |  |
| Qwen3-0.6B fine-tuned, calibrated t=0.999 | fine-tuned generative | 0.894 [0.87, 0.91] | 0.858 | 0.002 [0.00, 0.01] | 0.940 [0.93, 0.95] | 546/896 |  |
| qwen3.5-9b (9B) extract | local LLM | 0.960 [0.95, 0.97] | 0.937 | 0.185 [0.15, 0.22] | 0.953 [0.94, 0.96] | 817/896 | 8.6 |
| gemma4-e4b (4B eff.) extract | local LLM | 0.929 [0.92, 0.94] | 0.891 | 0.390 [0.32, 0.45] | 0.909 [0.90, 0.92] | 858/896 | 4.2 |
| ministral-3-8b (8B) extract | local LLM | 0.908 [0.89, 0.92] | 0.884 | 0.174 [0.14, 0.20] | 0.903 [0.88, 0.92] | 735/896 | 15.0 |
| qwen3.5-4b (4B) extract | local LLM | 0.907 [0.89, 0.92] | 0.880 | 0.340 [0.28, 0.40] | 0.896 [0.88, 0.91] | 780/896 | 9.5 |
| ministral-3-8b (8B) decide | local LLM | 0.813 [0.79, 0.84] | 0.782 | 0.186 [0.14, 0.23] | 0.846 [0.82, 0.86] | 401/896 | 7.2 |
| qwen3.5-9b (9B) decide | local LLM | 0.859 [0.84, 0.88] | 0.839 | 0.690 [0.61, 0.77] | 0.827 [0.81, 0.85] | 519/896 | 2.8 |
| gemma4-e4b (4B eff.) decide | local LLM | 0.692 [0.65, 0.73] | 0.652 | 0.555 [0.48, 0.62] | 0.677 [0.64, 0.71] | 255/896 | 1.6 |
| qwen3.5-4b (4B) decide | local LLM | 0.595 [0.55, 0.64] | 0.566 | 0.819 [0.77, 0.86] | 0.569 [0.52, 0.61] | 250/896 | 3.7 |
| anthropic-claude-haiku-5.5 (hosted) decide | hosted reference | 0.988 [0.98, 0.99] | 0.985 | 0.103 [0.07, 0.14] | 0.984 [0.98, 0.99] | 822/896 | 4.1 |
| anthropic-claude-haiku-5.5 (hosted) extract | hosted reference | 0.929 [0.92, 0.94] | 0.910 | 0.151 [0.11, 0.19] | 0.922 [0.91, 0.93] | 842/896 | 4.6 |
| GLiNER2.5-base (0.2B) t=0.71 | baseline | 0.867 [0.85, 0.89] | 0.846 | 0.661 [0.59, 0.73] | 0.842 [0.82, 0.86] | 434/896 |  |
| GLiFormer 0.4B v1.5 (0.8B) t=0.34 | baseline | 0.771 [0.74, 0.80] | 0.689 | 0.502 [0.45, 0.56] | 0.795 [0.77, 0.82] | 386/896 |  |

## dev

| system | kind | recall | worst | absent FP | F1 | swap | p50 s |
|---|---|---|---|---|---|---|---|
| 142M verifier (offer-trained) t=0.97 | verifier | 0.388 [0.32, 0.45] | 0.388 | 0.010 [0.00, 0.02] | 0.451 [0.38, 0.51] | 7/30 |  |
| Qwen3-0.6B fine-tuned, as returned t=0.5 | fine-tuned generative | 0.179 [0.11, 0.25] | 0.179 | 0.003 [0.00, 0.01] | 0.225 [0.14, 0.30] | 1/30 |  |
| Qwen3-0.6B fine-tuned, calibrated t=0.999 | fine-tuned generative | 0.079 [0.03, 0.13] | 0.079 | 0.000 [0.00, 0.00] | 0.147 [0.06, 0.23] | 0/30 |  |
| gemma4-e4b (4B eff.) extract | local LLM | 0.625 [0.62, 0.62] | 0.625 | 0.016 [0.01, 0.02] | 0.606 [0.60, 0.61] | 30/30 | 2.2 |
| qwen3.5-9b (9B) extract | local LLM | 0.600 [0.58, 0.62] | 0.600 | 0.027 [0.02, 0.03] | 0.575 [0.55, 0.59] | 28/30 | 8.0 |
| qwen3.5-4b (4B) extract | local LLM | 0.583 [0.55, 0.61] | 0.583 | 0.020 [0.01, 0.03] | 0.562 [0.53, 0.59] | 24/30 | 3.3 |
| ministral-3-8b (8B) extract | local LLM | 0.492 [0.40, 0.57] | 0.492 | 0.015 [0.01, 0.02] | 0.478 [0.39, 0.55] | 21/30 | 5.7 |
| ministral-3-8b (8B) decide | local LLM | 0.417 [0.36, 0.47] | 0.417 | 0.014 [0.01, 0.02] | 0.444 [0.38, 0.51] | 5/30 | 3.8 |
| qwen3.5-9b (9B) decide | local LLM | 0.350 [0.28, 0.42] | 0.350 | 0.045 [0.03, 0.06] | 0.327 [0.26, 0.39] | 7/30 | 4.4 |
| gemma4-e4b (4B eff.) decide | local LLM | 0.317 [0.25, 0.37] | 0.317 | 0.175 [0.15, 0.20] | 0.239 [0.19, 0.28] | 0/30 | 1.2 |
| qwen3.5-4b (4B) decide | local LLM | 0.242 [0.17, 0.31] | 0.242 | 0.124 [0.10, 0.16] | 0.198 [0.14, 0.25] | 1/30 | 2.2 |
| GLiFormer 0.4B v1.5 (0.8B) t=0.34 | baseline | 0.383 [0.29, 0.48] | 0.383 | 0.048 [0.04, 0.06] | 0.362 [0.27, 0.45] | 14/30 |  |
| GLiNER2.5-base (0.2B) t=0.71 | baseline | 0.279 [0.21, 0.35] | 0.279 | 0.119 [0.10, 0.14] | 0.232 [0.18, 0.29] | 4/30 |  |

## edgar

| system | kind | recall | worst | absent FP | F1 | swap | p50 s |
|---|---|---|---|---|---|---|---|
| 142M verifier (offer-trained) t=0.97 | verifier | 0.314 [0.25, 0.39] | 0.314 | 0.060 [0.02, 0.11] | 0.375 [0.30, 0.46] | 0/0 |  |
| Qwen3-0.6B fine-tuned, as returned t=0.5 | fine-tuned generative | 0.440 [0.36, 0.51] | 0.440 | 0.179 [0.09, 0.27] | 0.484 [0.40, 0.56] | 0/0 |  |
| Qwen3-0.6B fine-tuned, calibrated t=0.999 | fine-tuned generative | 0.314 [0.23, 0.39] | 0.314 | 0.071 [0.02, 0.13] | 0.420 [0.32, 0.50] | 0/0 |  |
| qwen3.5-9b (9B) extract | local LLM | 0.766 [0.71, 0.82] | 0.766 | 0.071 [0.02, 0.13] | 0.759 [0.71, 0.81] | 0/0 | 9.4 |
| gemma4-e4b (4B eff.) extract | local LLM | 0.771 [0.71, 0.83] | 0.771 | 0.155 [0.08, 0.24] | 0.750 [0.69, 0.81] | 0/0 | 5.0 |
| qwen3.5-4b (4B) extract | local LLM | 0.720 [0.64, 0.79] | 0.720 | 0.071 [0.02, 0.13] | 0.730 [0.65, 0.80] | 0/0 | 8.8 |
| ministral-3-8b (8B) extract | local LLM | 0.691 [0.62, 0.75] | 0.691 | 0.095 [0.03, 0.16] | 0.680 [0.61, 0.74] | 0/0 | 21.0 |
| GLiNER2.5-base (0.2B) t=0.71 | baseline | 0.497 [0.44, 0.55] | 0.497 | 0.762 [0.66, 0.86] | 0.424 [0.37, 0.47] | 0/0 |  |

## cuad_test

| system | kind | recall | worst | absent FP | F1 | swap | p50 s |
|---|---|---|---|---|---|---|---|
| 142M verifier (CUAD-trained) fp10 t=0.45 | verifier | 0.583 [0.49, 0.67] | 0.583 | 0.244 [0.12, 0.39] | 0.686 [0.61, 0.75] |  |  |
| 142M verifier (CUAD-trained) main t=0.01 | verifier | 0.712 [0.64, 0.78] | 0.712 | 0.707 [0.55, 0.87] | 0.682 [0.62, 0.74] |  |  |
| qwen3.5-9b (9B) extract | local LLM | 0.681 [0.61, 0.76] | 0.681 | 0.439 [0.29, 0.60] | 0.679 [0.61, 0.75] |  | 7.4 |
| ministral-3-8b (8B) extract | local LLM | 0.650 [0.58, 0.72] | 0.650 | 0.171 [0.06, 0.27] | 0.677 [0.60, 0.75] |  | 11.4 |
| qwen3.5-4b (4B) extract | local LLM | 0.663 [0.58, 0.74] | 0.663 | 0.293 [0.15, 0.44] | 0.673 [0.60, 0.74] |  | 4.1 |
| gemma4-e4b (4B eff.) extract | local LLM | 0.656 [0.58, 0.73] | 0.656 | 0.659 [0.51, 0.78] | 0.617 [0.55, 0.69] |  | 3.3 |
| qwen3.5-4b (4B) decide | local LLM | 0.669 [0.59, 0.75] | 0.669 | 0.878 [0.76, 0.98] | 0.606 [0.53, 0.67] |  | 0.6 |
| gemma4-e4b (4B eff.) decide | local LLM | 0.663 [0.60, 0.73] | 0.663 | 0.902 [0.78, 1.00] | 0.602 [0.54, 0.66] |  | 0.6 |
| ministral-3-8b (8B) decide | local LLM | 0.528 [0.45, 0.59] | 0.528 | 0.293 [0.14, 0.46] | 0.557 [0.48, 0.62] |  | 1.3 |
| qwen3.5-9b (9B) decide | local LLM | 0.571 [0.50, 0.64] | 0.571 | 0.707 [0.55, 0.85] | 0.545 [0.48, 0.61] |  | 1.1 |
| anthropic-claude-haiku-5.5 (hosted) extract | hosted reference | 0.736 [0.66, 0.81] | 0.736 | 0.244 [0.10, 0.39] | 0.752 [0.68, 0.81] |  | 3.3 |
| anthropic-claude-haiku-5.5 (hosted) decide | hosted reference | 0.681 [0.61, 0.75] | 0.681 | 0.171 [0.06, 0.28] | 0.735 [0.66, 0.80] |  | 2.8 |
| GLiNER2.5-base (0.2B) t=0.53 | baseline | 0.344 [0.28, 0.42] | 0.344 | 0.756 [0.62, 0.88] | 0.322 [0.26, 0.39] |  |  |
| GLiFormer 0.4B v1.5 (0.8B) t=0.49 | baseline | 0.196 [0.14, 0.25] | 0.196 | 0.927 [0.85, 1.00] | 0.186 [0.13, 0.24] |  |  |

## fcc_test

| system | kind | recall | worst | absent FP | F1 | swap | p50 s |
|---|---|---|---|---|---|---|---|
| 142M verifier (FCC-trained) t=0.2 | verifier | 0.824 [0.77, 0.88] | 0.824 | 0.569 [0.40, 0.75] | 0.810 [0.77, 0.85] |  |  |
| qwen3.5-9b (9B) extract | local LLM | 0.890 [0.84, 0.93] | 0.890 | 0.647 [0.48, 0.82] | 0.859 [0.81, 0.90] |  | 19.4 |
| qwen3.5-4b (4B) extract | local LLM | 0.871 [0.83, 0.91] | 0.871 | 0.745 [0.61, 0.89] | 0.826 [0.79, 0.86] |  | 6.0 |
| gemma4-e4b (4B eff.) extract | local LLM | 0.843 [0.79, 0.89] | 0.843 | 0.549 [0.38, 0.70] | 0.819 [0.77, 0.87] |  | 3.5 |
| ministral-3-8b (8B) extract | local LLM | 0.734 [0.65, 0.81] | 0.734 | 0.353 [0.20, 0.53] | 0.757 [0.69, 0.82] |  | 9.1 |
| qwen3.5-9b (9B) decide | local LLM | 0.348 [0.30, 0.40] | 0.348 | 0.941 [0.81, 1.00] | 0.327 [0.28, 0.37] |  | 41.6 |
| ministral-3-8b (8B) decide | local LLM | 0.132 [0.08, 0.18] | 0.132 | 0.216 [0.08, 0.35] | 0.152 [0.10, 0.21] |  | 12.5 |
| qwen3.5-4b (4B) decide | local LLM | 0.147 [0.11, 0.19] | 0.147 | 0.941 [0.81, 1.00] | 0.137 [0.10, 0.18] |  | 14.3 |
| gemma4-e4b (4B eff.) decide | local LLM | 0.116 [0.08, 0.15] | 0.116 | 0.863 [0.73, 0.97] | 0.111 [0.08, 0.15] |  | 9.2 |
| anthropic-claude-haiku-5.5 (hosted) extract | hosted reference | 0.918 [0.88, 0.95] | 0.918 | 0.412 [0.24, 0.60] | 0.904 [0.87, 0.94] |  | 5.6 |
| anthropic-claude-haiku-5.5 (hosted) decide | hosted reference | 0.862 [0.81, 0.91] | 0.862 | 0.588 [0.42, 0.76] | 0.844 [0.80, 0.88] |  | 6.1 |
| GLiFormer 0.4B v1.5 (0.8B) t=0.14 | baseline | 0.577 [0.51, 0.64] | 0.577 | 0.902 [0.80, 0.98] | 0.539 [0.48, 0.59] |  |  |
| keyword rules t=1.0 | baseline | 0.445 [0.38, 0.51] | 0.445 | 0.412 [0.25, 0.60] | 0.483 [0.42, 0.55] |  |  |
| GLiNER t=0.79 | baseline | 0.401 [0.34, 0.47] | 0.401 | 0.608 [0.46, 0.76] | 0.415 [0.35, 0.48] |  |  |

## fcc_test_audited

| system | kind | recall | worst | absent FP | F1 | swap | p50 s |
|---|---|---|---|---|---|---|---|
| 142M verifier (FCC-trained) t=0.2 | verifier | 0.824 [0.77, 0.87] | 0.824 | 0.537 [0.38, 0.73] | 0.819 [0.78, 0.85] |  |  |
| qwen3.5-9b (9B) extract | local LLM | 0.890 [0.85, 0.93] | 0.890 | 0.585 [0.41, 0.76] | 0.871 [0.83, 0.91] |  | 19.4 |
| qwen3.5-4b (4B) extract | local LLM | 0.871 [0.83, 0.91] | 0.871 | 0.683 [0.53, 0.84] | 0.839 [0.80, 0.87] |  | 6.0 |
| gemma4-e4b (4B eff.) extract | local LLM | 0.843 [0.79, 0.89] | 0.843 | 0.439 [0.31, 0.59] | 0.832 [0.78, 0.88] |  | 3.5 |
| ministral-3-8b (8B) extract | local LLM | 0.734 [0.65, 0.81] | 0.734 | 0.317 [0.17, 0.47] | 0.763 [0.70, 0.82] |  | 9.1 |
| qwen3.5-9b (9B) decide | local LLM | 0.348 [0.30, 0.40] | 0.348 | 0.927 [0.77, 1.00] | 0.332 [0.28, 0.38] |  | 41.6 |
| ministral-3-8b (8B) decide | local LLM | 0.132 [0.09, 0.19] | 0.132 | 0.073 [0.00, 0.15] | 0.155 [0.10, 0.22] |  | 12.5 |
| qwen3.5-4b (4B) decide | local LLM | 0.147 [0.11, 0.18] | 0.147 | 0.927 [0.77, 1.00] | 0.139 [0.10, 0.17] |  | 14.3 |
| gemma4-e4b (4B eff.) decide | local LLM | 0.116 [0.09, 0.15] | 0.116 | 0.854 [0.70, 0.98] | 0.112 [0.08, 0.15] |  | 9.2 |
| anthropic-claude-haiku-5.5 (hosted) extract | hosted reference | 0.918 [0.88, 0.95] | 0.918 | 0.293 [0.15, 0.47] | 0.917 [0.88, 0.94] |  | 5.6 |
| anthropic-claude-haiku-5.5 (hosted) decide | hosted reference | 0.862 [0.81, 0.91] | 0.862 | 0.512 [0.35, 0.71] | 0.855 [0.81, 0.90] |  | 6.1 |
| GLiFormer 0.4B v1.5 (0.8B) t=0.14 | baseline | 0.577 [0.51, 0.64] | 0.577 | 0.878 [0.76, 0.97] | 0.547 [0.49, 0.60] |  |  |
| keyword rules t=1.0 | baseline | 0.445 [0.38, 0.51] | 0.445 | 0.390 [0.25, 0.57] | 0.487 [0.42, 0.55] |  |  |
| GLiNER t=0.79 | baseline | 0.401 [0.34, 0.47] | 0.401 | 0.512 [0.36, 0.68] | 0.422 [0.36, 0.48] |  |  |

## fcc_test_audited2

| system | kind | recall | worst | absent FP | F1 | swap | p50 s |
|---|---|---|---|---|---|---|---|
| 142M verifier (FCC-trained) t=0.2 | verifier | 0.824 [0.77, 0.87] | 0.824 | 0.321 [0.16, 0.53] | 0.836 [0.79, 0.87] |  |  |
| qwen3.5-9b (9B) extract | local LLM | 0.890 [0.85, 0.93] | 0.890 | 0.536 [0.32, 0.75] | 0.883 [0.84, 0.92] |  | 19.4 |
| qwen3.5-4b (4B) extract | local LLM | 0.871 [0.83, 0.91] | 0.871 | 0.536 [0.35, 0.73] | 0.855 [0.81, 0.89] |  | 6.0 |
| gemma4-e4b (4B eff.) extract | local LLM | 0.843 [0.79, 0.89] | 0.843 | 0.464 [0.30, 0.65] | 0.838 [0.79, 0.89] |  | 3.5 |
| ministral-3-8b (8B) extract | local LLM | 0.734 [0.65, 0.81] | 0.734 | 0.250 [0.10, 0.44] | 0.771 [0.70, 0.83] |  | 9.1 |
| qwen3.5-9b (9B) decide | local LLM | 0.348 [0.30, 0.40] | 0.348 | 0.893 [0.67, 1.00] | 0.339 [0.29, 0.39] |  | 41.6 |
| ministral-3-8b (8B) decide | local LLM | 0.132 [0.09, 0.19] | 0.132 | 0.107 [0.00, 0.21] | 0.155 [0.10, 0.22] |  | 12.5 |
| qwen3.5-4b (4B) decide | local LLM | 0.147 [0.11, 0.18] | 0.147 | 0.893 [0.67, 1.00] | 0.142 [0.10, 0.18] |  | 14.3 |
| gemma4-e4b (4B eff.) decide | local LLM | 0.116 [0.09, 0.15] | 0.116 | 0.786 [0.58, 0.97] | 0.115 [0.08, 0.15] |  | 9.2 |
| anthropic-claude-haiku-5.5 (hosted) extract | hosted reference | 0.918 [0.88, 0.95] | 0.918 | 0.107 [0.00, 0.24] | 0.930 [0.90, 0.96] |  | 5.6 |
| anthropic-claude-haiku-5.5 (hosted) decide | hosted reference | 0.862 [0.81, 0.91] | 0.862 | 0.286 [0.13, 0.50] | 0.873 [0.82, 0.92] |  | 6.1 |
| GLiFormer 0.4B v1.5 (0.8B) t=0.14 | baseline | 0.577 [0.51, 0.64] | 0.577 | 0.821 [0.67, 0.96] | 0.558 [0.50, 0.62] |  |  |
| keyword rules t=1.0 | baseline | 0.445 [0.38, 0.51] | 0.445 | 0.143 [0.03, 0.29] | 0.497 [0.43, 0.56] |  |  |
| GLiNER t=0.79 | baseline | 0.401 [0.34, 0.47] | 0.401 | 0.357 [0.19, 0.55] | 0.430 [0.37, 0.49] |  |  |

## latency (quiet machine)

Same 40 synthetic test letters, description d1, one call per letter covering all 13 fields. LLMs: Ollama on the M5 Pro GPU, model pre-loaded (run_timing.sh). Verifier: CPU, 4 threads, typed proposer + trained verifier, 96 letters (outputs/latency.json).

| system | p50 s | p95 s | n |
|---|---|---|---|
| 142M verifier (typed + trained), CPU | 0.74 | 3.63 | 96 |
| gemma4-e4b (4B eff.) decide, GPU | 1.85 | 5.03 | 40 |
| gemma4-e4b (4B eff.) extract, GPU | 3.58 | 4.30 | 40 |
| ministral-3-8b (8B) decide, GPU | 7.09 | 20.60 | 40 |
| ministral-3-8b (8B) extract, GPU | 14.50 | 17.75 | 40 |
| qwen3.5-4b (4B) decide, GPU | 3.44 | 7.41 | 40 |
| qwen3.5-4b (4B) extract, GPU | 9.04 | 10.24 | 40 |
| qwen3.5-9b (9B) decide, GPU | 4.36 | 11.96 | 40 |
| qwen3.5-9b (9B) extract, GPU | 8.27 | 10.38 | 40 |
