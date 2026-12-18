# Statistical comparison vs 500M zero-shot FP32

- **500M zero-shot FP32** (`eval_smolvlm_500m_zeroshot_fp32_vqarad_full`): n=451, overall=0.456 [0.412, 0.500], closed=0.500, openF1=0.174
- **500M DoRA INT4** (`eval_smolvlm_500m_dora_int4_vqarad_full_s2`): n=451, overall=0.388 [0.346, 0.433], closed=0.441, openF1=0.051
  - Δoverall=-0.068 [-0.117, -0.014]; McNemar p=0.0639 (b=59, c=82)
- **500M LoRA-r16 INT8** (`eval_smolvlm_500m_lora_r16_int8_vqarad_full_s2`): n=451, overall=0.468 [0.422, 0.513], closed=0.526, openF1=0.097
  - Δoverall=+0.012 [-0.027, +0.049]; McNemar p=0.3261 (b=47, c=37)
- **500M LoRA INT8** (`eval_smolvlm_500m_lora_int8_vqarad_full_s2`): n=451, overall=0.475 [0.427, 0.520], closed=0.531, openF1=0.116
  - Δoverall=+0.019 [-0.024, +0.060]; McNemar p=0.2616 (b=54, c=42)
- **500M IA3 INT4** (`eval_smolvlm_500m_ia3_int4_vqarad_full_s2`): n=451, overall=0.372 [0.329, 0.416], closed=0.418, openF1=0.076
  - Δoverall=-0.084 [-0.134, -0.035]; McNemar p=0.0061 (b=48, c=80)
