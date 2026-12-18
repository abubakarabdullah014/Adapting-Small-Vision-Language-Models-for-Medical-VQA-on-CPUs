# Error analysis (medical VQA)

## 500M zero-shot FP32 (`eval_smolvlm_500m_zeroshot_fp32_vqarad_full`, n=451)
- closed_correct: 195
- closed_wrong: 103
- polarity_flip: 92
- open_empty: 0
- open_partial: 21
- open_wrong: 40
- open_exact: 0

Examples:
- [closed_correct] Q: is there evidence of an aortic aneurysm? | gold=yes | pred=Yes.
- [open_wrong] Q: where are the kidney? | gold=not seen here | pred=Retrocubical body.
- [polarity_flip] Q: are the kidneys present in this image? | gold=no | pred=Yes.
- [closed_wrong] Q: is the colon more prominent on the patient's right or left side? | gold=left | pred=right.
- [open_partial] Q: what type of image is this? | gold=plain film x-ray | pred=chest x-ray.

## 500M DoRA INT4 (`eval_smolvlm_500m_dora_int4_vqarad_full_s2`, n=451)
- closed_correct: 172
- closed_wrong: 134
- polarity_flip: 84
- open_empty: 3
- open_partial: 11
- open_wrong: 47
- open_exact: 0

Examples:
- [polarity_flip] Q: is there evidence of an aortic aneurysm? | gold=yes | pred=no
- [closed_correct] Q: is there any intraparenchymal abnormalities in the lung fields? | gold=no | pred=no
- [closed_wrong] Q: which side of the heart border is obscured? | gold=right | pred=both
- [open_wrong] Q: where are the kidney? | gold=not seen here | pred=kidneys are on either side of the body, one on each side
- [open_partial] Q: what type of image is this? | gold=ct with contrast | pred=CT scan
- [open_empty] Q: what type of imaging modality is used to acquire the above image? | gold=mri - t2 weighted | pred=-
{
}

## 500M LoRA-r16 INT8 (`eval_smolvlm_500m_lora_r16_int8_vqarad_full_s2`, n=451)
- closed_correct: 205
- closed_wrong: 98
- polarity_flip: 87
- open_empty: 0
- open_partial: 12
- open_wrong: 48
- open_exact: 1

Examples:
- [polarity_flip] Q: is there evidence of an aortic aneurysm? | gold=yes | pred=no
- [closed_correct] Q: is there any intraparenchymal abnormalities in the lung fields? | gold=no | pred=no
- [open_wrong] Q: where are the kidney? | gold=not seen here | pred=upper body
- [closed_wrong] Q: is the colon more prominent on the patient's right or left side? | gold=left | pred=right
- [open_partial] Q: what type of image is this? | gold=ct with contrast | pred=ct scan
- [open_exact] Q: what type of imaging modality is used to acquire the above image? | gold=mri - t2 weighted | pred=mri - t2 weighted

## 500M LoRA-r16 FP32 (`eval_smolvlm_500m_lora_r16_fp32_vqarad_full_s2`, n=451)
- closed_correct: 204
- closed_wrong: 101
- polarity_flip: 85
- open_empty: 0
- open_partial: 10
- open_wrong: 50
- open_exact: 1

Examples:
- [polarity_flip] Q: is there evidence of an aortic aneurysm? | gold=yes | pred=no
- [closed_correct] Q: is there any intraparenchymal abnormalities in the lung fields? | gold=no | pred=no
- [closed_wrong] Q: which side of the heart border is obscured? | gold=right | pred=left
- [open_wrong] Q: where are the kidney? | gold=not seen here | pred=upper body
- [open_partial] Q: what type of image is this? | gold=ct with contrast | pred=ct scan
- [open_exact] Q: what type of imaging modality is used to acquire the above image? | gold=mri - t2 weighted | pred=mri - t2 weighted

