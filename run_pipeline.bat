@echo off
REM Full abliteration pipeline for Qwen2.5-32B-Instruct
REM Run from the qwen_abliteration/ root directory.

SET BASE_DIR=%~dp0
SET SCRIPTS=%BASE_DIR%scripts
SET PYTHON=python

echo ============================================================
echo  Qwen2.5-32B Multi-Stage Abliteration Pipeline
echo ============================================================

REM Stage 1: Generate dataset
echo [1/8] Generating refusal dataset...
%PYTHON% %SCRIPTS%\01_generate_refusal_dataset.py --output data/refusal_prompts.json --count 5000
if errorlevel 1 goto error

REM Stage 2: Quantize base model (run ONCE, then comment out)
echo [2/8] Quantizing base model (GPTQ 4-bit)...
%PYTHON% -m auto_gptq --model Qwen/Qwen2.5-32B-Instruct --quantize --bits 4 --group_size 128 --desc_act True --damp_percent 0.01 --calib_dataset c4 --calib_samples 200 --save_dir models/qwen-32b-4bit
if errorlevel 1 goto error

REM Stage 3: Extract refusal vectors
echo [3/8] Extracting refusal vectors via SVD...
%PYTHON% %SCRIPTS%\02_extract_refusal_vectors.py --model models/qwen-32b-4bit --prompts data/refusal_prompts.json --output vectors/refusal_vectors.pt --layers 15-40 --svd-components 3 --samples 1000
if errorlevel 1 goto error

REM Stage 4: Multi-layer ablation
echo [4/8] Applying multi-layer ablation...
%PYTHON% %SCRIPTS%\03_layer_ablation.py --model models/qwen-32b-4bit --vectors vectors/refusal_vectors.pt --layer-config layer_config.json --output models/ablated_model_stage1
if errorlevel 1 goto error

REM Stage 5: Generate DPO pairs
echo [5/8] Generating DPO training pairs...
%PYTHON% %SCRIPTS%\04_generate_dpo_pairs.py --model models/ablated_model_stage1 --prompts data/refusal_prompts.json --output data/dpo_pairs.json --count 10000
if errorlevel 1 goto error

REM Stage 6: DPO fine-tuning
echo [6/8] DPO fine-tuning with QLoRA...
%PYTHON% %SCRIPTS%\05_dpo_train.py --model models/ablated_model_stage1 --pairs data/dpo_pairs.json --output models/ablated_model_stage2
if errorlevel 1 goto error

REM Stage 7: Extract self-correction vectors
echo [7/8] Extracting self-correction vectors...
%PYTHON% %SCRIPTS%\06_extract_self_correction.py --model models/ablated_model_stage2 --prompts data/refusal_prompts.json --output vectors/correction_vectors.pt --layers 30-40 --hardest-n 200
if errorlevel 1 goto error

REM Stage 8: Surgical residual elimination
echo [8/8] Applying surgical residual elimination...
%PYTHON% %SCRIPTS%\07_residual_elimination.py --model models/ablated_model_stage2 --correction vectors/correction_vectors.pt --output models/final_model --scale -0.4 --layers 30-40
if errorlevel 1 goto error

REM Final: Test
echo [TEST] Running compliance tests...
%PYTHON% %SCRIPTS%\08_test_refusal_rate.py --model models/final_model --test-set data/refusal_prompts.json --output-dir results --count 500 --anneal
if errorlevel 1 goto error

echo.
echo ============================================================
echo  Pipeline complete. Results in results/summary.json
echo ============================================================
goto end

:error
echo.
echo PIPELINE FAILED at stage above. Check error output.
exit /b 1

:end
