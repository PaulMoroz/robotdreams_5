# robotdreams_5 DVC Pipeline

A DVC-based machine learning pipeline for pool segmentation using FastAI.

## Project Structure

- `src/data_split.py` - Splits data into train/test sets
- `src/train.py` - Trains a U-Net segmentation model
- `src/evaluate.py` - Evaluates the trained model
- `params.yaml` - Pipeline parameters
- `dvc.yaml` - DVC pipeline definition

## Prerequisites

1. **Install dependencies:**
   ```bash
   pip install -e .
   # or using uv
   uv sync
   ```

2. **Configure AWS credentials** (for S3 access):
   ```bash
   aws configure --profile default
   ```
   Or set environment variables:
   ```bash
   export AWS_ACCESS_KEY_ID=your_key
   export AWS_SECRET_ACCESS_KEY=your_secret
   ```

## Testing the Pipeline

### 1. Pull Data from S3

First, ensure you have the data from S3:

```bash
# Pull pool_data from S3
dvc pull pool_data.dvc
```

Or DVC will automatically pull it when you run the pipeline.

### 2. Run Individual Stages

**Test data_split stage:**
```bash
# Run only the data_split stage
dvc repro data_split

# Or run the script directly (for debugging)
python -m src.data_split \
  --data_dir data \
  --test_region REGION_1 \
  --random_seed 42
```

**Test train stage:**
```bash
# Run train stage (will run data_split first if needed)
dvc repro train

# Or run directly
python -m src.train \
  --train_data_dir data/train_data \
  --random_seed 42 \
  --valid_pct 0.1 \
  --arch shufflenet_v2_x2_0 \
  --img_size 256 \
  --batch_size 8 \
  --epochs 8 \
  --base_lr 0.01
```

**Test evaluate stage:**
```bash
# Run evaluate stage (will run dependencies first if needed)
dvc repro evaluate

# Or run directly
python -m src.evaluate \
  --test_data_dir data/test_data \
  --model_dir models \
  --results_dir results/evaluate \
  --n_samples_to_save 10
```

### 3. Run Full Pipeline

Run all stages in order:
```bash
dvc repro
```

This will:
1. Pull `pool_data` from S3 if needed
2. Run `data_split` to create train/test sets
3. Run `train` to train the model
4. Run `evaluate` to evaluate the model

### 4. Verify Outputs

After running the pipeline, check:

```bash
# Check data splits
ls -la data/train_data/
ls -la data/test_data/

# Check trained models
ls -la models/

# Check evaluation results
ls -la results/evaluate/
```

### 5. Pipeline Visualization

View the pipeline graph:
```bash
dvc dag
```

View pipeline status:
```bash
dvc status
```

### 6. Modify Parameters and Re-run

Edit `params.yaml` to change parameters, then:
```bash
dvc repro  # Will only rerun affected stages
```

### 7. Clean and Rebuild

To start fresh:
```bash
# Remove outputs (keeps data)
dvc remove models/model.pkl models/model.pth
dvc remove data/train_data data/test_data
dvc remove results/evaluate

# Or remove everything and re-run
dvc repro --force
```

## Troubleshooting

**Data not found:**
```bash
# Ensure data is pulled from S3
dvc pull pool_data.dvc
```

**Stage dependencies not met:**
```bash
# Check what's missing
dvc status

# Pull missing dependencies
dvc pull
```

**S3 connection issues:**
- Verify AWS credentials are configured
- Check `.dvc/config` has correct S3 remote settings
- Test S3 access: `aws s3 ls s3://robotdreams-5/dvcstore`
