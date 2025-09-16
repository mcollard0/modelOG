# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Core Development Commands

### Environment Setup
```bash
# Setup virtual environment and dependencies
python3 -m venv venv;
source venv/bin/activate;
pip install -r requirements.txt;
```

### Essential CLI Operations
```bash
# Check system status and provider availability
python modelOG_cli.py status

# Generate synthetic training data
python modelOG_cli.py synthesize --count 50
python modelOG_cli.py synthesize --provider anthropic --count 25

# Import training data from files
python modelOG_cli.py import-data training_data.csv
python modelOG_cli.py import-data data.xlsx --prompt-col "user_request" --function-col "tool_name"

# Export training data for analysis
python modelOG_cli.py export training_export.csv --format csv

# Truncate database (careful!)
python modelOG_cli.py truncate --confirm
```

### Enhanced Inference Model Operations
```bash
# Train model with existing data
python enhanced_inference.py train --force-retrain --epochs 5

# Test model predictions
python enhanced_inference.py predict "Start indexing DICOM files in /medical/studies"

# Run model evaluation
python enhanced_inference.py evaluate --test-split 0.2
```

### Testing Commands
```bash
# Test database setup and models
python test_db_setup.py

# Test AI provider connections
python test_providers.py

# Run inference engine tests  
python test_inference.py
```

## Architecture Overview

### Database Schema (SQLite/MongoDB/Databricks)
- **prompts**: Natural language inputs with source tracking (`DataSource`: ai|user|import|web)
- **functions**: Available function definitions with XML signatures and categories  
- **mappings**: Training pairs linking prompts → functions + arguments with confidence scores
- **provider_runs**: AI generation tracking with cost analysis and latency metrics
- **model_checkpoints**: Trained model storage with metadata and performance metrics

### Key Components

#### `src/db/models.py` - Core Data Models
- `Prompt`, `Function`, `Mapping` classes using SQLModel ORM
- Relationships configured for efficient joins and queries  
- JSON columns for flexible metadata and argument storage

#### `src/providers/` - AI Provider Integration
- `ProviderFactory`: Auto-detects API keys, creates cheapest available provider
- Provider hierarchy: Gemini ($0.25/1K) → OpenAI ($0.15/1K) → XAI ($2.00/1K) → Anthropic ($3.00/1K)
- Base provider interface with retry logic and cost tracking

#### `modelOG_cli.py` - Main CLI Orchestrator  
- Rich terminal UI with progress bars and status tables
- Batch processing with chunked data import/export
- Function definitions for 27 medical imaging migration tools

#### `enhanced_inference.py` - Machine Learning Pipeline
- Random Forest classifier with TF-IDF + engineered features (113,350+ parameters)
- Parameter extraction using regex patterns for DICOM-specific data
- Model persistence with automatic backup system

### Provider Configuration
Environment variables required for AI generation:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."        # Claude models
export OPENAI_API_KEY="sk-..."               # GPT models
export XAI_API_KEY="xai-..."                 # Grok models  
export GOOGLE_AI_API_KEY="AI..."             # Gemini models (NOT Google Places API)
```

### Database Backend Selection
```bash
# SQLite (default)
export SQLITE_DB_PATH="modelOG.db"

# MongoDB
export MONGODB_URI="mongodb://localhost:27017/modelog"
export DB_BACKEND="mongodb"

# Databricks
export DATABRICKS_SERVER_HOSTNAME="workspace.databricks.com"
export DATABRICKS_HTTP_PATH="/sql/1.0/warehouses/..."
export DATABRICKS_TOKEN="dapi..."
export DB_BACKEND="databricks"
```

## Development Guidelines

### Architecture Documentation Rules
- **ALWAYS** read `architecture.md` before writing code per project rule hierarchy
- Update `architecture.md` after major features with complete database schema changes
- Document new API endpoints and business logic rules in same file

### Backup System Integration  
- Pre-commit hooks create timestamped backups: `{filename}.{ISO-8601}.{ext}`
- Maintain ≤50 copies for files <150KB, ≤25 for larger files
- Location: `backup/` directory with preserved folder structure

### Code Style Requirements
- Spaces inside function/method parentheses: `function( argument );`
- Semicolons end statements, even in Python: `import sys;`
- Long lines preferred over PEP8 limits for readability
- Use "useroaming" portmanteau style for compound terms in quotes

### Adding New Training Data Sources
1. Import function definitions via `modelOG_cli.py import-data`
2. Generate synthetic variants via `python modelOG_cli.py synthesize --function-name new_func`
3. Update `FUNCTION_DEFINITIONS` dict in `modelOG_cli.py` if adding core functions
4. Retrain models: `python enhanced_inference.py train --force-retrain`

### Model Integration Workflow
- Local models trained here integrate with `Lethologic_Anomia` and `Untitled-Migration-Service` as primary inference
- Confidence threshold fallback to Anthropic for failed predictions  
- Failed queries automatically added as training data for continuous learning

### Git Workflow (ACP Pattern)
```bash
# Before major changes, backup system activates automatically
python modelOG_cli.py synthesize --count 100    # Triggers pre-commit backup

# Commit with descriptive message including file changes
git add .; git commit -m "Enhanced model training pipeline

WARP.md: +67/-0 (new comprehensive development guide)
enhanced_inference.py: +15/-8 (improved parameter extraction)  
modelOG_cli.py: +23/-5 (added batch processing for imports)";

git push origin main;
```

### Function Categories and Parameter Extraction
The system recognizes these parameter types in natural language:
- **Ports**: `port 104`, `on port 11112`
- **AE Titles**: `AE title WORKSTATION`, `ae_title MY_PACS`
- **Paths**: `C:\DICOM\Studies`, `/opt/dicom/data`
- **File Patterns**: `*.dcm`, `CT_*.dicom`, `MR*.dcm`
- **Trust Levels**: `trust level 0.85`, `set trust to high`
- **Database Info**: `PACS_DB`, `localhost:5432`
- **Model Selection**: `switch to gpt-4`, `use claude-3`