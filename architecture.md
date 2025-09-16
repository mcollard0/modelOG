# ModelOG Architecture

AI Training Data Generation System for Text-to-Function Mapping

## Overview
ModelOG generates training data for text-to-text AI models that map natural language inputs to structured function calls. The system supports multiple data input modalities, pluggable database backends, and comprehensive AI provider integration.

## Tech Stack

### Core Technologies
- **Python 3.10+**: Runtime environment
- **PyTorch + Transformers**: Model training framework  
- **SQLModel**: ORM with SQLite default backend
- **FastAPI**: Async REST API server
- **PyQt6**: Desktop GUI framework
- **Angular 17 + Material UI**: Web frontend

### AI Providers
- **Anthropic**: Claude models via Anthropic API
- **OpenAI**: GPT models via OpenAI API  
- **X.AI**: Grok models via XAI API
- **Google**: Gemini models via Google AI Studio

### Database Support
- **SQLite**: Primary/default backend (local files)
- **MongoDB**: Optional via Motor async driver
- **Databricks**: Optional via SQLAlchemy HTTP connector

## Database Schema

### Core Entities

#### prompts
```sql
-- Natural language inputs for training
CREATE TABLE prompts (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    source VARCHAR( 50 ) NOT NULL, -- 'ai', 'user', 'import', 'web'
    metadata JSON,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### functions  
```sql
-- Available function definitions
CREATE TABLE functions (
    id INTEGER PRIMARY KEY,
    name VARCHAR( 100 ) NOT NULL UNIQUE,
    signature TEXT NOT NULL, -- XML tool description
    documentation TEXT,
    category VARCHAR( 50 ),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### mappings
```sql  
-- Training pairs: natural language -> function call
CREATE TABLE mappings (
    id INTEGER PRIMARY KEY,
    prompt_id INTEGER NOT NULL,
    function_id INTEGER NOT NULL, 
    arguments_json JSON NOT NULL, -- Function call parameters
    confidence REAL DEFAULT 1.0,
    validated BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY( prompt_id ) REFERENCES prompts( id ),
    FOREIGN KEY( function_id ) REFERENCES functions( id )
);
```

#### provider_runs
```sql
-- AI generation tracking and cost analysis  
CREATE TABLE provider_runs (
    id INTEGER PRIMARY KEY,
    provider VARCHAR( 50 ) NOT NULL, -- 'anthropic', 'openai', 'xai', 'gemini'
    model VARCHAR( 100 ) NOT NULL,
    parameters_json JSON NOT NULL, -- temperature, max_tokens, etc
    prompt_id INTEGER,
    response_text TEXT,
    tokens_used INTEGER,
    latency_ms INTEGER,
    cost_usd REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY( prompt_id ) REFERENCES prompts( id )
);
```

## API Endpoints

### REST API (FastAPI)
- `GET /prompts` - List prompts with pagination
- `POST /prompts` - Create new prompt
- `GET /functions` - List available functions
- `POST /functions` - Register new function
- `GET /mappings` - List training mappings
- `POST /mappings` - Create prompt->function mapping
- `POST /generate` - Generate synthetic data via AI providers
- `POST /train` - Trigger model training pipeline
- `GET /models` - List trained model checkpoints

### CLI Commands (modelOG_cli.py)
- `modelOG import FILE --map columns` - Import data from CSV/TSV/Excel
- `modelOG synthesize --provider=anthropic --count=100` - Generate synthetic data
- `modelOG gui` - Launch PyQt6 desktop interface
- `modelOG web` - Start FastAPI server
- `modelOG train --precision=fp16 --epochs=10` - Train model
- `modelOG eval --checkpoint=models/latest/` - Evaluate model performance

## Key Business Logic Rules

### Data Generation Pipeline
1. **Function Registration**: Import XML tool descriptions from existing systems
2. **Prompt Generation**: Use AI providers to create diverse natural language variants
3. **Mapping Creation**: Associate prompts with appropriate function calls + parameters  
4. **Validation**: Manual review via GUI/web interface
5. **Training**: Generate model-ready datasets for PyTorch training

### Model Training Flow
1. **Data Preparation**: Export mappings to tokenized format
2. **Model Selection**: T5-small baseline with custom tokenizer  
3. **Training Loop**: Gradient accumulation with fp16 precision
4. **Checkpointing**: Save models with metadata to models/{date}/ 
5. **Evaluation**: Measure accuracy on validation set

## TODO List

### 🔧 Immediate Tasks (Remove after completion and user satisfaction)
- **Model Persistence & CLI Enhancement**: Modify enhanced_inference.py to automatically save/load models, add CLI args for PKL management, improve training options
- **Project Rename**: Change all "modlog" references to "modelOG" using grep, rename directory, update all files
- **Git Integration**: Add PKL files to .gitignore, ACP with new modelOG repo creation
- **Documentation**: Create comprehensive README.md
- **Model Integration**: Add todo for integrating local model into Lethologic_Anomia and untitledMigrationProject as primary model with fallback
- **Fallback Strategy**: Implement confidence threshold with fallback to Anthropic, add failed queries as training data
- **Model Backup**: Implement model backup system with timestamp versioning before training
- **Configurable Model Path**: Make model location configurable for shared usage across projects

## Current Feature Status

### ✅ Completed
- Project structure and Git repository initialization
- Architecture documentation framework
- Enhanced inference system with 113,350+ parameters
- Training data generation (1,112+ examples across 27 functions)
- Multi-provider AI integration (Anthropic, OpenAI, X.AI, Gemini)
- Database layer with SQLite backend
- Parameter extraction and DICOM-aware training data

### 🚧 In Progress  
- Model persistence and CLI enhancements
- Project renaming to modelOG

### 📋 Planned
- AI provider integration (Anthropic, OpenAI, X.AI, Gemini)
- Data import pipelines (CSV/Excel/Database)
- Desktop GUI with PyQt6
- Web interface with Angular
- PyTorch training pipeline
- CLI orchestration tool

## Known Issues/Constraints

### Environment Requirements
- **API Keys**: Separate keys required for each AI provider
  - `ANTHROPIC_API_KEY` for Claude models
  - `OPENAI_API_KEY` for GPT models  
  - `XAI_API_KEY` for Grok models
  - `GOOGLE_AI_API_KEY` for Gemini models (NOT Google Places)

### Performance Considerations
- **Memory**: fp16 precision recommended for training (50% memory reduction)
- **Storage**: SQLite sufficient for <100K training examples
- **Scaling**: MongoDB/Databricks for larger datasets

### Integration Points
- **Existing Systems**: Import function definitions from `../Untitled-Migration-Service/`
- **Training Data**: Collect real usage from production systems for "useroaming"
- **Backup Strategy**: Pre-commit hooks copy changed files with ISO-8601 timestamps

## Migration Plan
1. **Phase 1**: Core database + import functionality
2. **Phase 2**: AI provider integration + synthetic generation  
3. **Phase 3**: GUI interfaces (desktop + web)
4. **Phase 4**: Training pipeline + model serving
5. **Phase 5**: Production integration + continuous learning