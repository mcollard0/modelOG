# ModelOG - AI Training Data Generation System 🤖

**Generate high-quality training data for text-to-function mapping AI models**

ModelOG is a comprehensive system for creating, managing, and processing training data that teaches AI models to map natural language requests to structured function calls. Perfect for building AI assistants, function-calling models, and automated tool selection systems.

## ✨ Features

- **🧠 Multi-Provider AI Integration**: Support for Anthropic Claude, OpenAI GPT, X.AI Grok, and Google Gemini
- **💾 Flexible Database Support**: SQLite (default), MongoDB, and Databricks backends
- **📥 Data Import Pipeline**: CSV/TSV/Excel file processing with automatic schema detection  
- **🎯 Synthetic Data Generation**: AI-powered generation of diverse training examples
- **💰 Cost Optimization**: Automatic selection of cheapest available AI provider
- **🔄 Retry Logic**: Exponential backoff with intelligent error handling
- **📊 Rich CLI Interface**: Beautiful terminal UI with progress bars and status tables
- **🔧 Pluggable Architecture**: Extensible design for custom providers and backends

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone and enter directory
cd modelog

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

Set environment variables for your preferred AI providers:

```bash
# Choose one or more providers
export ANTHROPIC_API_KEY="your_anthropic_key"    # Claude models
export OPENAI_API_KEY="your_openai_key"          # GPT models  
export XAI_API_KEY="your_xai_key"                # Grok models
export GOOGLE_AI_API_KEY="your_google_key"       # Gemini models (NOT Google Places API)
```

### 3. Initialize System

```bash
# Check system status  
python modelog_cli.py status

# Generate 10 synthetic training examples
python modelog_cli.py synthesize --count 10

# Check status again to see new data
python modelog_cli.py status
```

## 📖 Usage Examples

### Generate Training Data

```bash
# Generate 50 examples using cheapest provider
python modelog_cli.py synthesize --count 50

# Use specific provider
python modelog_cli.py synthesize --provider anthropic --count 25

# Use custom template
python modelog_cli.py synthesize --template "Generate requests for file management tasks: {count} examples"
```

### Import Existing Data

```bash
# Import from CSV (auto-detects columns: prompt, function, arguments)
python modelog_cli.py import-data training_data.csv

# Custom column mapping
python modelog_cli.py import-data data.xlsx --prompt-col "user_request" --function-col "tool_name"

# Import with chunked processing
python modelog_cli.py import-data large_dataset.csv --chunk-size 5000
```

### System Management

```bash
# View detailed status
python modelog_cli.py status

# Enable verbose logging
python modelog_cli.py -v synthesize --count 5

# Get help for any command
python modelog_cli.py synthesize --help
```

## 🏗️ Architecture

ModelOG follows a modular architecture with clear separation of concerns:

```
src/
├── db/           # Database layer (SQLite/MongoDB/Databricks)
├── providers/    # AI provider integrations
└── ...

modelog_cli.py    # Main CLI orchestration tool
```

### Database Schema

- **prompts**: Natural language input texts with source tracking
- **functions**: Available function definitions (XML signatures)  
- **mappings**: Training pairs linking prompts to functions with arguments
- **provider_runs**: AI generation tracking with cost analysis
- **model_checkpoints**: Trained model storage with metadata

### AI Providers

| Provider | Models | Cost (1K tokens) | Status |
|----------|--------|------------------|--------|
| **OpenAI** | GPT-4o-mini, GPT-4o | $0.15-$5.00 | ✅ Active |
| **Anthropic** | Claude 3.5 Sonnet, Haiku | $1.00-$3.00 | ✅ Active |
| **Google** | Gemini 1.5 Flash, Pro | $0.25-$1.25 | ✅ Active |
| **X.AI** | Grok Beta | ~$2.00 | ✅ Active |

## 🎯 Training Data Format

ModelOG generates structured training data in this format:

```python
{
    "input_text": "I want to search for studies on pacs",
    "target_function": "start_index", 
    "target_arguments": {
        "inputDirectory": "/medical/studies",
        "fileMask": "*.dcm"
    },
    "confidence": 0.95,
    "validated": True
}
```

## 🔧 Advanced Configuration

### Database Backends

```bash
# SQLite (default)
export SQLITE_DB_PATH="custom_path.db"

# MongoDB  
export MONGODB_URI="mongodb://localhost:27017/modelog"

# Databricks
export DATABRICKS_SERVER_HOSTNAME="your-workspace.databricks.com"
export DATABRICKS_HTTP_PATH="/sql/1.0/warehouses/..."
export DATABRICKS_TOKEN="your-token"

# Set backend explicitly
export DB_BACKEND="sqlite"  # sqlite | mongodb | databricks
```

### Provider Configuration

```bash
# Enable SQL debugging
export SQL_DEBUG="true"

# Custom model selection  
python modelog_cli.py synthesize --provider openai  # Uses gpt-4o-mini default
```

## 📊 Cost Optimization

ModelOG automatically selects the cheapest available provider:

1. **Gemini 1.5 Flash** - $0.25/1K tokens
2. **OpenAI GPT-4o-mini** - $0.15/1K tokens  
3. **X.AI Grok Beta** - ~$2.00/1K tokens
4. **Anthropic Claude 3.5 Sonnet** - $3.00/1K tokens

Real-time cost tracking shows estimated spend for each generation.

## 🔄 Backup System

ModelOG includes automatic backup functionality:

- **Pre-commit Hooks**: Automatically create timestamped backups before major changes
- **Format**: `{filename}.{ISO-date}.{extension}` (e.g., `models.20240914.py`)  
- **Retention**: 50 copies for files <150KB, 25 copies for larger files
- **Location**: `backup/` directory with preserved folder structure

## 🚧 Roadmap

- [ ] **PyQt6 Desktop GUI** - Visual interface for data entry and validation
- [ ] **FastAPI Web Server** - REST API with Angular frontend  
- [ ] **PyTorch Training Pipeline** - T5-small baseline with fp16 optimization
- [ ] **Model Serving** - Inference API for trained models
- [ ] **Advanced Import** - PostgreSQL/MySQL direct connections
- [ ] **Testing Suite** - Comprehensive test coverage with CI/CD

## 🤝 Contributing

ModelOG follows these coding conventions:

- **Spaces inside parentheses**: `function( argument );`
- **Semicolons**: End statements with `;` even in Python  
- **Long lines**: Preferred over PEP8 line limits for readability
- **"useroaming"**: Portmanteau style for compound terms in quotes

## 🔗 Integration

### Forward Training Collection

ModelOG can collect real-world usage data from existing systems by modifying applications to log:

- User queries (natural language)
- Selected functions/tools  
- Function arguments used
- Success/failure rates

This creates a continuous learning loop for improving model accuracy.

## 📜 License

[Add your license here]

---

**🎉 Get Started**: Run `python modelog_cli.py status` to begin your AI training data journey!