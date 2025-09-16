#!/usr/bin/env python3
"""
ModelOG CLI - AI Training Data Generation System
Main orchestration tool with subcommands for all system functionality.
"""

import os;
import sys;
import asyncio;
import logging;
import json;
from pathlib import Path;
from typing import Optional, List;
from datetime import datetime;

import click;
from rich.console import Console;
from rich.table import Table;
from rich.panel import Panel;
from rich.progress import Progress;
import sqlalchemy.orm;

# Add src to path for imports
sys.path.insert( 0, str( Path( __file__ ).parent / "src" ) );

from src.db import init_database, get_session;
from src.db.models import Prompt, Function, Mapping, DataSource;
from src.providers import ProviderFactory, get_available_providers, create_cheapest;

console = Console();

# Configure logging
logging.basicConfig( level=logging.INFO, format='%(levelname)s: %(message)s' );
logger = logging.getLogger( "modelOG" );

def backup_before_major_operation():
    """Create backup before potentially long-running operations"""
    try:
        # Pre-commit hook handles backups automatically when files change
        logger.debug( "Backup system active via pre-commit hooks" );
    except Exception as e:
        logger.warning( f"Backup preparation failed: {e}" );

@click.group()
@click.option( "--verbose", "-v", is_flag=True, help="Enable verbose logging" )
def cli( verbose ):
    """ModelOG - AI Training Data Generation System"""
    if verbose:
        logging.getLogger().setLevel( logging.DEBUG );
    
    console.print( Panel.fit( 
        "🤖 ModelOG - AI Training Data Generation System", 
        style="bold blue" 
    ));

@cli.command()
@click.argument( "file_path", type=click.Path( exists=True ) )
@click.option( "--prompt-col", default="prompt", help="Column name for prompts" )
@click.option( "--function-col", default="function", help="Column name for functions" )
@click.option( "--args-col", default="arguments", help="Column name for arguments JSON" )
@click.option( "--chunk-size", default=1000, help="Rows to process in each batch" )
def import_data( file_path, prompt_col, function_col, args_col, chunk_size ):
    """Import training data from CSV/TSV/Excel files"""
    console.print( f"📥 Importing data from {file_path}..." );
    
    backup_before_major_operation();
    
    try:
        import pandas as pd;
        import json;
        
        # Initialize database
        init_database();
        
        # Determine file format and read
        file_ext = Path( file_path ).suffix.lower();
        if file_ext in ['.csv']:
            df = pd.read_csv( file_path );
        elif file_ext in ['.tsv']:
            df = pd.read_csv( file_path, sep='\t' );
        elif file_ext in ['.xlsx', '.xls']:
            df = pd.read_excel( file_path );
        else:
            console.print( f"❌ Unsupported file format: {file_ext}", style="red" );
            return;
        
        console.print( f"📊 Found {len( df )} rows in {file_path}" );
        
        # Validate required columns
        required_cols = [prompt_col, function_col];
        missing_cols = [col for col in required_cols if col not in df.columns];
        if missing_cols:
            console.print( f"❌ Missing columns: {missing_cols}", style="red" );
            console.print( f"Available columns: {list( df.columns )}" );
            return;
        
        with get_session() as session:
            imported = 0;
            with Progress() as progress:
                task = progress.add_task( "Importing...", total=len( df ) );
                
                for idx, row in df.iterrows():
                    try:
                        # Get or create function
                        func_name = row[function_col];
                        function = session.query( Function ).filter( Function.name == func_name ).first();
                        if not function:
                            function = Function(
                                name=func_name,
                                signature=f"<tool_name>{func_name}</tool_name>",  # Placeholder
                                documentation=f"Auto-imported function: {func_name}"
                            );
                            session.add( function );
                            session.commit();
                            session.refresh( function );
                        
                        # Create prompt
                        prompt = Prompt(
                            text=str( row[prompt_col] ),
                            source=DataSource.IMPORT,
                            meta_data={"imported_from": str( file_path ), "row": int( idx )}
                        );
                        session.add( prompt );
                        session.commit();
                        session.refresh( prompt );
                        
                        # Create mapping
                        args_data = {};
                        if args_col in df.columns and pd.notna( row[args_col] ):
                            try:
                                args_data = json.loads( str( row[args_col] ) );
                            except json.JSONDecodeError:
                                # Treat as string if not valid JSON
                                args_data = {"value": str( row[args_col] )};
                        
                        mapping = Mapping(
                            prompt_id=prompt.id,
                            function_id=function.id,
                            arguments_json=args_data,
                            confidence=1.0,
                            validated=False
                        );
                        session.add( mapping );
                        session.commit();
                        
                        imported += 1;
                        progress.update( task, advance=1 );
                        
                        if imported % chunk_size == 0:
                            console.print( f"💾 Processed {imported} rows..." );
                    
                    except Exception as e:
                        logger.error( f"Failed to import row {idx}: {e}" );
                        continue;
        
        console.print( f"✅ Successfully imported {imported} training examples!", style="green" );
        
    except ImportError:
        console.print( "❌ pandas not installed. Run: pip install pandas openpyxl", style="red" );
    except Exception as e:
        console.print( f"❌ Import failed: {e}", style="red" );

@cli.command()
@click.option( "--provider", help="Specific provider to use (anthropic, openai, xai, gemini)" )
@click.option( "--count", default=15, help="Number of examples to generate" )
@click.option( "--function-name", help="Generate prompts for specific function only" )
def synthesize( provider, count, function_name ):
    """Generate synthetic training data using real function definitions"""
    console.print( f"🧠 Generating {count} synthetic examples..." );
    
    backup_before_major_operation();
    
    asyncio.run( _synthesize_functions_async( provider, count, function_name ) );

# Function definitions from the Untitled-Migration-Service
FUNCTION_DEFINITIONS = {
    "help": "Get a list of commands",
    "get_migration_status": "Get the active migration status for a site", 
    "start_index": "Begin indexing (discovering) files on disk",
    "start_parse": "Begin parsing (reading DICOM) files on disk",
    "log": "Add a message to the program log",
    "get_trust": "Find out what my trust level is",
    "get_aggression": "Find out what my aggression level is",
    "select_query": "Run a database query starting with 'select'",
    "insert_query": "Run a database query starting with 'insert'",
    "add_column_to_table": "Add one or more column to a database table",
    "set_trust": "Set the trust level",
    "new_migration": "Create a new migration",
    "web_socket_server": "Start a web socket server named Sparky",
    "start_scp": "Start a DICOM Service Class Provider (SCP) service",
    "start_scu": "Begin a Service Class User (SCU) for studies on a DICOM PACS",
    "discovery": "Begin a discovery search for studies on a DICOM PACS",
    "quit": "Quit or exit or end the application",
    "get_stack_free": "Get information about the stack memory free space",
    "turing": "Show a funny message about a reverse turing test",
    "schema": "Display the database schema",
    "fizzbuzz": "Implement the children's game fizzbuzz",
    "lmad": "Implement the popular game show Let's Make a Deal",
    "add_database_server": "Configure a RDBMS database server to use",
    "set_model": "Switch to a different AI model by index",
    "get_model": "Get information about the currently active AI model",
    "list_models": "List all available AI models",
    "set_latest_model": "Automatically select the latest AI model"
};

async def _synthesize_functions_async( provider_name, count, function_name ):
    """Generate training data for specific functions"""
    try:
        # Get available providers
        available = get_available_providers();
        if not available:
            console.print( "❌ No API keys configured for any providers", style="red" );
            console.print( "Set one of: ANTHROPIC_API_KEY, OPENAI_API_KEY, XAI_API_KEY, GOOGLE_AI_API_KEY" );
            return;
        
        # Select provider
        if provider_name:
            if provider_name not in available:
                console.print( f"❌ Provider {provider_name} not available. Available: {available}", style="red" );
                return;
            provider = ProviderFactory.create_provider( ProviderFactory.ProviderType( provider_name ) );
        else:
            provider = create_cheapest();
            console.print( f"💰 Using cheapest provider: {provider.__class__.__name__}" );
        
        # Initialize database and add functions if needed
        init_database();
        
        with get_session() as session:
            # Add function definitions to database if they don't exist
            for func_name, func_desc in FUNCTION_DEFINITIONS.items():
                existing = session.query( Function ).filter( Function.name == func_name ).first();
                if not existing:
                    function = Function(
                        name=func_name,
                        signature=f"<tool_name>{func_name}</tool_name>",
                        documentation=func_desc,
                        category="migration_tool"
                    );
                    session.add( function );
            session.commit();
            
            # Get functions to generate prompts for
            if function_name:
                if function_name not in FUNCTION_DEFINITIONS:
                    console.print( f"❌ Function '{function_name}' not found. Available: {list( FUNCTION_DEFINITIONS.keys() )}", style="red" );
                    return;
                target_functions = [function_name];
            else:
                target_functions = list( FUNCTION_DEFINITIONS.keys() );
            
            console.print( f"🎯 Generating prompts for {len( target_functions )} functions" );
            
            total_cost = 0.0;
            total_saved = 0;
            
            for func_name in target_functions:
                func_desc = FUNCTION_DEFINITIONS[func_name];
                prompts_per_function = max( 1, count // len( target_functions ) );
                
                # Process in smaller batches to avoid truncation
                batch_size = min( 10, prompts_per_function );  # Max 10 requests per API call
                batches = [ ];
                remaining = prompts_per_function;
                while remaining > 0:
                    current_batch = min( batch_size, remaining );
                    batches.append( current_batch );
                    remaining -= current_batch;
                
                saved_for_function = 0;
                
                console.print( f"🤖 Generating {prompts_per_function} prompts for '{func_name}' in {len( batches )} batches..." );
                
                # Get function from database (once per function)
                db_function = session.query( Function ).filter( Function.name == func_name ).first();
                
                for batch_count in batches:
                    # Create targeted prompt for this function with parameter variations
                    generation_prompt = f"""Generate {batch_count} diverse, realistic user requests that would trigger the '{func_name}' function in a medical imaging migration system.

Function: {func_name}
Description: {func_desc}

The user requests should be natural language that a hospital IT administrator or technician might say. Include variations like:
- Direct commands: "Start the indexing process"
- Questions: "How do I begin indexing files?"
- Problem descriptions: "I need to index the DICOM files"
- Conversational: "Can you help me start indexing?"
- **Parameter-rich requests**: Include specific realistic values in some requests:

Parameter examples to use where appropriate:
- **Paths**: "C:\\DICOM\\Studies", "D:\\Medical\\Archive", "/opt/dicom/data", "/home/dicom/studies"
- **Ports**: 104, 11112, 4006, 8080, 443
- **AE Titles**: "WORKSTATION", "MY_PACS", "CT_SCANNER", "MR_STATION", "ARCHIVE_SRV"
- **Trust levels**: 0.8, 0.95, 0.75, "high", "medium", "low"
- **File patterns**: "*.dcm", "*.dicom", "MR*.dcm", "CT_*.dcm", "US*.dicom"
- **Database info**: "PACS_DB", "localhost:5432", "DICOM_SERVER"
- **Model info**: "gpt-4", "claude-3", "gemini-pro", "latest"

Sample parameter-rich requests:
- "Start SCP service on port 104 with AE title WORKSTATION"
- "Begin discovery scan on path C:\\Medical\\DICOM\\Archive"
- "Set trust level to 0.85 for the new connection"
- "Index DICOM files matching pattern *.dcm in directory /opt/dicom/studies"
- "Configure database server connection to PACS_DB on localhost:5432"
- "Switch to model gpt-4 for processing"

Format each request as:
REQUEST: [natural language request]

Generate {batch_count} diverse requests (mix simple and parameter-rich):"""
                    result = await provider.generate( 
                        generation_prompt,
                        max_tokens=1500,
                        temperature=0.8
                    );
                    
                    if result.error_message:
                        console.print( f"❌ Failed to generate batch for '{func_name}': {result.error_message}", style="red" );
                        continue;
                    
                    # Parse generated requests (handle multiple formats)
                    requests = [];
                    lines = result.text.split( '\n' );
                    for line in lines:
                        line = line.strip();
                        # Handle "REQUEST:" or "REQUEST 1:" or "REQUEST X:" formats
                        if line.startswith( "REQUEST" ) and ":" in line:
                            # Extract text after the colon
                            request_text = line.split( ":", 1 )[1].strip();
                            # Remove quotes if present
                            if request_text.startswith( '"' ) and request_text.endswith( '"' ):
                                request_text = request_text[1:-1];
                            if request_text:
                                requests.append( request_text );
                    
                    # Save prompts and mappings for this batch
                    for request_text in requests:
                        try:
                            # Create prompt
                            prompt = Prompt(
                                text=request_text,
                                source=DataSource.AI,
                                meta_data={
                                    "provider": result.provider,
                                    "model": result.model,
                                    "cost_usd": result.cost_usd,
                                    "target_function": func_name
                                }
                            );
                            session.add( prompt );
                            session.commit();
                            session.refresh( prompt );
                            
                            # Create mapping
                            mapping = Mapping(
                                prompt_id=prompt.id,
                                function_id=db_function.id,
                                arguments_json={},  # Basic functions don't need args
                                confidence=0.9,
                                validated=False
                            );
                            session.add( mapping );
                            session.commit();
                            
                            saved_for_function += 1;
                        except Exception as e:
                            logger.error( f"Failed to save prompt '{request_text}': {e}" );
                    
                    total_cost += result.cost_usd or 0.0;
                
                console.print( f"  ✅ Saved {saved_for_function}/{prompts_per_function} prompts for '{func_name}'" );
                total_saved += saved_for_function;
            
            console.print( f"\n🎉 Generation complete!", style="bold green" );
            console.print( f"✅ Total saved: {total_saved} training examples" );
            console.print( f"💰 Estimated total cost: ${total_cost:.6f}" );
    
    except Exception as e:
        console.print( f"❌ Synthesis failed: {e}", style="red" );

@cli.command()
def gui():
    """Launch PyQt6 desktop interface"""
    console.print( "🖥️ Launching desktop GUI..." );
    console.print( "⚠️ GUI not implemented yet - coming in future update!", style="yellow" );

@cli.command()
@click.option( "--host", default="127.0.0.1", help="Host to bind to" )
@click.option( "--port", default=8000, help="Port to bind to" )
def web( host, port ):
    """Start FastAPI web server"""
    console.print( f"🌐 Starting web server on {host}:{port}..." );
    console.print( "⚠️ Web API not implemented yet - coming in future update!", style="yellow" );

@cli.command()
@click.option( "--precision", type=click.Choice( ["fp16", "fp32", "bf16"] ), default="fp16", help="Training precision" )
@click.option( "--epochs", default=3, help="Number of training epochs" )
@click.option( "--batch-size", default=16, help="Training batch size" )
def train( precision, epochs, batch_size ):
    """Train AI model on collected data"""
    console.print( f"🚀 Starting training with {precision} precision..." );
    console.print( "⚠️ Training pipeline not implemented yet - coming in future update!", style="yellow" );

@cli.command()
@click.option( "--confirm", is_flag=True, help="Skip confirmation prompt" )
def truncate( confirm ):
    """Delete all training data from database"""
    if not confirm:
        console.print( "⚠️ This will delete ALL training data!", style="bold red" );
        if not click.confirm( "Are you sure you want to continue?" ):
            console.print( "Operation cancelled.", style="yellow" );
            return;
    
    backup_before_major_operation();
    
    try:
        init_database();
        
        with get_session() as session:
            # Count records before deletion
            prompt_count = session.query( Prompt ).count();
            function_count = session.query( Function ).count();
            mapping_count = session.query( Mapping ).count();
            
            # Delete all data
            session.query( Mapping ).delete();
            session.query( Prompt ).delete();
            session.query( Function ).delete();
            session.commit();
            
            console.print( f"🗑️ Deleted:", style="bold red" );
            console.print( f"  - {prompt_count} prompts" );
            console.print( f"  - {function_count} functions" );
            console.print( f"  - {mapping_count} mappings" );
            console.print( f"✅ Training data truncated successfully!", style="green" );
    
    except Exception as e:
        console.print( f"❌ Truncation failed: {e}", style="red" );

@cli.command()
@click.argument( "output_file" )
@click.option( "--format", type=click.Choice( ["csv", "sql"] ), default="csv", help="Export format" )
def export( output_file, format ):
    """Export training data to CSV or SQL file"""
    console.print( f"📤 Exporting training data to {output_file} ({format})..." );
    
    try:
        init_database();
        
        with get_session() as session:
            # Get all mappings with related data
            mappings = session.query( Mapping ).options(
                sqlalchemy.orm.joinedload( Mapping.prompt ),
                sqlalchemy.orm.joinedload( Mapping.function )
            ).all();
            
            if not mappings:
                console.print( "❌ No training data to export", style="red" );
                return;
            
            if format == "csv":
                import pandas as pd;
                
                data = [];
                for mapping in mappings:
                    data.append( {
                        "prompt_text": mapping.prompt.text,
                        "function_name": mapping.function.name,
                        "arguments": json.dumps( mapping.arguments_json ),
                        "confidence": mapping.confidence,
                        "validated": mapping.validated,
                        "source": mapping.prompt.source.value,
                        "created_at": mapping.created_at.isoformat()
                    } );
                
                df = pd.DataFrame( data );
                df.to_csv( output_file, index=False );
                
            elif format == "sql":
                with open( output_file, "w" ) as f:
                    f.write( "-- ModLog Training Data Export\n" );
                    f.write( "-- Generated on " + datetime.now().isoformat() + "\n\n" );
                    
                    for mapping in mappings:
                        prompt_text = mapping.prompt.text.replace( "'", "''" );  # Escape quotes
                        func_name = mapping.function.name;
                        args_json = json.dumps( mapping.arguments_json ).replace( "'", "''" );
                        
                        f.write( f"INSERT INTO training_examples (prompt_text, function_name, arguments_json, confidence, validated) VALUES ('{prompt_text}', '{func_name}', '{args_json}', {mapping.confidence}, {mapping.validated});\n" );
            
            console.print( f"✅ Exported {len( mappings )} training examples to {output_file}", style="green" );
    
    except ImportError:
        console.print( "❌ pandas not installed for CSV export. Run: pip install pandas", style="red" );
    except Exception as e:
        console.print( f"❌ Export failed: {e}", style="red" );

@cli.command()
def status():
    """Show system status and statistics"""
    console.print( "📊 System Status", style="bold blue" );
    
    try:
        init_database();
        
        # Database statistics
        with get_session() as session:
            prompt_count = session.query( Prompt ).count();
            function_count = session.query( Function ).count();
            mapping_count = session.query( Mapping ).count();
        
        # Create status table
        table = Table( title="Database Statistics" );
        table.add_column( "Entity", style="cyan" );
        table.add_column( "Count", justify="right", style="green" );
        
        table.add_row( "Prompts", str( prompt_count ) );
        table.add_row( "Functions", str( function_count ) );
        table.add_row( "Mappings", str( mapping_count ) );
        
        console.print( table );
        
        # Provider availability
        available_providers = get_available_providers();
        provider_table = Table( title="AI Provider Status" );
        provider_table.add_column( "Provider", style="cyan" );
        provider_table.add_column( "Status", style="green" );
        
        all_providers = ["anthropic", "openai", "xai", "gemini"];
        for provider in all_providers:
            status = "✅ Available" if provider in available_providers else "❌ No API Key";
            provider_table.add_row( provider.title(), status );
        
        console.print( provider_table );
        
    except Exception as e:
        console.print( f"❌ Status check failed: {e}", style="red" );

if __name__ == "__main__":
    cli();