#!/usr/bin/env python3
"""
ModLog CLI - AI Training Data Generation System
Main orchestration tool with subcommands for all system functionality.
"""

import os;
import sys;
import asyncio;
import logging;
from pathlib import Path;
from typing import Optional, List;

import click;
from rich.console import Console;
from rich.table import Table;
from rich.panel import Panel;
from rich.progress import Progress;

# Add src to path for imports
sys.path.insert( 0, str( Path( __file__ ).parent / "src" ) );

from src.db import init_database, get_session;
from src.db.models import Prompt, Function, Mapping, DataSource;
from src.providers import ProviderFactory, get_available_providers, create_cheapest;

console = Console();

# Configure logging
logging.basicConfig( level=logging.INFO, format='%(levelname)s: %(message)s' );
logger = logging.getLogger( "modelog" );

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
    """ModLog - AI Training Data Generation System"""
    if verbose:
        logging.getLogger().setLevel( logging.DEBUG );
    
    console.print( Panel.fit( 
        "🤖 ModLog - AI Training Data Generation System", 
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
@click.option( "--count", default=10, help="Number of examples to generate" )
@click.option( "--template", help="Custom prompt template" )
def synthesize( provider, count, template ):
    """Generate synthetic training data using AI providers"""
    console.print( f"🧠 Generating {count} synthetic examples..." );
    
    backup_before_major_operation();
    
    asyncio.run( _synthesize_async( provider, count, template ) );

async def _synthesize_async( provider_name, count, template ):
    """Async implementation of synthesize command"""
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
        
        # Initialize database
        init_database();
        
        # Default template for generating training data
        default_template = """Generate {count} diverse natural language requests that a user might make to accomplish different tasks. 

For each request, format as:
REQUEST: [natural language request]

Focus on variety - include questions, commands, requests for help, specific tasks, etc. Make them realistic and conversational.

Examples:
REQUEST: I need help organizing my files
REQUEST: Can you search for documents about project planning?
REQUEST: Show me the latest reports from last month
REQUEST: I want to backup my important data

Now generate {count} more diverse requests:"""
        
        prompt_template = template or default_template;
        generation_prompt = prompt_template.format( count=count );
        
        console.print( f"🤖 Generating with {provider.__class__.__name__}..." );
        result = await provider.generate( 
            generation_prompt,
            max_tokens=2000,
            temperature=0.8
        );
        
        if result.error_message:
            console.print( f"❌ Generation failed: {result.error_message}", style="red" );
            return;
        
        # Parse generated requests
        requests = [];
        lines = result.text.split( '\n' );
        for line in lines:
            line = line.strip();
            if line.startswith( "REQUEST:" ):
                request_text = line.replace( "REQUEST:", "" ).strip();
                if request_text:
                    requests.append( request_text );
        
        console.print( f"📝 Extracted {len( requests )} requests from AI response" );
        
        # Save to database
        with get_session() as session:
            saved = 0;
            for request_text in requests:
                try:
                    prompt = Prompt(
                        text=request_text,
                        source=DataSource.AI,
                        meta_data={
                            "provider": result.provider,
                            "model": result.model,
                            "cost_usd": result.cost_usd,
                            "template_used": bool( template )
                        }
                    );
                    session.add( prompt );
                    session.commit();
                    saved += 1;
                except Exception as e:
                    logger.error( f"Failed to save prompt '{request_text}': {e}" );
            
            console.print( f"✅ Saved {saved} prompts to database", style="green" );
            console.print( f"💰 Generation cost: ${result.cost_usd:.6f}" );
    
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