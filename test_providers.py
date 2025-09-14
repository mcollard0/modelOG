#!/usr/bin/env python3
"""
Test script for AI provider functionality.
Tests provider detection, factory creation, and basic functionality.
"""

import os;
import sys;
import asyncio;
sys.path.insert( 0, "src" );

from src.providers import ProviderFactory, get_available_providers, create_cheapest;

async def test_provider_detection():
    """Test provider detection and factory functionality"""
    print( "🔍 Testing AI provider detection..." );
    
    # Check what providers are available
    available = ProviderFactory.detect_available_providers();
    print( f"Provider availability: {available}" );
    
    available_list = get_available_providers();
    print( f"Available providers: {available_list}" );
    
    if not available_list:
        print( "⚠️ No API keys found - skipping provider tests" );
        print( "To test providers, set one of these environment variables:" );
        print( "  - ANTHROPIC_API_KEY" );
        print( "  - OPENAI_API_KEY" );
        print( "  - XAI_API_KEY" );
        print( "  - GOOGLE_AI_API_KEY" );
        return;
    
    # Test creating all available providers
    print( "\n🏭 Testing provider factory..." );
    providers = ProviderFactory.create_all_available();
    
    if providers:
        print( f"✅ Created {len( providers )} providers successfully" );
        
        # Test cheapest provider selection
        cheapest = create_cheapest();
        if cheapest:
            print( f"✅ Cheapest provider: {cheapest.__class__.__name__} ({cheapest.model})" );
            
            # Test a simple generation (only if we have a provider)
            print( "\n🤖 Testing simple generation..." );
            try:
                result = await cheapest.generate(
                    "Say hello in exactly 3 words.",
                    max_tokens=50,
                    temperature=0.1
                );
                
                if result.error_message:
                    print( f"❌ Generation failed: {result.error_message}" );
                else:
                    print( f"✅ Generation successful!" );
                    print( f"   Response: '{result.text}'" );
                    print( f"   Tokens: {result.tokens_used}" );
                    print( f"   Cost: ${result.cost_usd:.6f}" );
                    print( f"   Latency: {result.latency_ms}ms" );
            except Exception as e:
                print( f"❌ Generation test failed: {e}" );
        else:
            print( "❌ No cheapest provider available" );
    else:
        print( "❌ No providers could be created" );

def test_provider_costs():
    """Test provider cost calculations"""
    print( "\n💰 Testing provider cost calculations..." );
    
    # Test each provider type's cost calculation
    test_providers = [
        ( "anthropic", "claude-3-5-sonnet-20241022" ),
        ( "openai", "gpt-4o-mini" ),
        ( "gemini", "gemini-1.5-flash" ),
        ( "xai", "grok-beta" )
    ];
    
    for provider_name, model in test_providers:
        try:
            provider_class = ProviderFactory.PROVIDER_CLASSES[ProviderFactory.ProviderType( provider_name )];
            # Create mock instance to test cost calculation
            # This won't work without API keys, but we can still test the cost calculation logic
            cost_per_token = provider_class.COST_PER_1K_TOKENS.get( model, 0.001 ) / 1000;
            cost_1k = cost_per_token * 1000;
            print( f"  {provider_name:10} {model:25} ${cost_1k:.6f}/1K tokens" );
        except Exception as e:
            print( f"  {provider_name:10} {'ERROR':25} {str( e )[:30]}..." );

if __name__ == "__main__":
    print( "🚀 Testing AI provider system...\n" );
    
    # Test cost calculations (doesn't require API keys)
    test_provider_costs();
    
    # Test provider detection and creation
    asyncio.run( test_provider_detection() );
    
    print( "\n🎉 Provider tests completed!" );