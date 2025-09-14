"""
AI Provider factory for creating providers from configuration.
Supports automatic detection of available API keys and provider selection.
"""

import os;
from typing import Dict, Any, Optional, List;
from enum import Enum;

from .base import BaseProvider, GenerationResult;
from .anthropic_provider import AnthropicProvider;
from .openai_provider import OpenAIProvider;
from .xai_provider import XAIProvider;
from .gemini_provider import GeminiProvider;

class ProviderType( str, Enum ):
    """Available provider types"""
    ANTHROPIC = "anthropic";
    OPENAI = "openai";
    XAI = "xai";
    GEMINI = "gemini";

class ProviderFactory:
    """Factory for creating AI providers"""
    
    PROVIDER_CLASSES = {
        ProviderType.ANTHROPIC: AnthropicProvider,
        ProviderType.OPENAI: OpenAIProvider,  
        ProviderType.XAI: XAIProvider,
        ProviderType.GEMINI: GeminiProvider,
    };
    
    PROVIDER_ENV_KEYS = {
        ProviderType.ANTHROPIC: ["ANTHROPIC_API_KEY"],
        ProviderType.OPENAI: ["OPENAI_API_KEY"],
        ProviderType.XAI: ["XAI_API_KEY"],
        ProviderType.GEMINI: ["GOOGLE_AI_API_KEY", "GEMINI_API_KEY"],
    };
    
    DEFAULT_MODELS = {
        ProviderType.ANTHROPIC: "claude-3-5-sonnet-20241022",
        ProviderType.OPENAI: "gpt-4o-mini",
        ProviderType.XAI: "grok-beta", 
        ProviderType.GEMINI: "gemini-1.5-flash",
    };
    
    @classmethod
    def create_provider( cls, provider_type: ProviderType, model: Optional[str] = None, api_key: Optional[str] = None ) -> BaseProvider:
        """
        Create a provider instance.
        
        Args:
            provider_type: Type of provider to create
            model: Model name (uses default if not specified)
            api_key: API key (reads from env if not specified)
            
        Returns:
            Configured provider instance
        """
        if provider_type not in cls.PROVIDER_CLASSES:
            raise ValueError( f"Unsupported provider type: {provider_type}" );
        
        # Use default model if not specified
        if not model:
            model = cls.DEFAULT_MODELS[provider_type];
        
        # Get provider class and create instance
        provider_class = cls.PROVIDER_CLASSES[provider_type];
        return provider_class( api_key=api_key, model=model );
    
    @classmethod
    def detect_available_providers( cls ) -> Dict[ProviderType, bool]:
        """
        Detect which providers have API keys configured.
        
        Returns:
            Dict mapping provider types to availability
        """
        available = {};
        
        for provider_type, env_keys in cls.PROVIDER_ENV_KEYS.items():
            # Check if any of the expected env vars are set
            has_key = any( os.getenv( key ) for key in env_keys );
            available[provider_type] = has_key;
        
        return available;
    
    @classmethod
    def get_available_providers( cls ) -> List[ProviderType]:
        """
        Get list of providers that have API keys configured.
        
        Returns:
            List of available provider types
        """
        available = cls.detect_available_providers();
        return [provider_type for provider_type, is_available in available.items() if is_available];
    
    @classmethod
    def create_all_available( cls ) -> Dict[ProviderType, BaseProvider]:
        """
        Create instances of all available providers.
        
        Returns:
            Dict mapping provider types to configured instances
        """
        providers = {};
        available_types = cls.get_available_providers();
        
        for provider_type in available_types:
            try:
                providers[provider_type] = cls.create_provider( provider_type );
                print( f"✅ {provider_type.value} provider initialized" );
            except Exception as e:
                print( f"❌ Failed to initialize {provider_type.value}: {e}" );
        
        return providers;
    
    @classmethod  
    def create_cheapest_available( cls ) -> Optional[BaseProvider]:
        """
        Create the cheapest available provider (for cost-sensitive operations).
        
        Returns:
            Cheapest provider instance or None if no providers available
        """
        # Cost ranking (cheapest first)
        cost_ranking = [
            ProviderType.GEMINI,     # $0.25/1K tokens (flash)
            ProviderType.OPENAI,     # $0.15/1K tokens (4o-mini) 
            ProviderType.XAI,        # $2/1K tokens (grok-beta)
            ProviderType.ANTHROPIC,  # $3/1K tokens (sonnet)
        ];
        
        available_providers = cls.get_available_providers();
        
        for provider_type in cost_ranking:
            if provider_type in available_providers:
                try:
                    return cls.create_provider( provider_type );
                except Exception as e:
                    print( f"❌ Failed to create {provider_type.value}: {e}" );
        
        return None;

# Convenience functions
def create_provider( provider: str, model: Optional[str] = None ) -> BaseProvider:
    """Create provider from string name"""
    provider_type = ProviderType( provider.lower() );
    return ProviderFactory.create_provider( provider_type, model );

def get_available_providers() -> List[str]:
    """Get list of available provider names"""
    return [pt.value for pt in ProviderFactory.get_available_providers()];

def create_cheapest() -> Optional[BaseProvider]:
    """Create cheapest available provider"""
    return ProviderFactory.create_cheapest_available();