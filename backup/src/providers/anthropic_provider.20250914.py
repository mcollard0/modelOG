"""
Anthropic Claude provider implementation.
Supports Claude 3 models with proper cost tracking.
"""

import os;
from typing import Dict, Any, Optional, Tuple;

from .base import BaseProvider, GenerationResult, AuthenticationError, RateLimitError;

class AnthropicProvider( BaseProvider ):
    """Anthropic Claude provider"""
    
    # Cost estimates per 1K tokens (as of 2024) 
    COST_PER_1K_TOKENS = {
        "claude-3-haiku-20240307": 0.00025,      # $0.25/1K tokens
        "claude-3-sonnet-20240229": 0.003,       # $3/1K tokens  
        "claude-3-opus-20240229": 0.015,         # $15/1K tokens
        "claude-3-5-sonnet-20241022": 0.003,     # $3/1K tokens
        "claude-3-5-haiku-20241022": 0.001,      # $1/1K tokens
    };
    
    def __init__( self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022" ):
        if not api_key:
            api_key = os.getenv( "ANTHROPIC_API_KEY" );
        
        if not api_key:
            raise AuthenticationError( "ANTHROPIC_API_KEY environment variable not set" );
        
        super().__init__( api_key, model );
        
        # Initialize Anthropic client
        try:
            import anthropic;
            self.client = anthropic.AsyncAnthropic( api_key=api_key );
        except ImportError:
            raise ImportError( "Anthropic library not installed. Run: pip install anthropic" );
    
    def _get_cost_per_token( self ) -> float:
        """Get cost per token for the model"""
        return self.COST_PER_1K_TOKENS.get( self.model, 0.003 ) / 1000;  # Convert to per-token
    
    async def _generate_raw( self, prompt: str, parameters: Dict[str, Any] ) -> Tuple[str, Optional[int]]:
        """Generate text using Anthropic Claude API"""
        try:
            # Convert temperature and max_tokens for Anthropic API
            anthropic_params = {
                "model": self.model,
                "max_tokens": parameters.get( "max_tokens", 1024 ),
                "temperature": parameters.get( "temperature", 0.7 ),
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            };
            
            # Add system message if provided
            if "system" in parameters:
                anthropic_params["system"] = parameters["system"];
            
            # Call Anthropic API
            response = await self.client.messages.create( **anthropic_params );
            
            # Extract response text
            response_text = "";
            if response.content and len( response.content ) > 0:
                response_text = response.content[0].text;
            
            # Extract token usage
            tokens_used = None;
            if hasattr( response, 'usage' ):
                tokens_used = response.usage.input_tokens + response.usage.output_tokens;
            
            return response_text, tokens_used;
            
        except Exception as e:
            error_str = str( e ).lower();
            
            # Map common errors
            if "invalid api key" in error_str or "authentication" in error_str:
                raise AuthenticationError( f"Authentication failed: {e}" );
            elif "rate limit" in error_str or "429" in error_str:
                raise RateLimitError( f"Rate limit exceeded: {e}" );
            else:
                raise;  # Re-raise original exception
    
    @classmethod
    def from_env( cls, model: str = "claude-3-5-sonnet-20241022" ) -> "AnthropicProvider":
        """Create provider from environment variables"""
        return cls( model=model );