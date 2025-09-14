"""
OpenAI GPT provider implementation.
Supports GPT-4 and GPT-3.5 models with proper cost tracking.
"""

import os;
from typing import Dict, Any, Optional, Tuple;

from .base import BaseProvider, GenerationResult, AuthenticationError, RateLimitError;

class OpenAIProvider( BaseProvider ):
    """OpenAI GPT provider"""
    
    # Cost estimates per 1K tokens (as of 2024)
    COST_PER_1K_TOKENS = {
        "gpt-4": 0.03,                    # $30/1K tokens (input)
        "gpt-4-turbo": 0.01,              # $10/1K tokens  
        "gpt-4o": 0.005,                  # $5/1K tokens
        "gpt-4o-mini": 0.00015,           # $0.15/1K tokens
        "gpt-3.5-turbo": 0.0015,          # $1.5/1K tokens
        "gpt-3.5-turbo-instruct": 0.0015, # $1.5/1K tokens
    };
    
    def __init__( self, api_key: Optional[str] = None, model: str = "gpt-4o-mini" ):
        if not api_key:
            api_key = os.getenv( "OPENAI_API_KEY" );
        
        if not api_key:
            raise AuthenticationError( "OPENAI_API_KEY environment variable not set" );
        
        super().__init__( api_key, model );
        
        # Initialize OpenAI client
        try:
            from openai import AsyncOpenAI;
            self.client = AsyncOpenAI( api_key=api_key );
        except ImportError:
            raise ImportError( "OpenAI library not installed. Run: pip install openai" );
    
    def _get_cost_per_token( self ) -> float:
        """Get cost per token for the model"""
        return self.COST_PER_1K_TOKENS.get( self.model, 0.0015 ) / 1000;  # Convert to per-token
    
    async def _generate_raw( self, prompt: str, parameters: Dict[str, Any] ) -> Tuple[str, Optional[int]]:
        """Generate text using OpenAI API"""
        try:
            # Convert parameters for OpenAI API
            openai_params = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                "max_tokens": parameters.get( "max_tokens", 1024 ),
                "temperature": parameters.get( "temperature", 0.7 )
            };
            
            # Add system message if provided
            if "system" in parameters:
                openai_params["messages"].insert( 0, {
                    "role": "system",
                    "content": parameters["system"]
                });
            
            # Call OpenAI API
            response = await self.client.chat.completions.create( **openai_params );
            
            # Extract response text
            response_text = "";
            if response.choices and len( response.choices ) > 0:
                response_text = response.choices[0].message.content or "";
            
            # Extract token usage
            tokens_used = None;
            if hasattr( response, 'usage' ) and response.usage:
                tokens_used = response.usage.prompt_tokens + response.usage.completion_tokens;
            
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
    def from_env( cls, model: str = "gpt-4o-mini" ) -> "OpenAIProvider":
        """Create provider from environment variables"""
        return cls( model=model );