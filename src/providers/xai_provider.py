"""
XAI Grok provider implementation.
Uses custom HTTP client since no official SDK exists yet.
"""

import os;
import json;
from typing import Dict, Any, Optional, Tuple;

from .base import BaseProvider, GenerationResult, AuthenticationError, RateLimitError;

class XAIProvider( BaseProvider ):
    """XAI Grok provider"""
    
    # Cost estimates per 1K tokens (estimated based on current pricing)
    COST_PER_1K_TOKENS = {
        "grok-beta": 0.002,        # Estimated $2/1K tokens
        "grok-vision-beta": 0.003, # Estimated $3/1K tokens
    };
    
    def __init__( self, api_key: Optional[str] = None, model: str = "grok-beta" ):
        if not api_key:
            api_key = os.getenv( "XAI_API_KEY" );
        
        if not api_key:
            raise AuthenticationError( "XAI_API_KEY environment variable not set" );
        
        super().__init__( api_key, model );
        
        # Initialize HTTP client
        try:
            import httpx;
            self.client = httpx.AsyncClient(
                base_url="https://api.x.ai/v1",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                timeout=60.0
            );
        except ImportError:
            raise ImportError( "httpx library not installed. Run: pip install httpx" );
    
    def _get_cost_per_token( self ) -> float:
        """Get cost per token for the model"""
        return self.COST_PER_1K_TOKENS.get( self.model, 0.002 ) / 1000;  # Convert to per-token
    
    async def _generate_raw( self, prompt: str, parameters: Dict[str, Any] ) -> Tuple[str, Optional[int]]:
        """Generate text using XAI Grok API"""
        try:
            # Prepare request payload (OpenAI-compatible format)
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "max_tokens": parameters.get( "max_tokens", 1024 ),
                "temperature": parameters.get( "temperature", 0.7 ),
                "stream": False
            };
            
            # Add system message if provided
            if "system" in parameters:
                payload["messages"].insert( 0, {
                    "role": "system", 
                    "content": parameters["system"]
                });
            
            # Make API request
            response = await self.client.post( "/chat/completions", json=payload );
            
            # Handle HTTP errors
            if response.status_code == 401:
                raise AuthenticationError( f"Authentication failed: {response.text}" );
            elif response.status_code == 429:
                raise RateLimitError( f"Rate limit exceeded: {response.text}" );
            elif response.status_code >= 400:
                raise Exception( f"HTTP {response.status_code}: {response.text}" );
            
            # Parse response
            response_data = response.json();
            
            # Extract response text
            response_text = "";
            if "choices" in response_data and len( response_data["choices"] ) > 0:
                choice = response_data["choices"][0];
                if "message" in choice and "content" in choice["message"]:
                    response_text = choice["message"]["content"] or "";
            
            # Extract token usage
            tokens_used = None;
            if "usage" in response_data:
                usage = response_data["usage"];
                if "prompt_tokens" in usage and "completion_tokens" in usage:
                    tokens_used = usage["prompt_tokens"] + usage["completion_tokens"];
            
            return response_text, tokens_used;
            
        except Exception as e:
            error_str = str( e ).lower();
            
            # Re-raise known error types
            if isinstance( e, ( AuthenticationError, RateLimitError ) ):
                raise;
            
            # Map other common errors  
            if "invalid api key" in error_str or "authentication" in error_str:
                raise AuthenticationError( f"Authentication failed: {e}" );
            elif "rate limit" in error_str or "429" in error_str:
                raise RateLimitError( f"Rate limit exceeded: {e}" );
            else:
                raise;  # Re-raise original exception
    
    async def __aenter__( self ):
        """Async context manager entry"""
        return self;
    
    async def __aexit__( self, exc_type, exc_val, exc_tb ):
        """Async context manager exit"""
        await self.client.aclose();
    
    @classmethod
    def from_env( cls, model: str = "grok-beta" ) -> "XAIProvider":
        """Create provider from environment variables"""
        return cls( model=model );