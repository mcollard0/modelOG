"""
Google Gemini provider implementation.
Supports Gemini Pro and Gemini Pro Vision models.
"""

import os;
from typing import Dict, Any, Optional, Tuple;

from .base import BaseProvider, GenerationResult, AuthenticationError, RateLimitError;

class GeminiProvider( BaseProvider ):
    """Google Gemini provider"""
    
    # Cost estimates per 1K tokens (as of 2024)
    COST_PER_1K_TOKENS = {
        "gemini-pro": 0.0005,          # $0.50/1K tokens
        "gemini-pro-vision": 0.0025,   # $2.50/1K tokens
        "gemini-1.5-pro": 0.00125,     # $1.25/1K tokens  
        "gemini-1.5-flash": 0.00025,   # $0.25/1K tokens
    };
    
    def __init__( self, api_key: Optional[str] = None, model: str = "gemini-1.5-flash" ):
        if not api_key:
            api_key = os.getenv( "GOOGLE_AI_API_KEY" ) or os.getenv( "GEMINI_API_KEY" );
        
        if not api_key:
            raise AuthenticationError( "GOOGLE_AI_API_KEY or GEMINI_API_KEY environment variable not set" );
        
        super().__init__( api_key, model );
        
        # Initialize Gemini client
        try:
            import google.generativeai as genai;
            genai.configure( api_key=api_key );
            self.genai = genai;
            self.client = genai.GenerativeModel( model_name=model );
        except ImportError:
            raise ImportError( "Google Generative AI library not installed. Run: pip install google-generativeai" );
    
    def _get_cost_per_token( self ) -> float:
        """Get cost per token for the model"""
        return self.COST_PER_1K_TOKENS.get( self.model, 0.0005 ) / 1000;  # Convert to per-token
    
    async def _generate_raw( self, prompt: str, parameters: Dict[str, Any] ) -> Tuple[str, Optional[int]]:
        """Generate text using Google Gemini API"""
        try:
            # Configure generation parameters  
            generation_config = self.genai.GenerationConfig(
                max_output_tokens=parameters.get( "max_tokens", 1024 ),
                temperature=parameters.get( "temperature", 0.7 )
            );
            
            # Add system instruction if provided
            full_prompt = prompt;
            if "system" in parameters:
                full_prompt = f"{parameters['system']}\n\n{prompt}";
            
            # Generate content
            response = await self.client.generate_content_async(
                full_prompt,
                generation_config=generation_config
            );
            
            # Extract response text
            response_text = "";
            if response.text:
                response_text = response.text;
            
            # Extract token usage (Gemini API may not always provide this)
            tokens_used = None;
            if hasattr( response, 'usage_metadata' ) and response.usage_metadata:
                usage = response.usage_metadata;
                if hasattr( usage, 'prompt_token_count' ) and hasattr( usage, 'candidates_token_count' ):
                    tokens_used = usage.prompt_token_count + usage.candidates_token_count;
            
            return response_text, tokens_used;
            
        except Exception as e:
            error_str = str( e ).lower();
            
            # Map common errors
            if "api key" in error_str or "authentication" in error_str or "permission" in error_str:
                raise AuthenticationError( f"Authentication failed: {e}" );
            elif "quota" in error_str or "rate limit" in error_str or "429" in error_str:
                raise RateLimitError( f"Rate limit exceeded: {e}" );
            else:
                raise;  # Re-raise original exception
    
    @classmethod
    def from_env( cls, model: str = "gemini-1.5-flash" ) -> "GeminiProvider":
        """Create provider from environment variables"""
        return cls( model=model );