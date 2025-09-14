"""
Base provider interface for AI services.
Implements common functionality: retry logic, cost tracking, and standardized responses.
"""

import time;
import asyncio;
from abc import ABC, abstractmethod;
from typing import Dict, Any, Optional, Tuple;
from dataclasses import dataclass;
import logging;

@dataclass
class GenerationResult:
    """Standardized result from AI generation"""
    text: str;
    tokens_used: Optional[int] = None;
    cost_usd: Optional[float] = None;
    latency_ms: int = 0;
    model: str = "";
    provider: str = "";
    error_message: Optional[str] = None;

class BaseProvider( ABC ):
    """Base class for AI providers with common functionality"""
    
    def __init__( self, api_key: str, model: str ):
        self.api_key = api_key;
        self.model = model;
        self.logger = logging.getLogger( f"{self.__class__.__name__}" );
        
        # Retry configuration
        self.max_retries = 3;
        self.base_delay = 1.0;  # Base delay for exponential backoff
        self.max_delay = 60.0;  # Maximum delay between retries
        
        # Cost tracking (tokens per dollar for estimation)
        self.cost_per_token = self._get_cost_per_token();
    
    @abstractmethod
    def _get_cost_per_token( self ) -> float:
        """Return estimated cost per token in USD"""
        pass;
    
    @abstractmethod
    async def _generate_raw( self, prompt: str, parameters: Dict[str, Any] ) -> Tuple[str, Optional[int]]:
        """
        Raw generation method to be implemented by each provider.
        Returns: (response_text, tokens_used)
        """
        pass;
    
    def _calculate_delay( self, attempt: int ) -> float:
        """Calculate exponential backoff delay"""
        delay = self.base_delay * ( 2 ** attempt );
        return min( delay, self.max_delay );
    
    def _estimate_cost( self, tokens_used: Optional[int] ) -> Optional[float]:
        """Estimate cost based on token usage"""
        if tokens_used is None:
            return None;
        return tokens_used * self.cost_per_token;
    
    async def generate( self, prompt: str, **parameters ) -> GenerationResult:
        """
        Generate text with retry logic and standardized response.
        
        Args:
            prompt: Input text prompt
            **parameters: Model-specific parameters (temperature, max_tokens, etc.)
            
        Returns:
            GenerationResult with text, metrics, and error info
        """
        start_time = time.time();
        last_error = None;
        
        # Default parameters
        default_params = {
            "temperature": 0.7,
            "max_tokens": 1024
        };
        default_params.update( parameters );
        
        for attempt in range( self.max_retries ):
            try:
                self.logger.debug( f"Generation attempt {attempt + 1}/{self.max_retries}" );
                
                # Call provider-specific implementation
                response_text, tokens_used = await self._generate_raw( prompt, default_params );
                
                # Calculate metrics
                latency_ms = int( ( time.time() - start_time ) * 1000 );
                cost_usd = self._estimate_cost( tokens_used );
                
                result = GenerationResult(
                    text=response_text,
                    tokens_used=tokens_used,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    model=self.model,
                    provider=self.__class__.__name__.lower().replace( "provider", "" )
                );
                
                self.logger.info( f"✅ Generation successful: {tokens_used} tokens, {latency_ms}ms, ${cost_usd:.4f}" );
                return result;
                
            except Exception as e:
                last_error = e;
                self.logger.warning( f"❌ Attempt {attempt + 1} failed: {str( e )}" );
                
                if attempt < self.max_retries - 1:
                    delay = self._calculate_delay( attempt );
                    self.logger.info( f"⏱️ Retrying in {delay:.1f}s..." );
                    await asyncio.sleep( delay );
                else:
                    self.logger.error( f"💥 All {self.max_retries} attempts failed" );
        
        # Return error result
        latency_ms = int( ( time.time() - start_time ) * 1000 );
        return GenerationResult(
            text="",
            latency_ms=latency_ms,
            model=self.model,
            provider=self.__class__.__name__.lower().replace( "provider", "" ),
            error_message=str( last_error )
        );

class ProviderError( Exception ):
    """Base exception for provider errors"""
    pass;

class AuthenticationError( ProviderError ):
    """Authentication/API key error"""
    pass;

class RateLimitError( ProviderError ):
    """Rate limit exceeded"""
    pass;

class InvalidRequestError( ProviderError ):
    """Invalid request parameters"""
    pass;