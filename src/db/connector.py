"""
Database connector with pluggable backends.
Supports SQLite (default), MongoDB, and Databricks based on environment variables.
"""

import os;
import asyncio;
from typing import AsyncGenerator, Optional;
from enum import Enum;

from sqlmodel import SQLModel, create_engine, Session;
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine;
from sqlalchemy.orm import sessionmaker;

class DatabaseBackend( Enum ):
    SQLITE = "sqlite";
    MONGODB = "mongodb";  
    DATABRICKS = "databricks";

class DatabaseConnector:
    """Pluggable database connector factory"""
    
    def __init__( self ):
        self.backend = self._detect_backend();
        self.engine = None;
        self.async_engine = None;
        self.session_factory = None;
        self.async_session_factory = None;
        
    def _detect_backend( self ) -> DatabaseBackend:
        """Auto-detect backend from environment variables"""
        # Check for explicit backend setting
        backend_env = os.getenv( "DB_BACKEND", "sqlite" ).lower();
        
        if backend_env == "mongodb" or os.getenv( "MONGODB_URI" ) or os.getenv( "MONGO_DB_URI" ):
            return DatabaseBackend.MONGODB;
        elif backend_env == "databricks" or os.getenv( "DATABRICKS_SERVER_HOSTNAME" ) or os.getenv( "DATABRICKS_URI" ):
            return DatabaseBackend.DATABRICKS;
        else:
            return DatabaseBackend.SQLITE;
    
    def _get_sqlite_url( self ) -> str:
        """Get SQLite database URL"""
        db_path = os.getenv( "SQLITE_DB_PATH", "modelog.db" );
        return f"sqlite:///{db_path}";
    
    def _get_async_sqlite_url( self ) -> str:
        """Get async SQLite database URL"""
        db_path = os.getenv( "SQLITE_DB_PATH", "modelog.db" );
        return f"sqlite+aiosqlite:///{db_path}";
    
    def _get_databricks_url( self ) -> str:
        """Get Databricks connection URL"""
        hostname = os.getenv( "DATABRICKS_SERVER_HOSTNAME" );
        http_path = os.getenv( "DATABRICKS_HTTP_PATH" );
        token = os.getenv( "DATABRICKS_TOKEN" );
        
        if not all( [hostname, http_path, token] ):
            raise ValueError( "Missing Databricks credentials: DATABRICKS_SERVER_HOSTNAME, DATABRICKS_HTTP_PATH, DATABRICKS_TOKEN" );
        
        return f"databricks://token:{token}@{hostname}?http_path={http_path}";
    
    def _get_mongodb_url( self ) -> str:
        """Get MongoDB connection URL"""
        return os.getenv( "MONGODB_URI" ) or os.getenv( "MONGO_DB_URI" ) or "mongodb://localhost:27017/modelog";
    
    def initialize( self ) -> None:
        """Initialize database connections"""
        print( f"Initializing {self.backend.value} database backend..." );
        
        if self.backend == DatabaseBackend.SQLITE:
            # Sync engine for migrations
            self.engine = create_engine( 
                self._get_sqlite_url(),
                echo=os.getenv( "SQL_DEBUG", "false" ).lower() == "true",
                connect_args={"check_same_thread": False}
            );
            
            # Async engine for FastAPI
            self.async_engine = create_async_engine(
                self._get_async_sqlite_url(),
                echo=os.getenv( "SQL_DEBUG", "false" ).lower() == "true"
            );
            
            self.session_factory = sessionmaker( bind=self.engine );
            self.async_session_factory = sessionmaker( 
                bind=self.async_engine, 
                class_=AsyncSession,
                expire_on_commit=False
            );
            
        elif self.backend == DatabaseBackend.DATABRICKS:
            # Databricks only supports sync connections currently
            self.engine = create_engine( 
                self._get_databricks_url(),
                echo=os.getenv( "SQL_DEBUG", "false" ).lower() == "true"
            );
            self.session_factory = sessionmaker( bind=self.engine );
            
        elif self.backend == DatabaseBackend.MONGODB:
            # MongoDB handling will be implemented separately
            # as it doesn't use SQLAlchemy/SQLModel
            print( "MongoDB backend detected - using Motor driver" );
            pass;
    
    def create_tables( self ) -> None:
        """Create all tables (SQLite/Databricks only)"""
        if self.backend in [DatabaseBackend.SQLITE, DatabaseBackend.DATABRICKS]:
            if not self.engine:
                self.initialize();
            SQLModel.metadata.create_all( self.engine );
            print( f"Tables created successfully in {self.backend.value}" );
    
    def get_session( self ) -> Session:
        """Get synchronous database session"""
        if not self.session_factory:
            self.initialize();
        return self.session_factory();
    
    async def get_async_session( self ) -> AsyncGenerator[AsyncSession, None]:
        """Get asynchronous database session"""
        if not self.async_session_factory:
            self.initialize();
        
        async with self.async_session_factory() as session:
            yield session;
    
    def get_mongodb_client( self ):
        """Get MongoDB client (requires motor import)"""
        if self.backend != DatabaseBackend.MONGODB:
            raise ValueError( "MongoDB client only available for MongoDB backend" );
        
        try:
            from motor.motor_asyncio import AsyncIOMotorClient;
            return AsyncIOMotorClient( self._get_mongodb_url() );
        except ImportError:
            raise ImportError( "Motor driver not installed. Run: pip install motor" );

# Global connector instance
db_connector = DatabaseConnector();

# Convenience functions
def get_session() -> Session:
    """Get synchronous database session"""
    return db_connector.get_session();

async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """Get asynchronous database session"""  
    async for session in db_connector.get_async_session():
        yield session;

def init_database() -> None:
    """Initialize database and create tables"""
    db_connector.initialize();
    db_connector.create_tables();

if __name__ == "__main__":
    # Test database connectivity
    print( f"Detected backend: {db_connector.backend.value}" );
    init_database();
    
    # Test sync session
    with get_session() as session:
        print( "✅ Sync session working" );
    
    # Test async session  
    async def test_async():
        async for session in get_async_session():
            print( "✅ Async session working" );
            break;
    
    asyncio.run( test_async() );