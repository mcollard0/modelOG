#!/usr/bin/env python3
"""
Test script for database setup and model creation.
Validates that our database layer works correctly.
"""

import os;
import sys;
sys.path.insert( 0, "src" );

from src.db import init_database, get_session;
from src.db.models import Prompt, Function, Mapping, DataSource;

def test_database_setup():
    """Test basic database operations"""
    print( "🚀 Testing database setup..." );
    
    # Initialize database
    init_database();
    print( "✅ Database initialized" );
    
    # Test creating sample data
    with get_session() as session:
        # Create a function
        test_function = Function(
            name="start_index",
            signature='<tool_description><tool_name>start_index</tool_name><description>Begin indexing files on disk</description><parameters><parameter><name>inputDirectory</name><type>string</type><description>The directory to search</description></parameter></parameters></tool_description>',
            documentation="Index files in a directory for search",
            category="indexing"
        );
        session.add( test_function );
        session.commit();
        session.refresh( test_function );
        print( f"✅ Created function: {test_function.name} (ID: {test_function.id})" );
        
        # Create a prompt
        test_prompt = Prompt(
            text="I want to search for studies on pacs",
            source=DataSource.USER,
            meta_data={"test": True}
        );
        session.add( test_prompt );
        session.commit();
        session.refresh( test_prompt );
        print( f"✅ Created prompt: '{test_prompt.text[:50]}...' (ID: {test_prompt.id})" );
        
        # Create a mapping
        test_mapping = Mapping(
            prompt_id=test_prompt.id,
            function_id=test_function.id,
            arguments_json={"inputDirectory": "/medical/studies", "fileMask": "*.dcm"},
            confidence=0.95,
            validated=True
        );
        session.add( test_mapping );
        session.commit();
        session.refresh( test_mapping );
        print( f"✅ Created mapping: Prompt {test_mapping.prompt_id} -> Function {test_mapping.function_id}" );
        
        # Test relationships
        mapping_with_relations = session.get( Mapping, test_mapping.id );
        print( f"✅ Relationship test: '{mapping_with_relations.prompt.text}' -> {mapping_with_relations.function.name}" );
        
        print( "🎉 All database tests passed!" );

if __name__ == "__main__":
    # Clean up any existing test database
    if os.path.exists( "modelog.db" ):
        os.remove( "modelog.db" );
        print( "🧹 Cleaned up existing test database" );
    
    test_database_setup();