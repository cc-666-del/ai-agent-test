"""
Memory System - Dual-layer: Short-term (Redis) for session context, 
Long-term (Vector DB) for persistent knowledge.
"""
import json
import logging
import uuid
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta

import redis.asyncio as redis
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)


@dataclass
class MemoryConfig:
    """Configuration for memory system."""
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    pinecone_api_key: Optional[str] = None
    pinecone_environment: str = "us-west1-gcp"
    pinecone_index_name: str = "agent-memory"
    short_term_ttl: int = 3600  # 1 hour
    consolidation_threshold: float = 0.7  # Similarity threshold for LTM


class MemoryManager:
    """
    Manages both short-term and long-term memory for the agent.
    
    Attributes:
        config: Memory configuration
        redis_client: Redis client for short-term memory
        pinecone_client: Pinecone client for long-term memory
        index: Pinecone index for vector storage
    """
    
    def __init__(self, config: Optional[MemoryConfig] = None):
        self.config = config or MemoryConfig()
        self.redis_client: Optional[redis.Redis] = None
        self.pinecone_client: Optional[Pinecone] = None
        self.index = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize memory connections."""
        logger.info("Initializing Memory Manager")
        
        # Initialize Redis for short-term memory
        self.redis_client = redis.Redis(
            host=self.config.redis_host,
            port=self.config.redis_port,
            db=self.config.redis_db,
            password=self.config.redis_password,
            decode_responses=True
        )
        
        # Test Redis connection
        await self.redis_client.ping()
        logger.info("Redis connection established")
        
        # Initialize Pinecone for long-term memory (if API key provided)
        if self.config.pinecone_api_key:
            self.pinecone_client = Pinecone(api_key=self.config.pinecone_api_key)
            
            # Check if index exists, create if not
            existing_indexes = [index.name for index in self.pinecone_client.list_indexes()]
            if self.config.pinecone_index_name not in existing_indexes:
                self.pinecone_client.create_index(
                    name=self.config.pinecone_index_name,
                    dimension=1536,  # OpenAI embedding dimension
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                logger.info(f"Created Pinecone index: {self.config.pinecone_index_name}")
            
            self.index = self.pinecone_client.Index(self.config.pinecone_index_name)
            logger.info("Pinecone connection established")
        else:
            logger.warning("Pinecone API key not provided, long-term memory disabled")
        
        self._initialized = True
        logger.info("Memory Manager initialized")
    
    async def store_short_term(
        self, 
        session_id: str, 
        key: str, 
        value: Any,
        ttl: Optional[int] = None
    ) -> None:
        """
        Store data in short-term memory (Redis).
        
        Args:
            session_id: Unique session identifier
            key: Memory key
            value: Value to store (will be JSON serialized)
            ttl: Time to live in seconds (uses config default if not provided)
        """
        if not self._initialized:
            await self.initialize()
        
        full_key = f"session:{session_id}:{key}"
        serialized_value = json.dumps(value, default=str)
        ttl = ttl or self.config.short_term_ttl
        
        await self.redis_client.setex(full_key, ttl, serialized_value)
        logger.debug(f"Stored in STM: {full_key}")
    
    async def retrieve_short_term(
        self, 
        session_id: str, 
        key: str
    ) -> Optional[Any]:
        """
        Retrieve data from short-term memory.
        
        Args:
            session_id: Unique session identifier
            key: Memory key
            
        Returns:
            Deserialized value or None if not found
        """
        if not self._initialized:
            await self.initialize()
        
        full_key = f"session:{session_id}:{key}"
        serialized_value = await self.redis_client.get(full_key)
        
        if serialized_value is None:
            return None
        
        try:
            return json.loads(serialized_value)
        except json.JSONDecodeError:
            logger.warning(f"Failed to deserialize STM value for key: {full_key}")
            return serialized_value  # Return raw string if not JSON
    
    async def get_session_context(self, session_id: str) -> Dict[str, Any]:
        """
        Get all context for a session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            Dictionary containing all session context
        """
        if not self._initialized:
            await self.initialize()
        
        # Get all keys for this session
        pattern = f"session:{session_id}:*"
        keys = []
        async for key in self.redis_client.scan_iter(match=pattern):
            keys.append(key)
        
        context = {}
        for key in keys:
            # Extract the actual key name (remove session prefix)
            key_parts = key.split(":")
            if len(key_parts) >= 3:
                actual_key = ":".join(key_parts[2:])  # Everything after session:{session_id}:
                value = await self.retrieve_short_term(session_id, actual_key)
                if value is not None:
                    context[actual_key] = value
        
        return context
    
    async def store_long_term(
        self, 
        session_id: str, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Store data in long-term memory (vector database).
        
        Args:
            session_id: Session identifier
            content: Text content to store
            metadata: Additional metadata to store with the vector
        """
        if not self._initialized or not self.index:
            logger.warning("Long-term memory not available")
            return
        
        # In a real implementation, we would generate embeddings here
        # For now, we'll store with a placeholder vector
        # TODO: Integrate with OpenAI embeddings or similar
        
        vector_id = f"{session_id}:{uuid.uuid4()}"
        # Placeholder vector - in reality, this would be an embedding
        placeholder_vector = [0.1] * 1536  # OpenAI embedding dimension
        
        metadata = metadata or {}
        metadata.update({
            "session_id": session_id,
            "timestamp": datetime.utcnow().isoformat(),
            "content": content[:500]  # Store first 500 chars in metadata
        })
        
        self.index.upsert(
            vectors=[(vector_id, placeholder_vector, metadata)]
        )
        logger.debug(f"Stored in LTM: {vector_id}")
    
    async def consolidate_to_long_term(
        self, 
        session_id: str, 
        content: Any
    ) -> None:
        """
        Consolidate important information from short-term to long-term memory.
        
        Args:
            session_id: Session identifier
            content: Content to potentially consolidate
        """
        if not self._initialized or not self.index:
            return
        
        # Simple consolidation strategy: store if content is substantial
        content_str = str(content)
        if len(content_str) > 50:  # Arbitrary threshold
            metadata = {
                "consolidated": True,
                "source": "short_term"
            }
            await self.store_long_term(session_id, content_str, metadata)
    
    async def get_all_session_results(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Get all results stored for a session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            List of result dictionaries
        """
        if not self._initialized:
            await self.initialize()
        
        results = []
        pattern = f"session:{session_id}:result_*"
        
        async for key in self.redis_client.scan_iter(match=pattern):
            # Extract index from key (session:{session_id}:result_{index})
            key_parts = key.split(":")
            if len(key_parts) >= 4:
                try:
                    index = int(key_parts[3])
                    value = await self.retrieve_short_term(session_id, f"result_{index}")
                    if value is not None:
                        results.append(value)
                except (ValueError, IndexError):
                    pass  # Skip malformed keys
        
        # Sort by index to maintain order
        results.sort(key=lambda x: x.get("index", 0) if isinstance(x, dict) else 0)
        return results
    
    async def archive_session(self, session_id: str) -> None:
        """
        Archive or clean up a session's short-term memory.
        
        Args:
            session_id: Session identifier to archive
        """
        if not self._initialized:
            await self.initialize()
        
        # Delete all keys for this session
        pattern = f"session:{session_id}:*"
        keys_to_delete = []
        async for key in self.redis_client.scan_iter(match=pattern):
            keys_to_delete.append(key)
        
        if keys_to_delete:
            await self.redis_client.delete(*keys_to_delete)
            logger.info(f"Archived session {session_id} (deleted {len(keys_to_delete)} keys)")
    
    async def close(self) -> None:
        """Close memory connections."""
        if self.redis_client:
            await self.redis_client.close()
        logger.info("Memory Manager connections closed")


# Factory function
def create_memory_manager(**kwargs) -> MemoryManager:
    """Create a configured Memory Manager instance."""
    return MemoryManager(**kwargs)