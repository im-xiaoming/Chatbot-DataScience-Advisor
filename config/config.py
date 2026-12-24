from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import AliasChoices, Field

class Base(BaseSettings):
    
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
        frozen=True
    )
    
class RecursiveCharacterTextSplitterConfig(Base):
    chunk_size: int = Field(default=1500)
    chunk_overlap: int = Field(default=200)
    
    
class EmbeddingsConfig(Base):
    model_name: str = Field(default='embeddinggemma-2:latest')
    model_provider: str = Field(default='ollama')


class LLMConfig(Base):
    model_name: str = Field(default='qwen3.5:4b', validation_alias=AliasChoices('LLM_MODEL', 'model_name'))
    model_provider: str = Field(default='ollama')    
    
class QdrantConfig(Base):
    host: str = Field(default='localhost')
    
    
class RAGConfig(Base):
    rerank: bool = Field(default=False)
    num_ctx: int = Field(default=8192) # window context
    top_k: int = Field(default=8)


class CrossEncoderConfig(Base):
    model_name: str = Field(default='BAAI/bge-reranker-v2-m3')
    
    
class QdrantDatabaseConfig(Base):
    DATABASE_URL: str
    POSTGRES_DB: str
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str


class AppDatabaseConfig(Base):
    """Users, conversations and profiles (api/auth.py, agent/memory/store.py); data/app.db is SQLite."""
    DATABASE_URL: str = Field(default='data/app.db')
    
    
DEFAULT_MIN_DENSE_SCORE = 0.70
