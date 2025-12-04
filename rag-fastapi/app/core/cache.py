"""
Multi-Tier Caching System
Migrated from multilingual_rag.ipynb
"""
import time
import pickle
from typing import Any, Optional, Dict
from collections import OrderedDict
from dataclasses import dataclass
import redis

from app.core.logging_config import cache_logger


@dataclass
class CacheEntry:
    """Entry in L1 cache with TTL and access tracking."""
    value: Any
    created_at: float
    last_accessed: float
    access_count: int
    ttl: Optional[int]

    def is_expired(self) -> bool:
        """Check if cache entry has expired."""
        if self.ttl is None:
            return False
        return time.time() - self.created_at > self.ttl


@dataclass
class CacheConfig:
    """Configuration for multi-tier caching system."""
    # L1 (In-Memory)
    l1_enabled: bool = True
    l1_max_size: int = 1000
    l1_ttl_seconds: int = 3600  # 1 hour
    l1_eviction_policy: str = "lru"

    # L2 (Redis)
    l2_enabled: bool = True
    l2_host: str = "localhost"
    l2_port: int = 6379
    l2_db: int = 0
    l2_max_size: int = 10000
    l2_ttl_seconds: int = 86400  # 24 hours
    l2_key_prefix: str = "rag:"


class L1Cache:
    """Fast in-memory LRU cache with TTL support."""

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600, eviction_policy: str = "lru"):
        self.max_size = max_size
        self.default_ttl = ttl_seconds
        self.eviction_policy = eviction_policy
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._size = 0
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        if key not in self._cache:
            self._stats["misses"] += 1
            return None

        entry = self._cache[key]

        # Check expiration
        if entry.is_expired():
            del self._cache[key]
            self._size -= 1
            self._stats["misses"] += 1
            return None

        # Update access tracking
        entry.last_accessed = time.time()
        entry.access_count += 1

        # Move to end for LRU
        if self.eviction_policy == "lru":
            self._cache.move_to_end(key)

        self._stats["hits"] += 1
        return entry.value

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache."""
        # Check capacity and evict if needed
        if key not in self._cache and self._size >= self.max_size:
            self._evict()

        # Add/update entry
        entry = CacheEntry(
            value=value,
            created_at=time.time(),
            last_accessed=time.time(),
            access_count=0,
            ttl=ttl if ttl is not None else self.default_ttl
        )

        if key not in self._cache:
            self._size += 1

        self._cache[key] = entry
        return True

    def _evict(self):
        """Evict entry based on policy."""
        if self._cache:
            self._cache.popitem(last=False)  # Remove first (least recently used)
            self._size -= 1
            self._stats["evictions"] += 1

    def clear(self):
        """Clear all cache entries."""
        self._cache.clear()
        self._size = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self._stats["hits"] + self._stats["misses"]
        return {
            **self._stats,
            "size": self._size,
            "max_size": self.max_size,
            "hit_rate": self._stats["hits"] / total if total > 0 else 0
        }


class L2Cache:
    """Persistent Redis cache with pickle serialization."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        ttl_seconds: int = 86400,
        key_prefix: str = "rag:"
    ):
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix
        self._stats = {"hits": 0, "misses": 0, "errors": 0}

        try:
            self.client = redis.Redis(
                host=host,
                port=port,
                db=db,
                decode_responses=False,
                socket_connect_timeout=5
            )
            self.client.ping()
            self.connected = True
            cache_logger.info(f"Redis connected at {host}:{port}")
        except Exception as e:
            cache_logger.warning(f"Redis connection failed: {e}. L2 cache will be disabled.")
            self.client = None
            self.connected = False

    def get(self, key: str) -> Optional[Any]:
        """Get value from Redis cache."""
        if not self.connected:
            return None

        try:
            redis_key = f"{self.key_prefix}{key}"
            data = self.client.get(redis_key)
            if data is None:
                self._stats["misses"] += 1
                return None
            self._stats["hits"] += 1
            return pickle.loads(data)
        except Exception as e:
            self._stats["errors"] += 1
            cache_logger.error(f"Redis get error: {e}")
            return None

    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """Set value in Redis cache."""
        if not self.connected:
            return

        try:
            redis_key = f"{self.key_prefix}{key}"
            data = pickle.dumps(value)
            expiry = ttl if ttl is not None else self.ttl_seconds
            self.client.setex(redis_key, expiry, data)
        except Exception as e:
            self._stats["errors"] += 1
            cache_logger.error(f"Redis set error: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get Redis cache statistics."""
        if not self.connected:
            return {"connected": False}

        try:
            info = self.client.info()
            pattern = f"{self.key_prefix}*"
            key_count = len(self.client.keys(pattern))

            total = self._stats["hits"] + self._stats["misses"]
            return {
                **self._stats,
                "connected": True,
                "key_count": key_count,
                "used_memory": info.get("used_memory_human"),
                "hit_rate": self._stats["hits"] / total if total > 0 else 0
            }
        except Exception as e:
            return {"connected": False, "error": str(e)}


class CacheManager:
    """Unified cache manager for L1 (memory) and L2 (Redis) tiers."""

    def __init__(self, config: CacheConfig):
        self.config = config

        # Initialize L1 (in-memory)
        if config.l1_enabled:
            self.l1_cache = L1Cache(
                max_size=config.l1_max_size,
                ttl_seconds=config.l1_ttl_seconds,
                eviction_policy=config.l1_eviction_policy
            )
        else:
            self.l1_cache = None

        # Initialize L2 (Redis)
        if config.l2_enabled:
            self.l2_cache = L2Cache(
                host=config.l2_host,
                port=config.l2_port,
                db=config.l2_db,
                ttl_seconds=config.l2_ttl_seconds,
                key_prefix=config.l2_key_prefix
            )
        else:
            self.l2_cache = None

        self.metrics = {"l1_hits": 0, "l1_misses": 0, "l2_hits": 0, "l2_misses": 0}

    def get(self, key: str, category: str = "default") -> Optional[Any]:
        """Get value from cache (tries L1, then L2)."""
        full_key = f"{category}:{key}"

        # Try L1 first (~1ms)
        if self.l1_cache:
            value = self.l1_cache.get(full_key)
            if value is not None:
                self.metrics["l1_hits"] += 1
                return value
            self.metrics["l1_misses"] += 1

        # Try L2 (~10ms)
        if self.l2_cache:
            value = self.l2_cache.get(full_key)
            if value is not None:
                self.metrics["l2_hits"] += 1
                # Promote to L1
                if self.l1_cache:
                    self.l1_cache.set(full_key, value)
                return value
            self.metrics["l2_misses"] += 1

        return None

    def set(self, key: str, value: Any, category: str = "default", ttl: Optional[int] = None):
        """Set value in both cache tiers."""
        full_key = f"{category}:{key}"

        if self.l1_cache:
            self.l1_cache.set(full_key, value, ttl=ttl)
        if self.l2_cache:
            self.l2_cache.set(full_key, value, ttl=ttl)

    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics."""
        total_requests = sum(self.metrics.values())
        overall_hits = self.metrics["l1_hits"] + self.metrics["l2_hits"]

        return {
            "metrics": self.metrics,
            "overall_hit_rate": overall_hits / total_requests if total_requests > 0 else 0,
            "l1": self.l1_cache.get_stats() if self.l1_cache else None,
            "l2": self.l2_cache.get_stats() if self.l2_cache else None
        }
