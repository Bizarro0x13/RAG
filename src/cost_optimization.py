"""
Cost Optimization Patterns
Reducing LLM costs in production
"""

import hashlib
import json
import math
from typing import Optional, Callable
from functools import lru_cache
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# === Model Routing ===

# === Token Budgeting ===

class TokenBudget:
    """Track and limit token usage."""

    def __init__(self, max_tokens_per_request: int = 4000):
        self.max_per_request = max_tokens_per_request
        self.usage = {"total_input": 0, "total_output": 0, "requests": 0}

    def estimate_tokens(self, text: str) -> int:
        """Rouh token estimation (actual would use tiktoken)"""
        return int(len(text.split()) * 1.3)

    def check_budget(self, text: str) -> tuple[bool, int]:
        """Check if request is within budget."""
        tokens = self.estimate_tokens(text)
        return tokens <= self.max_per_request, tokens

    def record_usage(self, input_tokens: int, output_tokens: int):
        """Record token usage."""
        self.usage["total_input"] += input_tokens
        self.usage["total_output"] += output_tokens
        self.usage["requests"] += 1

    def get_stats(self) -> dict:
        return {
            **self.usage,
            "total_tokens": self.usage["total_input"] + self.usage["total_output"],
            "avg_per_request": (
                (self.usage["total_input"] + self.usage["total_output"])
                / max(self.usage["requests"], 1)
            ),
        }

class BudgetLLM:
    """LLM with token budgeting."""

    def __init__(self, max_tokens: int = 4000):
        self.llm = ChatAnthropic(model_name="claude-haiku-5-5", reasoning_effort="medium")
        self.budget = TokenBudget(max_tokens_per_request=max_tokens)

    @traceable(name = "budgeted_invoke")
    def invoke(self, query: str) -> str:
        # check budget
        within_budget, tokens = self.budget.check_budget(query)

        if not within_budget:
            raise ValueError(
                f"Quer exceeds token budget: {tokens} > {self.budget.max_per_request}"
            )

        # Execute
        response = self.llm.invoke(query)
        result = response.content

        # Record usage
        output_tokens = self.budget.estimate_tokens(result)
        self.budget.record_usage(tokens, output_tokens)

        return result

    def get_stats(self) -> dict:
        return self.budget.get_stats()
        

def demo_token_budgeting():
        """Demonstrate token budgeting."""

        llm = BudgetLLM(max_tokens=100)

        queries = [
            "What is AI?", # within budget
            "Explain " + "very " * 100 + "complex topic",  # Over budget
        ]

        print("\nToken Budgeting Demo:\n")

        for query in queries:
            try:
                result = llm.invoke(query)
                print(f"✅ {query[:40]}... -> {result[:30]}...")
            except ValueError as e:
                print(f"❌ {query[:40]}... -> {e}")

        print(f"\nUsage: {llm.get_stats()}")


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity: 1.0 = same direction, 0.0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


class SemanticCache:
    """Cache responses with semantic similarity matching.

    Flow:
      1. Exact match on the normalized text (cheap, no embedding call).
      2. Otherwise embed the query and compare it with every cached query.
         Return the best cached response only if similarity >= threshold.
    """

    def __init__(self, similarity_threshold: float = 0.9):
        self.cache = {}  # hash -> {"query", "response", "embedding"}
        self.threshold = similarity_threshold
        self.embedder = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
        self.last_similarity = None  # score of the last semantic hit, for inspection

    def _hash_query(self, query: str) -> str:
        """Create hash of normalized query."""
        normalized = query.lower().strip()
        return hashlib.md5(normalized.encode()).hexdigest()

    def get(self, query: str) -> Optional[str]:
        """Get cached response if an identical or similar query exists."""
        self.last_similarity = None
        query_hash = self._hash_query(query)

        # 1. Exact match (after lowercase/strip)
        if query_hash in self.cache:
            self.last_similarity = 1.0
            return self.cache[query_hash]["response"]

        if not self.cache:
            return None

        # 2. Semantic match: compare the query embedding with every cached embedding
        query_vec = self.embedder.embed_query(query)
        best_score, best_entry = max(
            ((_cosine(query_vec, e["embedding"]), e) for e in self.cache.values()),
            key=lambda pair: pair[0],
        )

        if best_score >= self.threshold:
            self.last_similarity = best_score
            return best_entry["response"]

        return None

    def set(self, query: str, response: str):
        """Cache a response together with the query's embedding."""
        query_hash = self._hash_query(query)
        self.cache[query_hash] = {
            "query": query,
            "response": response,
            "embedding": self.embedder.embed_query(query),
        }

    def stats(self) -> dict:
        return {"cached_queries": len(self.cache), "threshold": self.threshold}


class CachedLLM:
    """LLM wrapper with caching."""

    def __init__(self):
        self.llm = ChatAnthropic(model="claude-haiku-5-5", reasoning_effort="medium")
        self.cache = SemanticCache()
        self.cache_hits = 0
        self.cache_misses = 0

    @traceable(name="cached_invoke")
    def invoke(self, query: str) -> tuple[str, bool]:
        """
        Invoke with caching.
        Returns: (response, from_cache)
        """
        # Check Cache
        cached = self.cache.get(query)

        if cached:
            self.cache_hits += 1 
            return cached, True

        # Call LLM
        self.cache_misses += 1
        response = self.llm.invoke(query)
        result = response.content

        # Cache result
        self.cache.set(query, result)

        return result, False

    def get_stats(self) -> dict:
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": f"{hit_rate:.1%}",
        }

def demo_caching():
    """Demonstrate caching."""

    llm = CachedLLM()

    queries = [
        "What is Python?",
        "What is JavaScript?",
        "What do mean by Python?",  # Cache hit
        "What is python?",  # Cache hit (normalized)
        "What is Rust?",
    ]

    print("\nCaching Demo:\n")

    for query in queries:
        result, from_cache = llm.invoke(query)
        source = "CACHE" if from_cache else "LLM"
        print(f"[{source}] {query} -> {result[:30]}...")

    print(f"\nStats: {llm.get_stats()}")


if __name__ == "__main__":
    # demo_token_budgeting()
    demo_caching()