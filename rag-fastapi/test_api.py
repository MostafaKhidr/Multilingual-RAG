#!/usr/bin/env python3
"""
Interactive API Test Script for RAG FastAPI
Run with: python test_api.py
"""
import requests
import json
import sys
from typing import Optional

BASE_URL = "http://localhost:8000"


def print_separator():
    print("=" * 60)


def print_json(data: dict):
    """Pretty print JSON response."""
    print(json.dumps(data, indent=2, ensure_ascii=False))


def test_health():
    """Test the health endpoint."""
    print("\n🏥 Testing /health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        data = response.json()
        print(f"Status: {data.get('status', 'unknown')}")
        print("\nComponents:")
        for name, info in data.get("components", {}).items():
            status = info.get("status", "unknown")
            emoji = "✓" if status == "healthy" else "⚠" if status == "degraded" else "✗"
            print(f"  {emoji} {name}: {info.get('message', '')}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_question(question: str, session_id: Optional[str] = None, enable_tts: bool = False):
    """Test the /ask-question endpoint."""
    print(f"\n❓ Question: {question}")
    print("-" * 40)
    
    payload = {
        "question": question,
        "enable_tts": enable_tts
    }
    if session_id:
        payload["session_id"] = session_id
    
    try:
        response = requests.post(
            f"{BASE_URL}/ask-question",
            json=payload,
            timeout=60
        )
        data = response.json()
        
        # Print answer
        print(f"\n💬 Answer:\n{data.get('answer', 'No answer')}")
        
        # Print performance
        perf = data.get("performance", {})
        print(f"\n⏱️ Performance:")
        print(f"   Total: {perf.get('total_latency_ms', 0):.0f}ms")
        if perf.get('retrieval_latency_ms'):
            print(f"   Retrieval: {perf.get('retrieval_latency_ms', 0):.0f}ms")
        if perf.get('generation_latency_ms'):
            print(f"   Generation: {perf.get('generation_latency_ms', 0):.0f}ms")
        
        # Print cache info
        cache_hit = data.get("cache_hit", False)
        cache_emoji = "🎯" if cache_hit else "💨"
        print(f"\n{cache_emoji} Cache: {'HIT' if cache_hit else 'MISS'} ({data.get('cache_level', 'none')})")
        
        # Print sources count
        sources = data.get("sources", [])
        print(f"\n📚 Sources: {len(sources)} documents")
        
        return data.get("session_id")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def test_evaluate():
    """Test the /evaluate endpoint."""
    print("\n📊 Testing /evaluate endpoint...")
    try:
        response = requests.post(
            f"{BASE_URL}/evaluate",
            json={"period": "all_time"}
        )
        data = response.json()
        
        print(f"\nTotal Queries: {data.get('queries_evaluated', 0)}")
        
        quality = data.get("quality_metrics", {})
        if quality:
            print(f"\nQuality Metrics:")
            print(f"  Avg Confidence: {quality.get('avg_confidence', 0):.2f}")
            print(f"  Avg Quality: {quality.get('avg_quality_score', 0):.2f}")
            print(f"  Validation Pass Rate: {quality.get('validation_pass_rate', 0):.1%}")
        
        retrieval = data.get("retrieval_metrics", {})
        if retrieval:
            print(f"\nRetrieval Metrics:")
            print(f"  Avg Docs Retrieved: {retrieval.get('avg_documents_retrieved', 0):.1f}")
            print(f"  Precision: {retrieval.get('precision', 0):.1%}")
        
        perf = data.get("performance_metrics", {})
        if perf:
            print(f"\nPerformance Metrics:")
            print(f"  Avg Latency: {perf.get('avg_latency_ms', 0):.0f}ms")
            print(f"  P95 Latency: {perf.get('p95_latency_ms', 0):.0f}ms")
        
        cache = data.get("cache_metrics", {})
        if cache:
            print(f"\nCache Metrics:")
            print(f"  Hit Rate: {cache.get('hit_rate', 0):.1%}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def run_hardcoded_tests():
    """Run predefined test cases."""
    print_separator()
    print("🧪 RUNNING HARDCODED TESTS")
    print_separator()
    
    # Test 1: Health check
    test_health()
    
    # Test 2: Various questions
    test_questions = [
        "What is the capital of France?",
        "Who is the CEO of Tesla?",
        "What is machine learning?",
        "ما هي عاصمة مصر؟",  
    ]
    
    session_id = None
    for q in test_questions:
        print_separator()
        session_id = test_question(q, session_id)
    
    # Test 3: Cache test (same question twice)
    print_separator()
    print("🔄 Testing Cache (same question twice)...")
    test_question("What is the capital of France?")
    
    # Test 4: Evaluation
    print_separator()
    test_evaluate()
    
    print_separator()
    print("✅ HARDCODED TESTS COMPLETE")
    print_separator()


def run_interactive_chat():
    """Run interactive chat mode."""
    print_separator()
    print("💬 INTERACTIVE CHAT MODE")
    print("Type your questions. Commands: /health, /eval, /clear, /quit")
    print_separator()
    
    session_id = None
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() == "/quit":
                print("👋 Goodbye!")
                break
            elif user_input.lower() == "/health":
                test_health()
                continue
            elif user_input.lower() == "/eval":
                test_evaluate()
                continue
            elif user_input.lower() == "/clear":
                session_id = None
                print("🗑️ Session cleared. Starting fresh conversation.")
                continue
            elif user_input.lower() == "/help":
                print("\nCommands:")
                print("  /health - Check system health")
                print("  /eval   - Get evaluation metrics")
                print("  /clear  - Clear conversation history")
                print("  /quit   - Exit chat")
                continue
            
            # Send question
            session_id = test_question(user_input, session_id)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except EOFError:
            break


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("   RAG FastAPI - Interactive Test Suite")
    print("=" * 60)
    
    # Check if server is running
    print("\n🔍 Checking server connection...")
    try:
        requests.get(f"{BASE_URL}/health", timeout=5)
        print("✓ Server is running!")
    except:
        print(f"❌ Cannot connect to server at {BASE_URL}")
        print("   Make sure the server is running: python run.py")
        sys.exit(1)
    
    # Menu
    print("\nSelect test mode:")
    print("  1. Run hardcoded tests (automated)")
    print("  2. Interactive chat mode")
    print("  3. Both (hardcoded then interactive)")
    print("  q. Quit")
    
    choice = input("\nChoice [1/2/3/q]: ").strip().lower()
    
    if choice == "1":
        run_hardcoded_tests()
    elif choice == "2":
        run_interactive_chat()
    elif choice == "3":
        run_hardcoded_tests()
        run_interactive_chat()
    elif choice == "q":
        print("👋 Goodbye!")
    else:
        print("Invalid choice. Running hardcoded tests by default...")
        run_hardcoded_tests()


if __name__ == "__main__":
    main()
