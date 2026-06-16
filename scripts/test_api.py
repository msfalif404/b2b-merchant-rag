"""Quick test script to verify RAG pipeline and caching."""

import json
import time
import requests

BASE_URL = "http://localhost:8000/api/v1"

def test_query(query: str, label: str = "") -> dict:
    """Send a query and print results with timing."""
    print(f"\n{'='*60}")
    print(f"  {label or query}")
    print(f"{'='*60}")

    start = time.time()
    r = requests.post(f"{BASE_URL}/query", json={"query": query})
    elapsed = time.time() - start

    data = r.json()
    print(f"  Cached  : {data.get('cached', False)}")
    print(f"  Time    : {elapsed:.3f}s")
    print(f"  Sources : {data.get('sources', [])}")
    print(f"  Answer  :\n{data.get('answer', '')[:300]}...")
    return data


if __name__ == "__main__":
    # Test 1: Fresh query (slang)
    test_query("gabisa login gimana?", "Test 1: Slang query (ga bisa login)")

    # Test 2: Same query again (should be cached)
    test_query("gabisa login gimana?", "Test 2: Same query (cache hit)")

    # Test 3: Different query (formal)
    test_query("Bagaimana cara membuat campaign marketing?", "Test 3: Formal query (marketing)")

    # Test 4: Technical query (developer audience)
    test_query("webhook gagal terus gmn ya?", "Test 4: Developer query (webhook)")

    # Test 5: Payment slang
    test_query("udah bayar tapi belum lunas", "Test 5: Payment issue (slang)")

    # Health check
    print(f"\n{'='*60}")
    print("  Health Check")
    print(f"{'='*60}")
    r = requests.get(f"{BASE_URL}/health")
    print(f"  {json.dumps(r.json(), indent=2)}")
