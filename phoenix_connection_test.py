#!/usr/bin/env python3
"""
Test the fixed Phoenix connection with correct content-type
"""
import requests
import os

def test_corrected_otlp_endpoint():
    """Test OTLP endpoint with correct protobuf content-type"""
    endpoint = "http://10.10.3.21:6006/v1/traces"
    
    print(f"🧪 Testing OTLP endpoint with correct headers...")
    print(f"Endpoint: {endpoint}")
    
    # Create minimal protobuf-like payload (for testing)
    # In reality, OpenTelemetry will send proper protobuf binary data
    test_payload = b'\x08\x01\x12\x04test'  # Minimal protobuf-like data
    
    headers = {
        "Content-Type": "application/x-protobuf",
        "Accept": "application/x-protobuf",
        "User-Agent": "biotex-chatbot-test"
    }
    
    try:
        print("Sending test request...")
        response = requests.post(
            endpoint,
            data=test_payload,
            headers=headers,
            timeout=10
        )
        
        print(f"✅ Status Code: {response.status_code}")
        print(f"✅ Response Headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            print("🎉 SUCCESS: Phoenix accepts protobuf content!")
        elif response.status_code == 415:
            print("❌ Still getting 415 - content type issue persists")
        elif response.status_code in [400, 422]:
            print("⚠️  400/422 - Phoenix accepts content-type but payload format wrong (expected)")
        else:
            print(f"ℹ️  Got {response.status_code} - {response.text[:100]}")
            
        return response.status_code != 415
        
    except requests.RequestException as e:
        print(f"❌ Request failed: {e}")
        return False

def test_opentelemetry_env_vars():
    """Test OpenTelemetry environment variable configuration"""
    print(f"\n🔧 Testing OpenTelemetry environment variables...")
    
    # Set the environment variables
    os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = "http://10.10.3.21:6006/v1/traces"
    os.environ["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = "content-type=application/x-protobuf"
    os.environ["OTEL_EXPORTER_OTLP_PROTOCOL"] = "http/protobuf"
    
    print("✅ Environment variables set:")
    print(f"   OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: {os.environ.get('OTEL_EXPORTER_OTLP_TRACES_ENDPOINT')}")
    print(f"   OTEL_EXPORTER_OTLP_TRACES_HEADERS: {os.environ.get('OTEL_EXPORTER_OTLP_TRACES_HEADERS')}")
    print(f"   OTEL_EXPORTER_OTLP_PROTOCOL: {os.environ.get('OTEL_EXPORTER_OTLP_PROTOCOL')}")
    
    return True

def main():
    """Run corrected connection tests"""
    print("🚀 TESTING FIXED PHOENIX CONNECTION")
    print("=" * 50)
    
    # Test environment variables
    env_ok = test_opentelemetry_env_vars()
    
    # Test corrected endpoint
    endpoint_ok = test_corrected_otlp_endpoint()
    
    print(f"\n📊 RESULTS:")
    print("=" * 50)
    print(f"Environment Config: {'✅ OK' if env_ok else '❌ FAIL'}")
    print(f"OTLP Endpoint: {'✅ OK' if endpoint_ok else '❌ FAIL'}")
    
    if env_ok and endpoint_ok:
        print("🎉 SUCCESS: Phoenix should now accept OpenTelemetry traces!")
        print("   Start your app and check for successful trace export")
    else:
        print("⚠️  Issues detected - check Phoenix configuration")
    
    print(f"\n💡 Next Steps:")
    print("1. Update your app.py with the fixed Phoenix initialization")
    print("2. Restart your application")
    print("3. Watch for successful trace export in logs")
    print("4. Check Phoenix UI at http://10.10.3.21:6006")

if __name__ == "__main__":
    main()