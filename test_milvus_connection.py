from pymilvus import connections, utility, Collection
import sys

def test_milvus_connection():
    try:
        print("Testing Milvus connection...")
        
        # Connect to Milvus
        connections.connect(
            alias="default",
            uri="http://localhost:19530"
        )
        print(" Connected to Milvus successfully!")
        
        # Get server version
        version = utility.get_server_version()
        print(f" Milvus version: {version}")
        
        # List existing databases
        try:
            from pymilvus import db
            databases = db.list_database()
            print(f" Available databases: {databases}")
        except Exception as e:
            print(f"  Could not list databases: {e}")
        
        # List existing collections
        collections = utility.list_collections()
        print(f" Existing collections: {collections}")
        
        # Check if we can create a test collection
        test_collection_name = "test_connection_collection"
        if test_collection_name in collections:
            print(f"  Test collection '{test_collection_name}' already exists")
        else:
            print(f" Ready to create collections")
        
        print("\n Milvus connection test PASSED!")
        return True
        
    except Exception as e:
        print(f" Connection failed: {e}")
        print("Check if:")
        print("1. Milvus is running: docker ps | grep milvus")
        print("2. Port 19530 is accessible")
        print("3. No firewall blocking the connection")
        return False

if __name__ == "__main__":
    test_milvus_connection()