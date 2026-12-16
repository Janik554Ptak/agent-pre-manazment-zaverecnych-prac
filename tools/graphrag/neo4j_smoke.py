from .graph_db import verify_neo4j_connection


def main() -> None:
    settings = verify_neo4j_connection()

    print("Neo4j connection: OK")
    print(f"URI: {settings.uri}")
    print(f"Database: {settings.database}")
    print(f"User: {settings.user}")


if __name__ == "__main__":
    main()
