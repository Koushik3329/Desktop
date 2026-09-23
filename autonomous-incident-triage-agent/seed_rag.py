import os
import json
import sys
from pathlib import Path
from dotenv import load_dotenv
import psycopg
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Ensure GOOGLE_API_KEY is mapped from GEMINI_API_KEY
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")

knowledge_base = [
    {
        "content": "Auth Service 504 Gateway Timeouts: Triggered by Redis cache evictions or token refresh lock contention. Remediation: Flush expired token blacklist in Redis or restart auth pod replicas.",
        "metadata": {"service": "auth", "category": "runbook"}
    },
    {
        "content": "Database High Latency: When replica CPU exceeds 80%, kill idle transactions and inspect query locks using pg_stat_activity before failing over.",
        "metadata": {"service": "database", "category": "runbook"}
    },
    {
        "content": "Payment Gateway Glitches: Verify Stripe webhook idempotency keys. If failure persists beyond 5 minutes, reroute traffic to the Adyen backup provider.",
        "metadata": {"service": "payments", "category": "runbook"}
    }
]


def seed():
    api_key = os.getenv("GEMINI_API_KEY")
    db_uri = os.getenv("DATABASE_URL")

    if not api_key or not api_key.strip():
        print("ERROR: GEMINI_API_KEY is missing or empty in .env.", file=sys.stderr)
        print("Please configure your Google Gemini API key in .env before seeding.", file=sys.stderr)
        sys.exit(1)

    if not db_uri or not db_uri.strip():
        print("ERROR: DATABASE_URL is missing or empty in .env.", file=sys.stderr)
        print("Please configure your Supabase PostgreSQL connection URI in .env before seeding.", file=sys.stderr)
        sys.exit(1)

    print("Generating Gemini embeddings (768 dimensions)...")
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-2-preview",
            google_api_key=api_key,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
        texts = [doc["content"] for doc in knowledge_base]
        vectors = embeddings.embed_documents(texts)
    except Exception as emb_err:
        print(f"Error generating embeddings: {emb_err}", file=sys.stderr)
        sys.exit(1)

    # Normalize connection string for PostgreSQL driver and ensure SSL mode
    conninfo = db_uri.strip()
    if conninfo.startswith("postgres://"):
        conninfo = conninfo.replace("postgres://", "postgresql://", 1)
    if "sslmode=" not in conninfo:
        separator = "&" if "?" in conninfo else "?"
        conninfo = f"{conninfo}{separator}sslmode=require"

    print("Connecting directly to Supabase Postgres pooler...")
    try:
        with psycopg.connect(conninfo, connect_timeout=15) as conn:
            with conn.cursor() as cur:
                # Ensure table exists
                cur.execute(
                    """
                    CREATE EXTENSION IF NOT EXISTS vector;
                    CREATE TABLE IF NOT EXISTS incident_docs (
                        id bigserial primary key,
                        content text not null,
                        metadata jsonb default '{}'::jsonb,
                        embedding vector(768)
                    );
                    """
                )

                for doc, vec in zip(knowledge_base, vectors):
                    vec_str = f"[{','.join(str(x) for x in vec)}]"
                    cur.execute(
                        """
                        INSERT INTO incident_docs (content, metadata, embedding)
                        VALUES (%s, %s, %s::vector)
                        """,
                        (doc["content"], json.dumps(doc["metadata"]), vec_str)
                    )
            conn.commit()

        print(f"Success! Seeded {len(knowledge_base)} documents into Supabase pgvector.")
    except Exception as db_err:
        print(f"Database error during seeding: {db_err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    seed()
