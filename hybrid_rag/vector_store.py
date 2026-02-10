"""Vector store module — manages unstructured documents with ChromaDB."""

from pathlib import Path

import chromadb

DEFAULT_PERSIST_DIR = str(Path(__file__).parent.parent / "data" / "chroma")

COLLECTION_NAME = "company_docs"

# Sample unstructured documents about the company
SEED_DOCUMENTS = [
    {
        "id": "policy-remote-work",
        "text": (
            "Remote Work Policy: Employees may work remotely up to 3 days per week. "
            "Engineering and Marketing teams have full flexibility for remote work. "
            "Sales team members are expected on-site for client meetings. "
            "All remote workers must be available during core hours (10am-3pm local time)."
        ),
        "metadata": {"category": "policy", "department": "all"},
    },
    {
        "id": "policy-pto",
        "text": (
            "PTO Policy: All full-time employees receive 20 days of paid time off per year, "
            "plus 10 company holidays. PTO accrues monthly. Unused PTO carries over up to "
            "5 days into the next year. Employees must request PTO at least 2 weeks in advance "
            "for absences longer than 3 days."
        ),
        "metadata": {"category": "policy", "department": "all"},
    },
    {
        "id": "policy-benefits",
        "text": (
            "Benefits Overview: The company offers comprehensive health insurance (medical, "
            "dental, vision) with 90% employer coverage. 401(k) matching at 4%. Life insurance "
            "at 2x salary. Annual learning budget of $3,000 per employee. Gym membership "
            "reimbursement up to $100/month."
        ),
        "metadata": {"category": "policy", "department": "all"},
    },
    {
        "id": "product-cloudsync",
        "text": (
            "CloudSync Pro is our flagship cloud synchronization platform. It enables real-time "
            "file syncing across unlimited devices with end-to-end encryption. Key features "
            "include version history (90 days), selective sync, bandwidth throttling, and "
            "integration with major productivity suites. Ideal for teams of 10-500 users."
        ),
        "metadata": {"category": "product", "department": "engineering"},
    },
    {
        "id": "product-datavault",
        "text": (
            "DataVault Enterprise is our enterprise data management solution. It provides "
            "centralized data governance, automated compliance reporting (SOC2, HIPAA, GDPR), "
            "role-based access controls, and audit logging. Supports on-prem and hybrid cloud "
            "deployments. Designed for organizations with 500+ employees handling sensitive data."
        ),
        "metadata": {"category": "product", "department": "engineering"},
    },
    {
        "id": "product-securenet",
        "text": (
            "SecureNet Firewall is a next-generation hardware firewall appliance. It features "
            "deep packet inspection, intrusion detection/prevention (IDS/IPS), VPN support for "
            "up to 1000 tunnels, and AI-powered threat detection. Throughput rated at 10Gbps. "
            "Ideal for mid-size to large enterprise network perimeters."
        ),
        "metadata": {"category": "product", "department": "engineering"},
    },
    {
        "id": "engineering-practices",
        "text": (
            "Engineering Best Practices: All code must pass peer review before merging. We use "
            "trunk-based development with short-lived feature branches. CI/CD pipelines run on "
            "every push. Target test coverage is 80%. We do bi-weekly sprint planning and daily "
            "standups. Tech stack: Python, TypeScript, PostgreSQL, Kubernetes."
        ),
        "metadata": {"category": "process", "department": "engineering"},
    },
    {
        "id": "sales-playbook",
        "text": (
            "Sales Playbook Summary: Our ideal customer profile is mid-market tech companies "
            "(100-2000 employees). Average deal size is $45,000 ARR. Sales cycle averages "
            "45 days. Key differentiators: superior encryption, compliance automation, and "
            "24/7 customer support. Discount authority: reps up to 10%, managers up to 20%, "
            "VP approval required above 20%."
        ),
        "metadata": {"category": "process", "department": "sales"},
    },
    {
        "id": "marketing-strategy",
        "text": (
            "2024 Marketing Strategy: Focus on content marketing and SEO to drive inbound leads. "
            "Target 40% increase in organic traffic. Launch customer case study program with "
            "5 marquee references. Expand social media presence on LinkedIn and YouTube. "
            "Q3 product launch event for QuickDash Analytics. Annual marketing budget: $800K."
        ),
        "metadata": {"category": "process", "department": "marketing"},
    },
    {
        "id": "company-mission",
        "text": (
            "Company Mission & Values: Our mission is to make enterprise data management secure, "
            "simple, and accessible. Core values: (1) Security First — we never compromise on "
            "protecting customer data. (2) Customer Obsession — every decision starts with the "
            "customer. (3) Continuous Improvement — we ship, measure, and iterate. "
            "(4) Transparency — open communication internally and externally."
        ),
        "metadata": {"category": "culture", "department": "all"},
    },
    {
        "id": "onboarding-guide",
        "text": (
            "New Hire Onboarding: Week 1 covers IT setup, HR orientation, and company overview. "
            "Week 2 is department-specific training. Week 3 includes shadow sessions with team "
            "members. Week 4 is a starter project. Each new hire is assigned a buddy from a "
            "different team. 30/60/90 day check-ins with manager are mandatory."
        ),
        "metadata": {"category": "process", "department": "hr"},
    },
    {
        "id": "incident-response",
        "text": (
            "Incident Response Plan: Severity levels: P0 (full outage, 15 min response), "
            "P1 (major degradation, 30 min response), P2 (minor impact, 2 hour response). "
            "On-call rotation covers 24/7 with weekly shifts. Post-incident reviews are required "
            "for all P0/P1 incidents within 48 hours. Runbooks are maintained in the internal wiki."
        ),
        "metadata": {"category": "process", "department": "engineering"},
    },
]


class VectorStore:
    """Wrapper around ChromaDB for document storage and semantic search."""

    def __init__(self, persist_dir: str = DEFAULT_PERSIST_DIR):
        self._client = chromadb.Client()
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() == 0:
            self._seed()

    def _seed(self) -> None:
        self._collection.add(
            ids=[doc["id"] for doc in SEED_DOCUMENTS],
            documents=[doc["text"] for doc in SEED_DOCUMENTS],
            metadatas=[doc["metadata"] for doc in SEED_DOCUMENTS],
        )

    def search(self, query: str, n_results: int = 3) -> list[dict]:
        """Semantic search over documents. Returns list of {id, text, metadata, distance}."""
        results = self._collection.query(query_texts=[query], n_results=n_results)
        docs: list[dict] = []
        for i in range(len(results["ids"][0])):
            docs.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                }
            )
        return docs

    def list_documents(self) -> list[str]:
        """Return all document IDs."""
        return self._collection.get()["ids"]
