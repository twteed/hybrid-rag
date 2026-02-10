"""Vector store module — ChromaDB with local embeddings and document chunking.

Demonstrates:
- Custom LangChain embedding integration (sentence-transformers via ONNX)
- Chunking strategies with RecursiveCharacterTextSplitter
- Metadata preservation through the chunking pipeline
"""

from __future__ import annotations

import chromadb
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from hybrid_rag.config import Settings, get_settings
from hybrid_rag.embeddings import LocalEmbeddings

COLLECTION_NAME = "company_docs"

# Source documents — in production these would be loaded from files/APIs
SOURCE_DOCUMENTS = [
    {
        "id": "policy-remote-work",
        "text": (
            "Remote Work Policy\n\n"
            "Employees may work remotely up to 3 days per week. Engineering and Marketing "
            "teams have full flexibility for remote work. Sales team members are expected "
            "on-site for client meetings. All remote workers must be available during core "
            "hours (10am-3pm local time). Equipment stipend of $1,000 is provided for home "
            "office setup. VPN access is mandatory for all remote work. Managers must approve "
            "remote work schedules at the start of each quarter."
        ),
        "metadata": {"category": "policy", "department": "all", "doc_type": "policy"},
    },
    {
        "id": "policy-pto",
        "text": (
            "PTO Policy\n\n"
            "All full-time employees receive 20 days of paid time off per year, plus 10 "
            "company holidays. PTO accrues monthly at 1.67 days per month. Unused PTO carries "
            "over up to 5 days into the next year. Employees must request PTO at least 2 weeks "
            "in advance for absences longer than 3 days. Emergency PTO requests are handled "
            "case-by-case with manager approval. Sick leave is separate: 10 days per year, "
            "non-accruing. Parental leave is 16 weeks fully paid for all new parents."
        ),
        "metadata": {"category": "policy", "department": "all", "doc_type": "policy"},
    },
    {
        "id": "policy-benefits",
        "text": (
            "Benefits Overview\n\n"
            "The company offers comprehensive health insurance (medical, dental, vision) with "
            "90% employer coverage. Three plan tiers are available: Basic, Plus, and Premium. "
            "401(k) matching at 4% of salary with immediate vesting. Life insurance at 2x "
            "annual salary, with option to purchase additional coverage. Annual learning budget "
            "of $3,000 per employee for courses, conferences, and books. Gym membership "
            "reimbursement up to $100/month. Commuter benefits up to $280/month pre-tax. "
            "Employee stock purchase plan (ESPP) with 15% discount."
        ),
        "metadata": {"category": "policy", "department": "all", "doc_type": "policy"},
    },
    {
        "id": "product-cloudsync",
        "text": (
            "CloudSync Pro — Product Documentation\n\n"
            "CloudSync Pro is our flagship cloud synchronization platform. It enables real-time "
            "file syncing across unlimited devices with end-to-end encryption (AES-256). Key "
            "features include version history (90 days), selective sync, bandwidth throttling, "
            "and integration with major productivity suites (Google Workspace, Microsoft 365). "
            "Ideal for teams of 10-500 users. Pricing starts at $29.99/user/month. Uptime SLA "
            "of 99.95%. Data residency options in US, EU, and APAC. SOC2 Type II certified. "
            "API available for custom integrations. Mobile apps for iOS and Android."
        ),
        "metadata": {"category": "product", "department": "engineering", "doc_type": "product"},
    },
    {
        "id": "product-datavault",
        "text": (
            "DataVault Enterprise — Product Documentation\n\n"
            "DataVault Enterprise is our enterprise data management solution. It provides "
            "centralized data governance, automated compliance reporting (SOC2, HIPAA, GDPR), "
            "role-based access controls, and comprehensive audit logging. Supports on-premises, "
            "cloud, and hybrid deployments. Designed for organizations with 500+ employees "
            "handling sensitive data. Features include data lineage tracking, automated PII "
            "detection, encryption at rest and in transit, and disaster recovery with RPO < 1 hour. "
            "Integrates with major cloud providers (AWS, Azure, GCP) and databases (PostgreSQL, "
            "MySQL, MongoDB, Snowflake)."
        ),
        "metadata": {"category": "product", "department": "engineering", "doc_type": "product"},
    },
    {
        "id": "product-securenet",
        "text": (
            "SecureNet Firewall — Product Documentation\n\n"
            "SecureNet Firewall is a next-generation hardware firewall appliance. It features "
            "deep packet inspection, intrusion detection/prevention (IDS/IPS), VPN support for "
            "up to 1,000 concurrent tunnels, and AI-powered threat detection using on-device "
            "ML models. Throughput rated at 10 Gbps with full inspection enabled. Supports "
            "SD-WAN configuration and zero-trust network architecture. Centralized management "
            "console for multi-site deployments. Automatic firmware updates and threat signature "
            "updates. 24/7 SOC integration available. Hardware warranty: 5 years."
        ),
        "metadata": {"category": "product", "department": "engineering", "doc_type": "product"},
    },
    {
        "id": "engineering-practices",
        "text": (
            "Engineering Best Practices\n\n"
            "All code must pass peer review before merging — minimum one approval required, "
            "two for critical paths. We use trunk-based development with short-lived feature "
            "branches (max 3 days). CI/CD pipelines run on every push: linting (ruff), type "
            "checking (mypy), unit tests, and integration tests. Target test coverage is 80%. "
            "We do bi-weekly sprint planning and daily standups (15 min max). Primary tech "
            "stack: Python, TypeScript, PostgreSQL, Redis, Kubernetes. Deployment: blue-green "
            "with automatic rollback on error rate > 1%. Architecture Decision Records (ADRs) "
            "required for significant design changes. On-call engineers carry pagers 24/7 on "
            "weekly rotation."
        ),
        "metadata": {"category": "process", "department": "engineering", "doc_type": "process"},
    },
    {
        "id": "sales-playbook",
        "text": (
            "Sales Playbook Summary\n\n"
            "Our ideal customer profile (ICP) is mid-market tech companies with 100-2,000 "
            "employees. Average deal size is $45,000 ARR. Sales cycle averages 45 days for "
            "mid-market, 90 days for enterprise. Key differentiators: superior encryption, "
            "compliance automation, and 24/7 customer support with < 1 hour response time. "
            "Discount authority: reps up to 10%, managers up to 20%, VP approval required "
            "above 20%. Lead sources: 40% inbound (SEO/content), 30% outbound (SDR), 20% "
            "partner channel, 10% events. Discovery call → demo → POC → proposal → close. "
            "Win rate: 35% overall, 55% when POC is completed."
        ),
        "metadata": {"category": "process", "department": "sales", "doc_type": "process"},
    },
    {
        "id": "marketing-strategy",
        "text": (
            "2024 Marketing Strategy\n\n"
            "Focus on content marketing and SEO to drive inbound leads. Target 40% increase "
            "in organic traffic YoY. Launch customer case study program with 5 marquee "
            "references from Fortune 500 clients. Expand social media presence on LinkedIn "
            "(target: 50K followers) and YouTube (weekly product tutorials). Q3 product launch "
            "event for QuickDash Analytics with 500+ attendees. Annual marketing budget: $800K "
            "split: content 30%, paid ads 25%, events 20%, tools 15%, brand 10%. KPIs: MQLs, "
            "cost per lead, organic traffic, brand awareness score."
        ),
        "metadata": {"category": "process", "department": "marketing", "doc_type": "process"},
    },
    {
        "id": "company-mission",
        "text": (
            "Company Mission & Values\n\n"
            "Our mission is to make enterprise data management secure, simple, and accessible "
            "for organizations of all sizes. Founded in 2018, we serve over 2,000 customers "
            "across 40 countries.\n\n"
            "Core values:\n"
            "1. Security First — we never compromise on protecting customer data.\n"
            "2. Customer Obsession — every decision starts with the customer.\n"
            "3. Continuous Improvement — we ship, measure, and iterate weekly.\n"
            "4. Transparency — open communication internally and externally.\n"
            "5. Ownership — every team member is empowered to make decisions.\n\n"
            "Company size: 150 employees across 3 offices (SF, NYC, London). "
            "Series C funded, $85M total raised. Targeting profitability by Q4 2025."
        ),
        "metadata": {"category": "culture", "department": "all", "doc_type": "culture"},
    },
    {
        "id": "onboarding-guide",
        "text": (
            "New Hire Onboarding Guide\n\n"
            "Week 1: IT setup (laptop, accounts, VPN), HR orientation (benefits enrollment, "
            "policy review), company overview presentation by CEO. Week 2: Department-specific "
            "training — engineering: codebase walkthrough, dev environment setup, first PR; "
            "sales: CRM training, product certification; other: role-specific tools. Week 3: "
            "Shadow sessions with team members across 3 different departments. Week 4: Starter "
            "project with deliverable reviewed by manager. Each new hire is assigned a buddy "
            "from a different team for the first 90 days. 30/60/90 day check-ins with manager "
            "are mandatory. Onboarding satisfaction survey at day 90."
        ),
        "metadata": {"category": "process", "department": "hr", "doc_type": "process"},
    },
    {
        "id": "incident-response",
        "text": (
            "Incident Response Plan\n\n"
            "Severity levels:\n"
            "- P0 (full outage): 15 min response, all-hands war room, CEO notified\n"
            "- P1 (major degradation): 30 min response, on-call + backup engineer\n"
            "- P2 (minor impact): 2 hour response, on-call engineer\n"
            "- P3 (cosmetic/low impact): next business day\n\n"
            "On-call rotation covers 24/7 with weekly shifts. Primary and secondary on-call "
            "for each team. Escalation path: on-call → team lead → VP Engineering → CTO. "
            "Post-incident reviews (PIR) are required for all P0/P1 incidents within 48 hours. "
            "Blameless culture — focus on systemic improvements, not individual fault. Runbooks "
            "maintained in internal wiki with quarterly review. Incident communication via "
            "dedicated Slack channel #incidents and status page updates every 30 minutes."
        ),
        "metadata": {"category": "process", "department": "engineering", "doc_type": "process"},
    },
]


class VectorStore:
    """ChromaDB-backed vector store with local embeddings and document chunking.

    Architecture decisions:
    - Uses RecursiveCharacterTextSplitter for intelligent chunking that
      respects paragraph/sentence boundaries
    - Preserves source metadata through the chunking pipeline
    - Local sentence-transformer embeddings (no API calls needed)
    """

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._embeddings = LocalEmbeddings(model_name=self._settings.embedding_model)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        self._client = chromadb.Client()
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() == 0:
            self._ingest()

    def _ingest(self) -> None:
        """Chunk source documents, embed, and store in ChromaDB."""
        all_ids: list[str] = []
        all_texts: list[str] = []
        all_metadatas: list[dict] = []

        for doc in SOURCE_DOCUMENTS:
            chunks = self._splitter.split_text(doc["text"])
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc['id']}::chunk-{i}"
                metadata = {
                    **doc["metadata"],
                    "source_id": doc["id"],
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                }
                all_ids.append(chunk_id)
                all_texts.append(chunk)
                all_metadatas.append(metadata)

        # Batch-embed all chunks at once for efficiency
        all_embeddings = self._embeddings.embed_documents(all_texts)

        self._collection.add(
            ids=all_ids,
            documents=all_texts,
            metadatas=all_metadatas,
            embeddings=all_embeddings,
        )

    def search(self, query: str, n_results: int | None = None) -> list[Document]:
        """Semantic search returning LangChain Documents."""
        n_results = n_results or self._settings.top_k
        query_embedding = self._embeddings.embed_query(query)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )

        docs: list[Document] = []
        for i in range(len(results["ids"][0])):
            metadata = results["metadatas"][0][i].copy()
            metadata["distance"] = results["distances"][0][i]
            metadata["relevance_score"] = 1.0 - results["distances"][0][i]
            docs.append(
                Document(
                    page_content=results["documents"][0][i],
                    metadata=metadata,
                )
            )
        return docs

    @property
    def chunk_count(self) -> int:
        return self._collection.count()

    @property
    def embeddings(self) -> LocalEmbeddings:
        return self._embeddings
