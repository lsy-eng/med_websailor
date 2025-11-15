import json
import re
from typing import Dict, List, Tuple, Optional

import numpy as np
from openai import OpenAI
from py2neo import Graph
from sentence_transformers import SentenceTransformer

from ..utils.config import (
    KG_LLM_BASE_URL,
    OPENAI_API_KEY,
    MODEL_NAME,
    NEO4J_URL,
    NEO4J_USER,
    NEO4J_PASSWORD,
    KG_TOP_K,
    KG_EMBED_MODEL_PATH,
    KG_EMBED_DEVICE,
    KG_SIMILARITY_CANDIDATE_LIMIT,
)


class KnowledgeGraphTool:
    """
    基于 Neo4j 的知识图谱检索工具。
    - 调用 LLM 从问题中提取医学实体
    - 使用预定义的 Cypher 模板执行查询
    - 返回格式化的三元组信息
    """

    LABEL_INFOS: Dict[str, str] = {
        "anatomy": "Anatomical structures such as organs or tissues (Uberon ontology).",
        "approval_status": "Regulatory approval status of a drug (e.g., approved, investigational).",
        "biological_process": "Biological processes involving genes or proteins (Gene Ontology).",
        "category": "General classification label used for high-level grouping.",
        "cellular_component": "Cellular locations where gene products are found (Gene Ontology).",
        "disease": "Diseases and clinical disorders (e.g., diabetes, epilepsy).",
        "drug": "Pharmaceutical drugs or therapeutic agents (e.g., aspirin).",
        "effect_or_phenotype": "Clinical effects, phenotypes, or adverse events (HPO, SIDER).",
        "exposure": "Environmental or exogenous exposure factors (e.g., smoking).",
        "gene_or_protein": "Genes and their encoded proteins (treated as one category).",
        "molecular_function": "Molecular-level activities performed by gene products (Gene Ontology).",
        "pathway": "Biological signaling or metabolic pathways (e.g., Wnt pathway).",
    }

    def __init__(
        self,
        neo4j_url: str = NEO4J_URL,
        neo4j_user: str = NEO4J_USER,
        neo4j_password: str = NEO4J_PASSWORD,
        openai_base_url: str = KG_LLM_BASE_URL,
        openai_model: str = MODEL_NAME,
        openai_api_key: str = OPENAI_API_KEY,
        top_k: int = KG_TOP_K,
        valid_labels: Optional[List[str]] = None,
        embed_model_path: str = KG_EMBED_MODEL_PATH,
        embed_device: str = KG_EMBED_DEVICE,
        candidate_limit: int = KG_SIMILARITY_CANDIDATE_LIMIT,
    ):
        self.graph = Graph(neo4j_url, auth=(neo4j_user, neo4j_password))
        self.client = OpenAI(api_key=openai_api_key, base_url=openai_base_url)
        self.model_name = openai_model
        self.top_k = top_k
        self.valid_labels = valid_labels or list(self.LABEL_INFOS.keys())
        self.entity_prompt_template = self._build_entity_prompt_template()
        self.query_templates = self._prepare_query_templates()
        self.embed_model_path = embed_model_path
        self.embed_device = embed_device
        self.candidate_limit = candidate_limit
        self._embedder: Optional[SentenceTransformer] = None
        self._node_name_cache: Dict[str, List[str]] = {}
        self._node_embedding_cache: Dict[str, np.ndarray] = {}

    def _build_entity_prompt_template(self) -> str:
        label_descriptions = "\n".join(
            [f"- {label}: {desc}" for label, desc in self.LABEL_INFOS.items()]
        )
        example_format = """
[
    {
        "disease": ["epilepsy"],
        "drug": ["valproate"],
        "effect_or_phenotype": ["myoclonic seizure"]
    }
]
""".strip()

        return (
            "You are a senior medical expert working."
            " Identify entities needed for epilepsy diagnosis and treatment.\n"
            "Follow the instructions:\n"
            "1. Use only the provided type names as JSON keys.\n"
            "2. Each value must be a list of strings.\n"
            "3. Include only entities directly supported by the question.\n"
            "4. Output must be a single JSON array with one object, parsable by json.loads.\n\n"
            "Available entity types (English descriptions):\n"
            f"{label_descriptions}\n\n"
            "Output example:\n"
            f"{example_format}\n\n"
            "User query:\n"
            "{question}\n"
        )

    def _prepare_query_templates(self) -> Dict[str, str]:
        templates = {}
        for label in self.valid_labels:
            templates[label] = (
                f"MATCH (n:`{label}`)\n"
                "WHERE toLower(n.name) CONTAINS toLower($entity)\n"
                "OPTIONAL MATCH (n)-[r]->(m)\n"
                "RETURN n.name AS source, type(r) AS relation, m.name AS target\n"
                "LIMIT $limit"
            )
        return templates

    def _extract_entities(self, question: str) -> Dict[str, List[str]]:
        prompt = self.entity_prompt_template.replace("{question}", question)
        messages = [
            {
                "role": "system",
                "content": "你是医学领域的一位专业的文本实体提取专家。",
            },
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0,
        )
        raw_text = response.choices[0].message.content.strip()
        json_text = self._extract_json_array(raw_text)
        if not json_text:
            return {}

        try:
            data = json.loads(json_text)
            if isinstance(data, list) and data:
                entity_map = data[0]
                return {
                    label: self._ensure_list(entities)
                    for label, entities in entity_map.items()
                    if label in self.valid_labels and entities
                }
            return {}
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _extract_json_array(text: str) -> Optional[str]:
        match = re.search(r"\[[\s\S]*\]", text)
        if not match:
            return None
        return match.group(0)

    @staticmethod
    def _ensure_list(value) -> List[str]:
        if isinstance(value, list):
            return [str(item) for item in value if item]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    def _query_graph(self, label: str, entity: str, mode: str) -> List[Tuple[str, str, str]]:
        mode = (mode or "contains").lower()
        if mode == "similarity":
            return self._query_graph_similarity(label, entity)
        return self._query_graph_contains(label, entity)

    def _query_graph_contains(self, label: str, entity: str) -> List[Tuple[str, str, str]]:
        template = self.query_templates.get(label)
        if not template:
            return []

        results = self.graph.run(template, entity=entity, limit=self.top_k).data()
        triplets = []
        for record in results:
            source = record.get("source")
            relation = record.get("relation")
            target = record.get("target") or ""
            if source and relation:
                triplets.append((source, relation, target))
        return triplets

    def _query_graph_similarity(self, label: str, entity: str) -> List[Tuple[str, str, str]]:
        names = self._fetch_node_names(label)
        if not names:
            return []

        embedder = self._ensure_embedder()
        entity_emb = embedder.encode([entity], convert_to_numpy=True)
        label_embs = self._get_label_embeddings(label, names)
        if label_embs.size == 0:
            return []

        scores = self._cosine_similarity(entity_emb, label_embs).reshape(-1)
        top_indices = scores.argsort()[::-1][: self.top_k]
        top_names = [names[idx] for idx in top_indices if names[idx]]

        triplets: List[Tuple[str, str, str]] = []
        for name in top_names:
            query = (
                f"MATCH (n:`{label}` {{name: $name}})-[r]->(m)\n"
                "RETURN n.name AS source, type(r) AS relation, m.name AS target\n"
                "LIMIT $limit"
            )
            records = self.graph.run(query, name=name, limit=self.top_k).data()
            for record in records:
                source = record.get("source")
                relation = record.get("relation")
                target = record.get("target") or ""
                if source and relation:
                    triplets.append((source, relation, target))
            if len(triplets) >= self.top_k:
                break

        return triplets[: self.top_k]

    def _fetch_node_names(self, label: str) -> List[str]:
        if label in self._node_name_cache:
            return self._node_name_cache[label]

        query = (
            f"MATCH (n:`{label}`)\n"
            "WHERE n.name IS NOT NULL AND n.name <> ''\n"
            "RETURN DISTINCT n.name AS name\n"
            "LIMIT $limit"
        )
        records = self.graph.run(query, limit=self.candidate_limit).data()
        names = [record.get("name") for record in records if record.get("name")]
        self._node_name_cache[label] = names
        return names

    def _ensure_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model_path, device=self.embed_device)
        return self._embedder

    def _get_label_embeddings(self, label: str, names: List[str]) -> np.ndarray:
        if label in self._node_embedding_cache:
            return self._node_embedding_cache[label]

        embedder = self._ensure_embedder()
        embeddings = embedder.encode(names, convert_to_numpy=True)
        self._node_embedding_cache[label] = embeddings
        return embeddings

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return np.matmul(a_norm, b_norm.T)

    def query(self, question: str, mode: str = "similarity") -> str:
        """
        对外暴露的方法，供 ReAct 代理调用。
        mode: 'contains' 或 'similarity'，控制实体匹配策略。
        """
        entity_map = self._extract_entities(question)
        if not entity_map:
            return "未能识别出有效实体，无法执行知识图谱查询。"

        collected_triplets: List[str] = []
        for label, entities in entity_map.items():
            for entity in entities:
                triplets = self._query_graph(label, entity, mode)
                if not triplets:
                    continue
                formatted = "; ".join(
                    f"({src})-[{rel}]->({tgt or '未知'})" for src, rel, tgt in triplets
                )
                collected_triplets.append(f"{label} / {entity}: {formatted}")

        if not collected_triplets:
            return "在知识图谱中未找到与提取实体相关的记录。"

        return "\n".join(collected_triplets)
