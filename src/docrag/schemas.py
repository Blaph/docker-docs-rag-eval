"""Schemi Pydantic v2: il "contratto" dei dati tra le milestone.

Ogni artefatto scritto su disco (JSONL/JSON) passa da questi modelli, quindi un file
corrotto o con campi mancanti fallisce subito e con un errore leggibile.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocPage(BaseModel):
    """Una pagina Markdown delle Docker Docs, già ripulita."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(description="Path relativo senza estensione, es. 'engine/install/ubuntu'")
    url: str = Field(description="URL pubblico su docs.docker.com (usato per le citazioni)")
    title: str
    description: str = ""
    keywords: list[str] = Field(default_factory=list)
    body: str = Field(description="Markdown senza front matter né shortcode Hugo")


class Chunk(BaseModel):
    """Unità di retrieval: un pezzo di pagina con il suo contesto di provenienza."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(description="'<doc_id>#<position:03d>': stabile e leggibile")
    doc_id: str
    url: str
    title: str
    heading_path: list[str] = Field(description="Gerarchia dei titoli, es. ['Prerequisites']")
    position: int = Field(ge=0, description="Indice del chunk dentro la pagina")
    text: str
    n_words: int = Field(ge=1)

    @property
    def embed_text(self) -> str:
        """Testo da indicizzare: titolo pagina + percorso titoli + corpo.

        Anteporre il contesto aiuta sia BM25 sia gli embedding a distinguere chunk
        che da soli ("Run the following command") sarebbero ambigui.
        """
        header = " > ".join([self.title, *self.heading_path])
        return f"{header}\n\n{self.text}"


class ChunkingParams(BaseModel):
    """Parametri di chunking: salvati nel manifest per la riproducibilità."""

    max_words: int = Field(default=220, ge=20)
    min_words: int = Field(default=40, ge=1)
    tiny_words: int = Field(default=10, ge=0, description="Sotto questa soglia il chunk e' degenere: va unito in avanti")
    max_heading_level: int = Field(default=3, ge=1, le=6)


class IngestManifest(BaseModel):
    """Impronta dell'ingestion: da quale commit e con quali parametri sono nati i chunk."""

    source_repo: str
    commit_sha: str
    content_subdir: str
    n_documents: int
    n_chunks: int
    chunking: ChunkingParams


# ---------------------------------------------------------------------------
# Milestone 2: benchmark dataset
# ---------------------------------------------------------------------------

QuestionType = Literal["how-to", "concept", "troubleshooting", "command"]
UnanswerableKind = Literal["false_premise", "missing_detail", "out_of_scope"]


class BenchmarkItem(BaseModel):
    """One benchmark question. Reference-free: there is NO reference answer, only a gold chunk."""

    model_config = ConfigDict(frozen=True)

    qid: str = Field(description="Stable id: 'q-ans-0001' or 'q-una-0001'")
    question: str
    answerable: bool
    question_type: QuestionType
    section: str = Field(description="Top-level docs section (first path segment of doc_id)")
    doc_id: str | None = Field(default=None, description="Page the source chunk belongs to")
    source_chunk_id: str | None = Field(
        default=None, description="Chunk the question was generated from (None if out of corpus)"
    )
    gold_chunk_id: str | None = Field(
        default=None, description="Chunk that answers the question (answerable items only)"
    )
    unanswerable_kind: UnanswerableKind | None = None
    specificity: float | None = Field(
        default=None, description="cosine(question, gold chunk) with the filter embedder; answerable only"
    )
    verifier_reason: str = ""
    gen_model: str
    verify_model: str

    @model_validator(mode="after")
    def _check_consistency(self) -> BenchmarkItem:
        if self.answerable:
            if not self.gold_chunk_id:
                raise ValueError("answerable item needs gold_chunk_id")
            if self.unanswerable_kind is not None:
                raise ValueError("answerable item cannot have unanswerable_kind")
        else:
            if self.gold_chunk_id is not None:
                raise ValueError("unanswerable item cannot have gold_chunk_id")
            if self.unanswerable_kind is None:
                raise ValueError("unanswerable item needs unanswerable_kind")
        return self


class RejectedCandidate(BaseModel):
    """A generated question that did not make it into the benchmark (kept for error analysis)."""

    source_chunk_id: str
    answerable_target: bool
    question: str | None = None
    reason: str
    detail: str = ""


class GenConfig(BaseModel):
    """All knobs of the generation run: saved in the log so the run can be reproduced."""

    n_answerable: int = Field(default=300, ge=0)
    n_unanswerable: int = Field(default=60, ge=0)
    seed: int = 42
    oversample: float = Field(default=1.6, ge=1.0, description="Candidates per target question")
    min_chunk_words: int = Field(default=40, ge=1, description="Skip tiny chunks as sources")
    max_per_page: int = Field(default=2, ge=1, description="Diversity: max source chunks per page")
    exclude_doc_substrings: list[str] = Field(
        default_factory=lambda: ["previous-versions", "release-notes", "retired"],
        description="Pages whose doc_id contains one of these are never used as question sources "
        "(old release notes / retired features are noisy and often obsolete)",
    )
    min_prose_words: int = Field(
        default=25, ge=1, description="Chunks with less running prose (code, bullet lists) are not sources"
    )
    copy_run_words: int = Field(default=8, ge=2, description="Reject if question copies N+ words")
    copy_4gram_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    dup_threshold: float = Field(default=0.90, ge=0.0, le=1.0, description="Cosine for duplicates")
    min_specificity: float = Field(default=0.30, ge=0.0, le=1.0)
    min_question_words: int = Field(default=5, ge=1)
    max_calls: int = Field(default=1500, ge=1, description="Hard cap on LLM HTTP calls")
    gen_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    verify_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    gen_model: str = "claude-haiku-4-5"
    verify_model: str = "gpt-4o-mini"
    # Deliberately NOT the retrieval embedder (bge-small): avoids circularity between the
    # question filter and the dense retriever we will evaluate in Milestone 3.
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"


class GenerationLog(BaseModel):
    """Provenance of questions.jsonl: prompts, models, seed, corpus commit, filter statistics."""

    created_at: str
    corpus_commit_sha: str | None
    n_corpus_chunks: int
    config: GenConfig
    prompt_version: str
    prompts: dict[str, str]
    prompts_sha256: str
    calls_used: int
    stopped_by_budget: bool
    n_candidates: dict[str, int]
    n_accepted: dict[str, int]
    rejections: dict[str, int]
    accepted_by_type: dict[str, int]
    accepted_by_section: dict[str, int]
    specificity_stats: dict[str, float]
