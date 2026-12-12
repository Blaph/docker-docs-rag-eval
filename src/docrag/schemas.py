"""Schemi Pydantic v2: il "contratto" dei dati tra le milestone.

Ogni artefatto scritto su disco (JSONL/JSON) passa da questi modelli, quindi un file
corrotto o con campi mancanti fallisce subito e con un errore leggibile.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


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
