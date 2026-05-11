from pydantic import BaseModel
from typing import Dict

class LLM(BaseModel):
    """LLM base model"""
    name: str
    """Name/identifier of the model."""
    max_output_tokens: int
    """Maximum output tokens allowed."""
    temperature: float | None
    """Temperature of the model."""

# ── Google Gemini ──────────────────────────────────────────────────────────────

gemini20flash = LLM(name="gemini-2.0-flash",
                    max_output_tokens=8192,
                    temperature=0.7)
"""`gemini-2.0-flash` model."""

gemini25flash = LLM(name="gemini-2.5-flash",
                    max_output_tokens=65536,
                    temperature=0.7)
"""`gemini-2.5-flash` model."""

gemini25flashlite = LLM(name="gemini-2.5-flash-lite",
                        max_output_tokens=65536,
                        temperature=0.7)
"""`gemini-2.5-flash-lite` model."""

gemini25pro = LLM(name="gemini-2.5-pro",
                  max_output_tokens=65536,
                  temperature=0.7)
"""`gemini-2.5-pro` model."""

gemini31flashlite = LLM(name="gemini-3.1-flash-lite",
                        max_output_tokens=65536,
                        temperature=0.7)
"""`gemini-3.1-flash-lite` model."""

gemini31pro = LLM(name="gemini-3.1-pro-preview",
                  max_output_tokens=65536,
                  temperature=0.7)
"""`gemini-3.1-pro-preview` model."""

# ── OpenAI reasoning (o-series) ────────────────────────────────────────────────

o3mini = LLM(name="o3-mini-2025-01-31",
             max_output_tokens=100000,
             temperature=None)
"""`o3-mini` model."""

o3 = LLM(name="o3-2025-04-16",
         max_output_tokens=100000,
         temperature=None)
"""`o3` model."""

o4mini = LLM(name="o4-mini-2025-04-16",
             max_output_tokens=100000,
             temperature=None)
"""`o4-mini` model."""

# ── OpenAI GPT ─────────────────────────────────────────────────────────────────

gpt4o = LLM(name="gpt-4o-2024-11-20",
            max_output_tokens=16384,
            temperature=0.5)
"""`gpt-4o` model."""

gpt4omini = LLM(name="gpt-4o-mini-2024-07-18",
                max_output_tokens=16384,
                temperature=0.5)
"""`gpt-4o-mini` model."""

gpt41 = LLM(name="gpt-4.1-2025-04-14",
            max_output_tokens=16384,
            temperature=0.5)
"""`gpt-4.1` model."""

gpt41mini = LLM(name="gpt-4.1-mini",
                max_output_tokens=16384,
                temperature=0.5)
"""`gpt-4.1-mini` model."""

gpt5 = LLM(name="gpt-5",
           max_output_tokens=128000,
           temperature=None)
"""`gpt-5` model."""

gpt5mini = LLM(name="gpt-5-mini",
               max_output_tokens=128000,
               temperature=None)
"""`gpt-5-mini` model."""

gpt54 = LLM(name="gpt-5.4",
            max_output_tokens=128000,
            temperature=0.5)
"""`gpt-5.4` model."""

gpt54mini = LLM(name="gpt-5.4-mini",
                max_output_tokens=128000,
                temperature=0.5)
"""`gpt-5.4-mini` model."""

gpt55 = LLM(name="gpt-5.5",
            max_output_tokens=128000,
            temperature=0.5)
"""`gpt-5.5` model."""

# ── DeepSeek ──────────────────────────────────────────────────────────────────

deepseekV4flash = LLM(name="deepseek-v4-flash",
                      max_output_tokens=65536,
                      temperature=0.7)
"""`deepseek-v4-flash` model."""

deepseekV4pro = LLM(name="deepseek-v4-pro",
                    max_output_tokens=65536,
                    temperature=0.7)
"""`deepseek-v4-pro` model."""

# ── Anthropic Claude ───────────────────────────────────────────────────────────

claude41opus = LLM(name="claude-opus-4-1-20250805",
                   max_output_tokens=32000,
                   temperature=0)
"""`claude-4.1-opus` model."""

claude45haiku = LLM(name="claude-haiku-4-5-20251001",
                    max_output_tokens=64000,
                    temperature=0)
"""`claude-haiku-4-5` model."""

claude46sonnet = LLM(name="claude-sonnet-4-6",
                     max_output_tokens=64000,
                     temperature=0)
"""`claude-sonnet-4-6` model."""

claude46opus = LLM(name="claude-opus-4-6",
                   max_output_tokens=128000,
                   temperature=0)
"""`claude-opus-4-6` model."""

claude47opus = LLM(name="claude-opus-4-7",
                   max_output_tokens=128000,
                   temperature=0)
"""`claude-opus-4-7` model."""

# ── Model registry ─────────────────────────────────────────────────────────────

models : Dict[str, LLM] = {
    # Google Gemini
    "gemini-2.0-flash"      : gemini20flash,
    "gemini-2.5-flash"      : gemini25flash,
    "gemini-2.5-flash-lite" : gemini25flashlite,
    "gemini-2.5-pro"        : gemini25pro,
    "gemini-3.1-flash-lite" : gemini31flashlite,
    "gemini-3.1-pro-preview": gemini31pro,
    # OpenAI o-series
    "o3-mini"               : o3mini,
    "o3"                    : o3,
    "o4-mini"               : o4mini,
    # OpenAI GPT
    "gpt-4o"                : gpt4o,
    "gpt-4o-mini"           : gpt4omini,
    "gpt-4.1"               : gpt41,
    "gpt-4.1-mini"          : gpt41mini,
    "gpt-5"                 : gpt5,
    "gpt-5-mini"            : gpt5mini,
    "gpt-5.4"               : gpt54,
    "gpt-5.4-mini"          : gpt54mini,
    "gpt-5.5"               : gpt55,
    # DeepSeek
    "deepseek-v4-flash"     : deepseekV4flash,
    "deepseek-v4-pro"       : deepseekV4pro,
    # Anthropic Claude
    "claude-4.1-opus"       : claude41opus,
    "claude-haiku-4-5"      : claude45haiku,
    "claude-sonnet-4-6"     : claude46sonnet,
    "claude-opus-4-6"       : claude46opus,
    "claude-opus-4-7"       : claude47opus,
}
"""Dictionary with the available models."""
