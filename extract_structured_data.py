#!/usr/bin/env python3
"""
extract_structured_data.py

Extract structured data from an unstructured document (HTML, Markdown, or
plain text) using the Anthropic Claude API's structured outputs feature.

The input file's *extension* determines how it is interpreted:
    .html, .htm, .xhtml          -> treated as HTML, converted to Markdown first
    .md, .markdown, .mdown, .mkd -> treated as Markdown, used as-is
    anything else (.txt, ...)    -> treated as plain text, used as-is

A JSON Schema (file path or inline JSON string) describes the shape of the
data you want back. Claude's structured outputs feature (output_config.format)
guarantees the response is valid JSON matching that schema.

Usage:
    python extract_structured_data.py document.html schema.json
    python extract_structured_data.py notes.md schema.json -o result.json
    python extract_structured_data.py invoice.txt '{"type":"object","properties":{...}}'

Requirements:
    pip install anthropic markdownify
    export ANTHROPIC_API_KEY=sk-ant-...
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from markdownify import markdownify as _html_to_markdown
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover - exercised only when dependency missing
    _html_to_markdown = None
    BeautifulSoup = None

try:
    import anthropic
except ImportError:  # pragma: no cover
    sys.exit(
        "The 'anthropic' package is required.\n"
        "Install it with: pip install anthropic"
    )


LOG = logging.getLogger("extract_structured_data")

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_TOKENS = 4096

# Roughly 150k tokens worth of characters (~4 chars/token). Past this point we
# just warn -- we don't truncate or chunk automatically, since doing so safely
# is schema- and content-dependent.
LARGE_DOCUMENT_WARNING_CHARS = 600_000

HTML_EXTENSIONS = {".html", ".htm", ".xhtml"}
MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdown", ".mkd"}
# Everything else (.txt, .text, no extension, .json, .csv, ...) falls back to
# plain text, which is also a safe default for formats we don't special-case.


class ExtractionError(RuntimeError):
    """Raised for any unrecoverable error in the extraction pipeline."""


# --------------------------------------------------------------------------
# Document loading / type detection
# --------------------------------------------------------------------------

def detect_file_type(path: Path) -> str:
    """Classify a file as 'html', 'markdown', or 'text' based on its extension."""
    ext = path.suffix.lower()
    if ext in HTML_EXTENSIONS:
        return "html"
    if ext in MARKDOWN_EXTENSIONS:
        return "markdown"
    return "text"


# Tags whose *content* (not just the wrapper) carries no document text and
# should be removed entirely before conversion. Note this is different from
# markdownify's own `strip` option, which only unwraps a tag and keeps its
# inner text -- not what we want for <script>/<style>/<head> noise.
_NON_CONTENT_TAGS = ["script", "style", "noscript", "head", "template"]


def convert_html_to_markdown(html: str) -> str:
    """
    Convert HTML to Markdown, preserving as much structured content as
    possible (headings, lists, tables, links, emphasis, inline/code blocks,
    images' alt text). Script, style, and other non-content tags are removed
    entirely first so their raw text doesn't leak into the output.
    """
    if _html_to_markdown is None or BeautifulSoup is None:
        raise ExtractionError(
            "Converting HTML requires the 'markdownify' and 'beautifulsoup4' "
            "packages.\nInstall them with: pip install markdownify beautifulsoup4"
        )

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_NON_CONTENT_TAGS):
        tag.decompose()

    # Also drop HTML comments, which sometimes contain large blocks of
    # unrelated markup (e.g. old IE conditional comments) with no document value.
    for comment in soup.find_all(string=lambda s: s.__class__.__name__ == "Comment"):
        comment.extract()

    markdown = _html_to_markdown(
        str(soup),
        heading_style="ATX",   # '# Heading' style, clearer for an LLM to parse
        bullets="-",
    )

    # Markdownify often leaves long runs of blank lines from nested block
    # elements; collapse them for readability without touching real content.
    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()
    return markdown


def load_document(path: Path) -> str:
    """Read a file and return its content as Markdown/plain text ready for extraction."""
    file_type = detect_file_type(path)
    raw = path.read_text(encoding="utf-8", errors="replace")

    if file_type == "html":
        LOG.info("Detected HTML input (%s) — converting to Markdown.", path.suffix)
        content = convert_html_to_markdown(raw)
    elif file_type == "markdown":
        LOG.info("Detected Markdown input (%s) — using as-is.", path.suffix)
        content = raw
    else:
        LOG.info("Detected plain text input (%s) — using as-is.", path.suffix or "<no extension>")
        content = raw

    if len(content) > LARGE_DOCUMENT_WARNING_CHARS:
        LOG.warning(
            "Document is very large (%d characters). It may exceed the "
            "model's context window or produce a slow/expensive request. "
            "Consider splitting it into smaller pieces.",
            len(content),
        )

    return content


# --------------------------------------------------------------------------
# Schema loading
# --------------------------------------------------------------------------

def load_schema(schema_arg: str) -> Dict[str, Any]:
    """
    Load a JSON Schema from either a file path or a raw JSON string passed
    directly on the command line.
    """
    schema_path = Path(schema_arg)
    if schema_path.is_file():
        LOG.info("Loading schema from file: %s", schema_path)
        text = schema_path.read_text(encoding="utf-8")
    else:
        LOG.info("Treating schema argument as an inline JSON string.")
        text = schema_arg

    try:
        schema = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExtractionError(
            f"--schema is neither a readable file path nor valid JSON: {exc}"
        ) from exc

    if not isinstance(schema, dict):
        raise ExtractionError("Schema must be a JSON object (a JSON Schema document).")

    if schema.get("type") == "object" and "additionalProperties" not in schema:
        LOG.warning(
            "Schema's top-level object does not set \"additionalProperties\". "
            "Consider setting it to false for the tightest possible extraction."
        )

    return schema


# --------------------------------------------------------------------------
# Claude extraction call
# --------------------------------------------------------------------------

def build_extraction_prompt(document_text: str) -> str:
    return (
        "You are a precise data-extraction engine. Extract structured data "
        "from the document below, following the JSON schema configured for "
        "your response.\n\n"
        "Rules:\n"
        "- Only use information explicitly present in the document below.\n"
        "- If a field's value cannot be found, use null (or an empty "
        "string/array, whichever fits the field's type) rather than "
        "guessing or inventing data.\n"
        "- Do not infer values beyond what the text supports.\n\n"
        "DOCUMENT:\n"
        "-----\n"
        f"{document_text}\n"
        "-----\n"
    )


def extract_structured_data(
    document_text: str,
    schema: Dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send the document to Claude and return structured data matching `schema`,
    using the Claude API's structured outputs feature (output_config.format)
    to guarantee schema-valid JSON.
    """
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    prompt = build_extraction_prompt(document_text)

    try:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": schema,
                }
            },
        )
    except anthropic.APIStatusError as exc:
        raise ExtractionError(f"Anthropic API returned an error: {exc}") from exc
    except anthropic.APIConnectionError as exc:
        raise ExtractionError(f"Could not reach the Anthropic API: {exc}") from exc

    if response.stop_reason == "refusal":
        raise ExtractionError(
            "Claude declined to extract data from this document for safety reasons."
        )
    if response.stop_reason == "max_tokens":
        raise ExtractionError(
            "The response was truncated before the JSON was complete "
            "(stop_reason=max_tokens). Re-run with a higher --max-tokens value."
        )

    text_block = next((b for b in response.content if getattr(b, "type", None) == "text"), None)
    if text_block is None:
        raise ExtractionError("Claude returned no text content to parse.")

    try:
        return json.loads(text_block.text)
    except json.JSONDecodeError as exc:
        raise ExtractionError(
            f"Failed to parse the JSON returned by Claude: {exc}\n"
            f"Raw output:\n{text_block.text}"
        ) from exc


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="extract_structured_data.py",
        description=(
            "Extract structured JSON data from an HTML, Markdown, or plain-text "
            "document using the Claude API."
        ),
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to the source document (.html/.htm, .md/.markdown, .txt, etc.)",
    )
    parser.add_argument(
        "schema",
        help="Path to a JSON Schema file, or a raw JSON Schema string.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Write the resulting JSON to this file instead of stdout.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Claude model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum output tokens (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--api-key",
        help="Anthropic API key. Defaults to the ANTHROPIC_API_KEY environment variable.",
    )
    parser.add_argument(
        "--save-markdown",
        type=Path,
        help="If the input is HTML, also save the converted Markdown to this path.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose (INFO-level) logging to stderr.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    if not args.input_file.is_file():
        LOG.error("Input file not found: %s", args.input_file)
        return 1

    try:
        document_text = load_document(args.input_file)

        if args.save_markdown and detect_file_type(args.input_file) == "html":
            args.save_markdown.write_text(document_text, encoding="utf-8")
            LOG.info("Saved converted Markdown to %s", args.save_markdown)

        schema = load_schema(args.schema)

        LOG.info("Calling Claude model '%s' to extract structured data ...", args.model)
        result = extract_structured_data(
            document_text,
            schema,
            model=args.model,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
        )
    except ExtractionError as exc:
        LOG.error(str(exc))
        return 1

    output_json = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(output_json, encoding="utf-8")
        LOG.info("Wrote structured output to %s", args.output)
    else:
        print(output_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
