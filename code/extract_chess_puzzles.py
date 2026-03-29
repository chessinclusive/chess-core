"""
Extract chess puzzle positions from PDF using Azure OpenAI GPT-5.3.

This script:
1. Loads pages 193-212 from the chess puzzle book PDF
2. Converts each page to an image
3. Sends the image to Azure OpenAI GPT-5.3 for content extraction
4. Extracts 6 chess positions per page with metadata
"""

import os
import json
import base64
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import AzureOpenAI


# Configuration
PDF_PATH = Path(__file__).parent.parent / "data" / "puzzle_book" / "The Complete Chess Workout - Train your brain with 1200 puzzles!.pdf"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "puzzle_book" / "extracted_puzzles.json"
START_PAGE = 193
END_PAGE = 212
POSITIONS_PER_PAGE = 6
MODEL_NAME = "gpt-5.3-chat"

def get_azure_client() -> AzureOpenAI:
    """Initialize Azure OpenAI client."""
    return AzureOpenAI(
        api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
    )


def pdf_page_to_base64(pdf_path: Path, page_number: int, dpi: int = 200) -> str:
    """Convert a PDF page to a base64-encoded PNG image."""
    doc = fitz.open(pdf_path)
    # PyMuPDF uses 0-based indexing
    page = doc.load_page(page_number - 1)

    # Render page to image with specified DPI
    zoom = dpi / 72  # 72 is the default DPI
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix)

    # Convert to PNG bytes
    png_bytes = pix.tobytes("png")
    doc.close()

    return base64.b64encode(png_bytes).decode("utf-8")


def extract_positions_from_page(
    client: AzureOpenAI,
    image_base64: str,
    page_number: int,
    model: str = "gpt-5.3"
) -> list[dict]:
    """Extract chess positions from a page image using Azure OpenAI."""

    prompt = f"""You are analyzing page {page_number} from a chess puzzle book.
This page contains exactly 6 chess board diagrams with puzzle positions.

For each of the 6 chess positions on this page, extract the following information:
1. game number: The three or four digit number associated with the position (e.g. "123" or "1234") 
2. position: The chess position in FEN notation (Forsyth-Edwards Notation). Analyze the board carefully to determine piece placement.
3. white_player: The name of the white player (if shown)
4. black_player: The name of the black player (if shown)
5. tournament_year: The tournament name and/or year (if shown)
6. play: Which side is to move - either "white" or "black" (look for indicators like "White to play" or "Black to play")

Return your response as a JSON array with exactly 6 objects, one for each position on the page, in order from top-left to bottom-right (reading order: top row left to right, then bottom row left to right).

Each object should have this exact structure:
{{
    "game_number": "<game number>",
    "position": "<FEN notation>",
    "white_player": "<player name or empty string if not shown>",
    "black_player": "<player name or empty string if not shown>",
    "tournament_year": "<tournament and/or year or empty string if not shown>",
    "play": "<white or black>"
}}

Return ONLY the JSON array, no other text."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ],
        max_completion_tokens=4096
    )

    response_text = response.choices[0].message.content.strip()

    # Parse JSON from response
    # Handle potential markdown code blocks
    if response_text.startswith("```"):
        # Remove markdown code block markers
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

    try:
        positions = json.loads(response_text)
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse JSON for page {page_number}: {e}")
        print(f"Response was: {response_text[:500]}...")
        positions = []

    return positions


def extract_positions_with_retry(
    client: AzureOpenAI,
    image_base64: str,
    page_number: int,
    model: str,
    expected_count: int = POSITIONS_PER_PAGE
) -> list[dict]:
    """Extract positions with retry logic. Returns placeholders if both attempts fail."""

    # First attempt
    positions = extract_positions_from_page(client, image_base64, page_number, model)

    if len(positions) == expected_count:
        return positions

    # First attempt failed or incomplete - retry
    print(f"  First attempt returned {len(positions)} positions (expected {expected_count}), retrying...")
    positions = extract_positions_from_page(client, image_base64, page_number, model)

    if len(positions) == expected_count:
        return positions

    # Second attempt also failed - create placeholders for missing positions
    print(f"  Second attempt returned {len(positions)} positions, filling missing with placeholders...")

    # If we got some positions, keep them and fill the rest
    # If we got none, create all placeholders
    if len(positions) < expected_count:
        existing_indices = {p.get("position_index", i + 1) for i, p in enumerate(positions)}
        for i in range(1, expected_count + 1):
            if i not in existing_indices:
                placeholder = {
                    "game_number": "",
                    "position": "",
                    "white_player": "",
                    "black_player": "",
                    "tournament_year": "",
                    "play": "",
                    "extraction_failed": True
                }
                positions.append(placeholder)

    return positions[:expected_count]


def load_existing_data(output_path: Path) -> dict:
    """Load existing data from output file if it exists."""
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"metadata": {}, "positions": []}


def save_data(output_path: Path, data: dict) -> None:
    """Save data to output file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def extract_all_puzzles(
    pdf_path: Path = PDF_PATH,
    start_page: int = START_PAGE,
    end_page: int = END_PAGE,
    model: str = "gpt-5.3",
    output_path: Path = OUTPUT_PATH
) -> dict:
    """Extract all chess puzzles from the specified page range."""

    client = get_azure_client()

    # Load existing data to resume from where we left off
    existing_data = load_existing_data(output_path)
    all_positions = existing_data.get("positions", [])

    # Find pages already processed
    processed_pages = set(pos.get("source_page") for pos in all_positions)

    print(f"Extracting puzzles from pages {start_page} to {end_page}...")
    print(f"PDF: {pdf_path}")
    if processed_pages:
        print(f"Already processed pages: {sorted(processed_pages)}")

    for page_num in range(start_page, end_page + 1):
        # Skip already processed pages
        if page_num in processed_pages:
            print(f"\nSkipping page {page_num} (already processed)")
            continue

        print(f"\nProcessing page {page_num}...")

        # Convert page to base64 image
        image_base64 = pdf_page_to_base64(pdf_path, page_num)

        # Extract positions using Azure OpenAI (with retry logic)
        positions = extract_positions_with_retry(client, image_base64, page_num, model)

        # Add page number to each position for reference
        for i, pos in enumerate(positions):
            pos["source_page"] = page_num
            pos["position_index"] = i + 1
            all_positions.append(pos)

        print(f"  Extracted {len(positions)} positions from page {page_num}")

        # Save after each page
        result = {
            "metadata": {
                "source_pdf": str(pdf_path),
                "page_range": f"{start_page}-{end_page}",
                "total_pages": end_page - start_page + 1,
                "total_positions": len(all_positions),
                "expected_positions": (end_page - start_page + 1) * POSITIONS_PER_PAGE
            },
            "positions": all_positions
        }
        save_data(output_path, result)
        print(f"  Saved progress to {output_path}")

    result = {
        "metadata": {
            "source_pdf": str(pdf_path),
            "page_range": f"{start_page}-{end_page}",
            "total_pages": end_page - start_page + 1,
            "total_positions": len(all_positions),
            "expected_positions": (end_page - start_page + 1) * POSITIONS_PER_PAGE
        },
        "positions": all_positions
    }

    return result


def main():
    """Main entry point."""
    # Load environment variables from .env file
    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(env_path)

    # Check for required environment variables
    required_vars = ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"]
    missing_vars = [var for var in required_vars if not os.environ.get(var)]

    if missing_vars:
        print("Error: Missing required environment variables:")
        for var in missing_vars:
            print(f"  - {var}")
        print("\nPlease set the following environment variables:")
        print("  export AZURE_OPENAI_API_KEY='your-api-key'")
        print("  export AZURE_OPENAI_ENDPOINT='https://your-resource.openai.azure.com/'")
        print("  export AZURE_OPENAI_API_VERSION='2024-10-21'  # optional")
        return 1

    # Check if PDF exists
    if not PDF_PATH.exists():
        print(f"Error: PDF file not found at {PDF_PATH}")
        return 1

    # Extract puzzles (saves incrementally after each page)
    result = extract_all_puzzles(model=MODEL_NAME, output_path=OUTPUT_PATH)

    print(f"\n{'='*50}")
    print(f"Extraction complete!")
    print(f"Total positions extracted: {result['metadata']['total_positions']}")
    print(f"Expected positions: {result['metadata']['expected_positions']}")
    print(f"Results saved to: {OUTPUT_PATH}")

    return 0


if __name__ == "__main__":
    exit(main())
