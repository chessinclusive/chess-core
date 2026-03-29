"""
Extract chess puzzle answers from PDF using Azure OpenAI GPT-5.3.

This script:
1. Loads pages 308-320 from the chess puzzle book PDF
2. Converts each page to an image
3. Sends the image to Azure OpenAI GPT-5.3 for content extraction
4. Extracts 10-15 puzzle answers per page with metadata
"""

import os
import json
import base64
from pathlib import Path

import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import AzureOpenAI


# Configuration
PDF_PATH = Path(__file__).parent.parent / "data" / "puzzle_book" / "The Complete Chess Workout - Train your brain with 1200 puzzles!.pdf"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "puzzle_book" / "extracted_answers.json"
START_PAGE = 308
END_PAGE = 320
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


def extract_answers_from_page(
    client: AzureOpenAI,
    image_base64: str,
    page_number: int,
    model: str = "gpt-5.3-chat"
) -> list[dict]:
    """Extract chess puzzle answers from a page image using Azure OpenAI."""

    prompt = f"""You are analyzing page {page_number} from a chess puzzle book.
This page contains answers/solutions to chess puzzles. Each answer entry typically includes:
- A game/puzzle number
- Player names (e.g., "White: Fischer, Black: Spassky" or "Fischer-Spassky")
- The solution moves in chess notation (may include variations, comments, and examples)

For each puzzle answer on this page, extract the following information:
1. game_number: The puzzle number (e.g., "123" or "1234")
2. players: The player names as shown (format may vary)
3. raw_answer: The COMPLETE raw answer exactly as written in the PDF, including all chess notations, variations in parentheses, comments, alternative lines, and any explanatory text
4. curated_answer: ONLY the main line chess notation moves (e.g., "1.Qxh7+ Kxh7 2.Rh3#"), excluding variations, comments, and examples

Return your response as a JSON array with one object for each puzzle answer on the page, in order from top to bottom.

Each object should have this exact structure:
{{
    "game_number": "<puzzle number>",
    "players": "<player names as shown>",
    "raw_answer": "<complete raw answer with all notations, variations, and comments>",
    "curated_answer": "<only the main line moves in chess notation>"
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
        max_completion_tokens=8192
    )

    response_text = response.choices[0].message.content.strip()

    # Parse JSON from response
    # Handle potential markdown code blocks
    if response_text.startswith("```"):
        # Remove markdown code block markers
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

    try:
        answers = json.loads(response_text)
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse JSON for page {page_number}: {e}")
        print(f"Response was: {response_text[:500]}...")
        answers = []

    return answers


def load_existing_data(output_path: Path) -> dict:
    """Load existing data from output file if it exists."""
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"metadata": {}, "answers": []}


def save_data(output_path: Path, data: dict) -> None:
    """Save data to output file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def extract_all_answers(
    pdf_path: Path = PDF_PATH,
    start_page: int = START_PAGE,
    end_page: int = END_PAGE,
    model: str = MODEL_NAME,
    output_path: Path = OUTPUT_PATH
) -> dict:
    """Extract all chess puzzle answers from the specified page range."""

    client = get_azure_client()

    # Load existing data to resume from where we left off
    existing_data = load_existing_data(output_path)
    all_answers = existing_data.get("answers", [])

    # Find pages already processed
    processed_pages = set(ans.get("source_page") for ans in all_answers)

    print(f"Extracting answers from pages {start_page} to {end_page}...")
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

        # Extract answers using Azure OpenAI
        answers = extract_answers_from_page(client, image_base64, page_num, model)

        # Add page number to each answer for reference
        for i, ans in enumerate(answers):
            ans["source_page"] = page_num
            ans["answer_index"] = i + 1
            all_answers.append(ans)

        print(f"  Extracted {len(answers)} answers from page {page_num}")

        # Save after each page
        result = {
            "metadata": {
                "source_pdf": str(pdf_path),
                "page_range": f"{start_page}-{end_page}",
                "total_pages": end_page - start_page + 1,
                "total_answers": len(all_answers)
            },
            "answers": all_answers
        }
        save_data(output_path, result)
        print(f"  Saved progress to {output_path}")

    result = {
        "metadata": {
            "source_pdf": str(pdf_path),
            "page_range": f"{start_page}-{end_page}",
            "total_pages": end_page - start_page + 1,
            "total_answers": len(all_answers)
        },
        "answers": all_answers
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
        print("\nPlease set the following environment variables in .env:")
        print("  AZURE_OPENAI_API_KEY='your-api-key'")
        print("  AZURE_OPENAI_ENDPOINT='https://your-resource.cognitiveservices.azure.com/'")
        return 1

    # Check if PDF exists
    if not PDF_PATH.exists():
        print(f"Error: PDF file not found at {PDF_PATH}")
        return 1

    # Extract answers (saves incrementally after each page)
    result = extract_all_answers(output_path=OUTPUT_PATH)

    print(f"\n{'='*50}")
    print(f"Extraction complete!")
    print(f"Total answers extracted: {result['metadata']['total_answers']}")
    print(f"Results saved to: {OUTPUT_PATH}")

    return 0


if __name__ == "__main__":
    exit(main())
