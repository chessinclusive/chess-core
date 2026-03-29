import re
import json
from html import unescape
from typing import Any, Dict, List, Optional, Tuple


GAME_START_RE = re.compile(
    r'(<p\b[^>]*>\s*'
    r'(?:<a\s+name="[^"]*"></a>\s*)?'
    r'(\d{1,3})\s*[:\.]\s*'          # <-- accept "101:" OR "101."
    r'(?:&nbsp;|\s)*.*?'
    r'<b>\s*([^<]+?)\s*</b>)',       # important move
    flags=re.IGNORECASE | re.DOTALL
)


HEADER_RE = re.compile(r"<b>\s*([^<]+?\d{4})\s*</b>", flags=re.IGNORECASE | re.DOTALL)


def normalize_castling(san: str) -> str:
    # Some pages use 0-0 / 0-0-0, normalize to O-O / O-O-O
    return (
        san.replace("0-0-0", "O-O-O")
           .replace("0-0", "O-O")
    )

def parse_header_line(header: str) -> Dict[str, Any]:
    """
    Example: 'Tal - NN, simul Stuttgart 1958'
             'Ostapenko - Kurkin, USSR 1970'
             'Gomes - Neto, Rio de Janeiro 1942'
    Returns players + event/site/year as best-effort.
    """
    header = header.strip()
    m = re.match(r"^(.*?)\s*-\s*(.*?),\s*(.*?)\s+(\d{4})\s*$", header)
    if not m:
        # fallback: try without comma section
        m2 = re.match(r"^(.*?)\s*-\s*(.*?)\s+(\d{4})\s*$", header)
        if not m2:
            return {
                "players": {"white": None, "black": None},
                "event": None,
                "site": None,
                "year": None,
            }
        white, black, year = m2.group(1), m2.group(2), int(m2.group(3))
        return {"players": {"white": white.strip(), "black": black.strip()}, "event": None, "site": None, "year": year}

    white, black, middle, year = m.group(1), m.group(2), m.group(3), int(m.group(4))

    # Heuristic: if middle starts with "simul " => event="simul", site=rest
    middle = middle.strip()
    event = None
    site = None

    simul_match = re.match(r"^(simul)\s+(.*)$", middle, flags=re.IGNORECASE)
    if simul_match:
        event = simul_match.group(1)
        site = simul_match.group(2).strip()
    else:
        # If middle is all-caps-ish (USSR) treat as event, else site.
        if re.fullmatch(r"[A-Z0-9 .'-]+", middle) and len(middle) <= 12:
            event = middle
            site = None
        else:
            event = None
            site = middle

    return {
        "players": {"white": white.strip(), "black": black.strip()},
        "event": event,
        "site": site,
        "year": year,
    }

def infer_result(termination_text: str) -> Tuple[str, Optional[str]]:
    """
    Uses the trailing line text like:
      'and Black resigned.'
      'and White resigned'
      'draw'
      'mate'
    Returns (result, termination)
    """
    t = termination_text.strip().lower()

    if "draw" in t:
        return "1/2-1/2", "Draw"
    if "mate" in t or "checkmate" in t or "#" in t:
        # Determine winner is hard; but in Krabbé text, 'mate' appears at end of line after Black's move,
        # so it implies Black delivered mate: 0-1.
        return "0-1", "Checkmate"
    if "black resigned" in t:
        return "1-0", "Black resigned"
    if "white resigned" in t:
        return "0-1", "White resigned"

    # default unknown
    return "*", None

def parse_most_important(move_label: str):
    """
    Accepts:
      '9.Nxe5' , '12...0-0-0', '17...Rxf2', '14...Rg8'
    """
    move_label = normalize_castling(move_label.strip())
    m = re.match(r"^(\d+)\.(\.\.)?\s*(.+)$", move_label)
    if not m:
        return {"move_number": None, "side": None, "san": None}
    return {
        "move_number": int(m.group(1)),
        "side": "black" if m.group(2) else "white",
        "san": m.group(3).strip(),
    }

def extract_moves_text(block: str) -> Tuple[str, str]:
    """
    Returns (moves_text, tail_text_after_moves).
    block contains: '<br>1.e4 c5 ... and Black resigned.'
    We want the chunk starting from '1.' up to end.
    """
    # Find first '1.' occurrence after <br>
    m = re.search(r"\b1\.", block)
    if not m:
        return "", block
    moves_and_tail = block[m.start():]

    # Remove HTML tags but keep spacing
    text = re.sub(r"<[^>]+>", " ", moves_and_tail)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text).strip()

    return text, text

def tokenize_san_from_text(moves_text: str) -> Tuple[List[Dict[str, Any]], str]:
    """
    Converts:
      '1.e4 c5 2.Nf3 d6 ... 18.fxg7 and Black resigned.'
    into move-pairs list of {move, white, black}.
    Returns (move_pairs, tail_termination_text)
    """
    # Split off termination trailing phrase (everything after last move token)
    # We'll detect common endings.
    term_match = re.search(r"\b(and\s+Black\s+resigned\.?|and\s+White\s+resigned\.?|draw\.?|mate\.?|checkmate\.?)\s*$",
                           moves_text, flags=re.IGNORECASE)
    termination_text = ""
    core = moves_text
    if term_match:
        termination_text = term_match.group(0)
        core = moves_text[:term_match.start()].strip()

    # Remove red-font move wrappers already stripped by tag removal; core still contains move numbers like '12.h4'
    # Extract per move number:
    # pattern:  <n>.<white> <black?>  repeated
    pairs: List[Dict[str, Any]] = []
    for m in re.finditer(r"(\d+)\.([^\s]+)(?:\s+([^\s]+))?", core):
        move_no = int(m.group(1))
        w = m.group(2)
        b = m.group(3) if m.group(3) else None

        # SAN cleanup: sometimes '1.' has '1.' then 'e4' etc; already captured.
        pairs.append({"move": move_no, "white": w, "black": b})

    return pairs, termination_text

# def extract_games_from_html(html: str) -> List[Dict[str, Any]]:
#     html = unescape(html)

#     # Each game begins with something like:
#     # '110.&nbsp;&nbsp; <b>16.gxf6</b> ... <b>Tal - NN, simul Stuttgart 1958</b> <br>1.e4 ...'
#     # We'll capture blocks from "110." down to next "<hr" or end.
#     blocks = re.split(r"<hr[^>]*>", html, flags=re.IGNORECASE)

#     games: List[Dict[str, Any]] = []
#     for idx, block in enumerate(blocks):
#         print(f"Processing block {idx+1}/{len(blocks)}")
#         block_text = re.sub(r"\s+", " ", block).strip()
#         if not block_text:
#             continue
        
#         print(f"  Block text preview: {block_text}...")
#         # Find game id and most important move (the bold immediately after id)
#         id_move = re.search(r"(\d{3})\.\s*&nbsp;.*?<b>\s*([^<]+)\s*</b>", block_text, flags=re.IGNORECASE)
#         print(f"  Found id/move: {id_move.group(1) if id_move else 'N/A'} / {id_move.group(2).strip() if id_move else 'N/A'}")
        
#         if not id_move:
#             continue

#         game_id = int(id_move.group(1))
#         important_raw = id_move.group(2).strip()

#         # Find header line (players/site/year) inside <b>...</b> following the gif, typically:
#         header_m = re.search(r"<b>\s*([^<]+?\d{4})\s*</b>", block, flags=re.IGNORECASE)
#         if not header_m:
#             continue
#         header_line = re.sub(r"\s+", " ", header_m.group(1)).strip()

#         header_info = parse_header_line(header_line)
#         important = parse_most_important(important_raw)

#         moves_text, _ = extract_moves_text(block)
#         move_pairs, termination_text = tokenize_san_from_text(moves_text)
#         result, termination = infer_result(termination_text)

#         game_obj: Dict[str, Any] = {
#             "id": game_id,
#             "players": header_info["players"],
#             "event": header_info.get("event"),
#             "site": header_info.get("site"),
#             "year": header_info.get("year"),
#             "result": result,
#             "termination": termination,
#             "most_important_move": important,
#             "moves": move_pairs,
#         }
#         games.append(game_obj)

#         import sys
#         sys.exit(0)  # stop after first block for testing

#     # Sort descending by id (110..101)
#     games.sort(key=lambda g: g["id"], reverse=True)
#     return games


def split_into_game_blocks(html: str):
    """
    Returns list of (game_id, important_move_raw, block_html)
    Each block starts at '<p>XX.' and ends right before next '<p>YY.'.
    """
    html = unescape(html)
    matches = list(GAME_START_RE.finditer(html))
    blocks = []

    for i, m in enumerate(matches):
        start = m.start(1)
        end = matches[i + 1].start(1) if i + 1 < len(matches) else len(html)
        game_id = int(m.group(2))
        important_move_raw = m.group(3).strip()
        block_html = html[start:end]
        blocks.append((game_id, important_move_raw, block_html))

    return blocks


def extract_games_from_html(html: str):
    """
    Uses your existing:
      - parse_header_line()
      - infer_result()
      - tokenize_san_from_text()
    but replaces the fragile block splitting.
    """
    html = unescape(html)
    games = []

    for game_id, important_raw, block in split_into_game_blocks(html):
        # header line: 'Kasparov - Shirov, Horgen 1994'
        header_m = HEADER_RE.search(block)
        if not header_m:
            continue
        header_line = re.sub(r"\s+", " ", header_m.group(1)).strip()

        header_info = parse_header_line(header_line)
        important = parse_most_important(important_raw)

        # Extract moves text from first "1."
        moves_text, _ = extract_moves_text(block)

        # Normalize castling tokens in the moves text too
        moves_text = normalize_castling(moves_text)

        move_pairs, termination_text = tokenize_san_from_text(moves_text)
        result, termination = infer_result(termination_text)

        games.append({
            "id": game_id,
            "players": header_info["players"],
            "event": header_info.get("event"),
            "site": header_info.get("site"),
            "year": header_info.get("year"),
            "result": result,
            "termination": termination,
            "most_important_move": important,
            "moves": move_pairs,
        })

    games.sort(key=lambda g: g["id"], reverse=True)
    return games

if __name__ == "__main__":
    import os
    import json
    from pathlib import Path

    # ---- CONFIG ----
    input_folder = Path("/Users/rooster-snake/Documents/kaurai/chess-core/data/raw/110_games_krabbe")      # folder containing .htm/.html files
    output_folder = Path("/Users/rooster-snake/Documents/kaurai/chess-core/data/clean")   # folder to write .json outputs
    output_folder.mkdir(parents=True, exist_ok=True)

    # Read all .html/.htm files (non-recursive; change to rglob if you want recursion)
    html_files = sorted(
        list(input_folder.glob("*.html")) + list(input_folder.glob("*.htm"))
    )

    if not html_files:
        raise FileNotFoundError(f"No .html/.htm files found in: {input_folder}")

    for html_path in html_files:
        # Load HTML (Tim Krabbé pages are often windows-1252)
        html = html_path.read_text(encoding="windows-1252", errors="ignore")

        # Extract games from this HTML file
        games = extract_games_from_html(html)

        # Output JSON file (same base name)
        out_path = output_folder / f"{html_path.stem}.json"
        out_path.write_text(
            json.dumps(games, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        print(f"[OK] {html_path.name}: wrote {len(games)} games -> {out_path}")

