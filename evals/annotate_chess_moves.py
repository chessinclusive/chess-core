"""
Chess Move Annotator

Annotates chess moves in natural language text with <chess_move>...</chess_move> tags.
Distinguishes between moves and square references using contextual heuristics.

Usage:
    # As a module
    from annotate_chess_moves import annotate_chess_moves
    annotated = annotate_chess_moves("White plays e4 to control d5.")
    # Output: "White plays <chess_move>e4</chess_move> to control <chess_square>d5</chess_square>."

    # From command line
    python annotate_chess_moves.py "White plays e4 to control d5."
    python annotate_chess_moves.py --file input.txt
    python annotate_chess_moves.py --moves-only  # Only annotate moves, not squares

Supported notation:
    - Pawn moves: e4, d5, exd5, e8=Q
    - Piece moves: Nf3, Bb5, Qxd8, Rad1, N1c3
    - Castling: O-O, O-O-O (also 0-0, 0-0-0)
    - Check/checkmate: +, #
    - Square references: d5, f5, e4 (when used as locations, not moves)
"""

import re
import argparse
import sys
from typing import Optional, Literal
from dataclasses import dataclass

try:
    import chess
    CHESS_AVAILABLE = True
except ImportError:
    CHESS_AVAILABLE = False


# =============================================================================
# Classification Types
# =============================================================================

@dataclass
class ChessReference:
    """A chess reference found in text."""
    text: str           # The matched text (e.g., "e4", "Nf3")
    start: int          # Start index in original text
    end: int            # End index in original text
    ref_type: Literal["move", "square", "ambiguous"]  # Classification
    confidence: float   # 0.0 to 1.0
    context: str        # Surrounding context for debugging


# =============================================================================
# Context Patterns for Classification
# =============================================================================

# Patterns that indicate a SQUARE reference (not a move)
SQUARE_INDICATORS = [
    # Direct square mentions
    r'\bsquares?\s*[\(\[]?$',           # "square X" or "squares (X"
    r'\bon\s+$',                          # "on X"
    r'\bto\s+$',                          # "to X" (when meaning location)
    r'\bfrom\s+$',                        # "from X"
    r'\bvia\s+$',                         # "via X"
    r'\bthrough\s+$',                     # "through X"
    r'\breaches?\s+$',                    # "reach X"
    r'\boccupies?\s+$',                   # "occupy X"
    r'\bcontrols?\s+$',                   # "control X"
    r'\bcontrolling\s+$',                 # "controlling X"
    r'\btargets?\s+$',                    # "target X"
    r'\btargeting\s+$',                   # "targeting X"
    r'\battacks?\s+$',                    # "attack X"
    r'\battacking\s+$',                   # "attacking X"
    r'\bdefends?\s+$',                    # "defend X"
    r'\bdefending\s+$',                   # "defending X"
    r'\bweakness\s+on\s+$',               # "weakness on X"
    r'\bweak\s+$',                        # "weak X"
    r'\bthe\s+$',                         # "the X" followed by "square"
]

# Patterns that indicate a MOVE reference
MOVE_INDICATORS = [
    # Direct move mentions
    r'\bplays?\s+$',                      # "play X" or "plays X"
    r'\bplayed\s+$',                      # "played X"
    r'\bplaying\s+$',                     # "playing X"
    r'\bmoves?\s+$',                      # "move X" (as verb)
    r'\bthe\s+move\s+$',                  # "the move X"
    r'\bafter\s+$',                       # "after X"
    r'\bbefore\s+$',                      # "before X"
    r'\bwith\s+$',                        # "with X" (as in responds with)
    r'\bresponds?\s+$',                   # "respond X"
    r'\bresponds?\s+with\s+$',            # "responds with X"
    r'\bcaptures?\s+$',                   # "capture X" (but this could be square too)
    r'\btakes?\s+$',                      # "take X"
    r'\bsacrifices?\s+$',                 # "sacrifice X"
    r'\bcontinues?\s+$',                  # "continue X"
    r'\btries?\s+$',                      # "try X"
    r'\bconsiders?\s+$',                  # "consider X"
    r'\d+\.\s*$',                         # Move number: "1. X" or "15. X"
    r'\d+\.\.\.\s*$',                     # Black move number: "1... X"
]

# Patterns after the reference that indicate SQUARE
SQUARE_INDICATORS_AFTER = [
    r'^\s*squares?',                      # "X square" or "X squares"
    r'^\s*and\s+[a-h][1-8]\b',           # "X and Y" (coordinate pair)
    r'^\s*,\s*[a-h][1-8]\b',             # "X, Y" (coordinate list)
    r'^\s*[\)\]]',                        # closing paren after "squares (X)"
    r'^\s*pawn',                          # "X pawn" (square where pawn is)
    r'^\s*file',                          # "X file" (though this is usually just letter)
    r'^\s*rank',                          # "X rank" (though this is usually just number)
]

# Patterns after the reference that indicate MOVE
MOVE_INDICATORS_AFTER = [
    r'^\s*[\!\?]+',                       # "X!" or "X??" (move annotation)
    r'^\s*is\s+(good|bad|best|forced)',   # "X is good"
    r'^\s*wins?',                         # "X wins"
    r'^\s*loses?',                        # "X loses"
    r'^\s*draws?',                        # "X draws"
    r'^\s*leads?\s+to',                   # "X leads to"
    r'^\s*gives?',                        # "X gives"
    r'^\s*threatens?',                    # "X threatens"
]


# =============================================================================
# Core Functions
# =============================================================================

def get_chess_notation_pattern() -> re.Pattern:
    """
    Returns compiled regex pattern for chess notation (moves and squares).
    """
    return re.compile(
        r'(?<![a-zA-Z])'  # Not preceded by letter
        r'('
        # Castling - always a MOVE
        r'O-O-O|O-O|0-0-0|0-0'
        r'|'
        # Piece moves - always a MOVE (Nf3, Bxe5, Rad1, etc.)
        r'[KQRBN][a-h]?[1-8]?x?[a-h][1-8]'
        r'|'
        # Pawn captures - always a MOVE (exd5, dxe8=Q)
        r'[a-h]x[a-h][1-8](?:=[QRBN])?'
        r'|'
        # Pawn push or SQUARE reference (e4, d5) - AMBIGUOUS, needs context
        r'[a-h][1-8](?:=[QRBN])?'
        r')'
        r'([+#])?'  # Optional check/mate - indicates MOVE
        r'(?![a-zA-Z])'  # Not followed by letter
    )


def classify_reference(
    text: str,
    match_text: str,
    match_start: int,
    match_end: int,
    check_symbol: str = ""
) -> ChessReference:
    """
    Classify a chess notation as a move or square reference based on context.

    Args:
        text: Full original text
        match_text: The matched notation (e.g., "e4", "Nf3")
        match_start: Start index of match
        match_end: End index of match
        check_symbol: Check/mate symbol if present ("+", "#")

    Returns:
        ChessReference with classification
    """
    # Get surrounding context
    context_before = text[max(0, match_start - 50):match_start].lower()
    context_after = text[match_end:min(len(text), match_end + 30)].lower()

    full_match = match_text + check_symbol

    # --- Definite MOVE indicators ---

    # Castling is always a move
    if match_text in ('O-O', 'O-O-O', '0-0', '0-0-0'):
        return ChessReference(full_match, match_start, match_end, "move", 1.0, context_before[-20:])

    # Piece moves are always moves (Nf3, Bxe5, etc.)
    if match_text[0] in 'KQRBN':
        return ChessReference(full_match, match_start, match_end, "move", 1.0, context_before[-20:])

    # Captures are always moves (exd5, dxe8=Q)
    if 'x' in match_text:
        return ChessReference(full_match, match_start, match_end, "move", 1.0, context_before[-20:])

    # Promotions are always moves (e8=Q)
    if '=' in match_text:
        return ChessReference(full_match, match_start, match_end, "move", 1.0, context_before[-20:])

    # Check/mate symbols indicate a move
    if check_symbol:
        return ChessReference(full_match, match_start, match_end, "move", 1.0, context_before[-20:])

    # --- Context-based classification for simple coordinates (e4, d5) ---

    confidence = 0.5  # Start neutral

    # Check for square indicators BEFORE
    for pattern in SQUARE_INDICATORS:
        if re.search(pattern, context_before, re.IGNORECASE):
            confidence -= 0.3
            break

    # Check for move indicators BEFORE
    for pattern in MOVE_INDICATORS:
        if re.search(pattern, context_before, re.IGNORECASE):
            confidence += 0.3
            break

    # Check for square indicators AFTER
    for pattern in SQUARE_INDICATORS_AFTER:
        if re.search(pattern, context_after, re.IGNORECASE):
            confidence -= 0.25
            break

    # Check for move indicators AFTER
    for pattern in MOVE_INDICATORS_AFTER:
        if re.search(pattern, context_after, re.IGNORECASE):
            confidence += 0.25
            break

    # Special case: inside parentheses after "squares" → square
    if re.search(r'squares?\s*[\(\[]\s*$', context_before, re.IGNORECASE):
        confidence -= 0.4

    # Special case: "X and Y" where both are coordinates → likely squares
    if re.search(r'^\s*and\s+[a-h][1-8]\b', context_after, re.IGNORECASE):
        confidence -= 0.3

    # Special case: preceded by "squares" in broader context
    if 'squares' in context_before or 'square' in context_before:
        confidence -= 0.2

    # Special case: move number pattern "1. e4" or "1...e5"
    if re.search(r'\d+\.+\s*$', context_before):
        confidence += 0.4

    # Clamp confidence
    confidence = max(0.0, min(1.0, confidence))

    # Classify based on confidence
    if confidence >= 0.6:
        ref_type = "move"
    elif confidence <= 0.4:
        ref_type = "square"
    else:
        ref_type = "ambiguous"

    return ChessReference(full_match, match_start, match_end, ref_type, confidence, context_before[-30:])


def extract_chess_references(text: str) -> list[ChessReference]:
    """
    Extract and classify all chess references from text.

    Returns:
        List of ChessReference objects with classifications
    """
    pattern = get_chess_notation_pattern()
    references = []

    for match in pattern.finditer(text):
        notation = match.group(1)
        check_symbol = match.group(2) or ""

        # Normalize castling
        notation = notation.replace('0-0-0', 'O-O-O').replace('0-0', 'O-O')

        ref = classify_reference(text, notation, match.start(), match.end(), check_symbol)
        references.append(ref)

    return references


def annotate_chess_moves(
    text: str,
    move_tag: str = "chess_move",
    square_tag: str = "chess_square",
    annotate_squares: bool = True,
    annotate_ambiguous_as: Literal["move", "square", "ambiguous", "skip"] = "move",
    validate: bool = False,
    board: Optional['chess.Board'] = None
) -> str:
    """
    Annotate chess moves and squares in text with XML-style tags.

    Args:
        text: Input text containing chess notation
        move_tag: XML tag for moves (default: "chess_move")
        square_tag: XML tag for squares (default: "chess_square")
        annotate_squares: Whether to annotate square references (default: True)
        annotate_ambiguous_as: How to handle ambiguous cases
        validate: If True, validate moves against board
        board: Optional chess.Board for validation

    Returns:
        Text with chess notation wrapped in appropriate tags
    """
    references = extract_chess_references(text)

    if not references:
        return text

    # Optionally validate moves
    if validate and CHESS_AVAILABLE:
        if board is None:
            board = chess.Board()
        else:
            board = board.copy()

        validated_refs = []
        for ref in references:
            if ref.ref_type == "move":
                try:
                    clean_move = ref.text.rstrip('+#')
                    chess_move = board.parse_san(clean_move)
                    validated_refs.append(ref)
                    board.push(chess_move)
                except (chess.InvalidMoveError, chess.AmbiguousMoveError, chess.IllegalMoveError):
                    # Not a valid move - might be a square reference
                    ref.ref_type = "square"
                    ref.confidence = 0.3
                    validated_refs.append(ref)
            else:
                validated_refs.append(ref)
        references = validated_refs

    # Build annotated text (process from end to preserve indices)
    result = text
    for ref in reversed(references):
        tag = None

        if ref.ref_type == "move":
            tag = move_tag
        elif ref.ref_type == "square" and annotate_squares:
            tag = square_tag
        elif ref.ref_type == "ambiguous":
            if annotate_ambiguous_as == "move":
                tag = move_tag
            elif annotate_ambiguous_as == "square" and annotate_squares:
                tag = square_tag
            elif annotate_ambiguous_as == "ambiguous":
                tag = "chess_ambiguous"
            # else skip

        if tag:
            original = result[ref.start:ref.end]
            annotated = f"<{tag}>{original}</{tag}>"
            result = result[:ref.start] + annotated + result[ref.end:]

    return result


def extract_annotated_moves(text: str, tag_name: str = "chess_move") -> list[str]:
    """Extract moves from annotated text."""
    pattern = re.compile(f'<{tag_name}>([^<]+)</{tag_name}>')
    return pattern.findall(text)


def extract_annotated_squares(text: str, tag_name: str = "chess_square") -> list[str]:
    """Extract squares from annotated text."""
    pattern = re.compile(f'<{tag_name}>([^<]+)</{tag_name}>')
    return pattern.findall(text)


def remove_annotations(text: str) -> str:
    """Remove all chess annotations from text, keeping the content."""
    pattern = re.compile(r'<chess_(?:move|square|ambiguous)>([^<]+)</chess_(?:move|square|ambiguous)>')
    return pattern.sub(r'\1', text)


# =============================================================================
# Command Line Interface
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Annotate chess moves and squares in natural language text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python annotate_chess_moves.py "White plays e4 to control d5."
  python annotate_chess_moves.py --moves-only "Control the d5 square with e4."
  python annotate_chess_moves.py --file explanation.txt
  python annotate_chess_moves.py --debug "The squares d5 and e4 are key."
        """
    )

    parser.add_argument("text", nargs="?", help="Text to annotate")
    parser.add_argument("--file", "-f", help="Read text from file")
    parser.add_argument("--stdin", action="store_true", help="Read from stdin")
    parser.add_argument("--moves-only", action="store_true", help="Only annotate moves, not squares")
    parser.add_argument("--move-tag", default="chess_move", help="Tag for moves")
    parser.add_argument("--square-tag", default="chess_square", help="Tag for squares")
    parser.add_argument("--validate", "-v", action="store_true", help="Validate moves against board")
    parser.add_argument("--debug", action="store_true", help="Show classification details")
    parser.add_argument("--extract", "-e", action="store_true", help="Extract references only")

    args = parser.parse_args()

    # Get input
    if args.stdin:
        text = sys.stdin.read()
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        parser.print_help()
        return 1

    # Debug mode: show classifications
    if args.debug:
        refs = extract_chess_references(text)
        print("Classifications:")
        for ref in refs:
            print(f"  '{ref.text}' -> {ref.ref_type} (confidence: {ref.confidence:.2f})")
            print(f"    Context: ...{ref.context}")
        print()

    # Extract mode
    if args.extract:
        refs = extract_chess_references(text)
        for ref in refs:
            print(f"{ref.text}\t{ref.ref_type}\t{ref.confidence:.2f}")
        return 0

    # Annotate
    result = annotate_chess_moves(
        text,
        move_tag=args.move_tag,
        square_tag=args.square_tag,
        annotate_squares=not args.moves_only,
        validate=args.validate
    )
    print(result)

    return 0


# =============================================================================
# Demo Mode
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(main())

    # Demo
    print("=" * 70)
    print("Chess Move Annotator - Demo (with Square Detection)")
    print("=" * 70)

    examples = [
        "This move places a pawn in the center to control key squares (d5 and f5) and opens lines for the queen and bishop.",
        "White plays e4 to control the d5 square and prepare Nf3.",
        "After 1. e4 e5 2. Nf3 Nc6 3. Bb5, White attacks the e5 pawn indirectly.",
        "The knight on f3 controls the key squares e5 and d4.",
        "Black responds with Nf6 to attack the e4 pawn.",
        "The d5 and e4 squares are central and very important.",
        "Play Qxf7+ and if Kxf7 then Bc4+ wins.",
    ]

    for text in examples:
        print(f"\nInput: {text}")

        refs = extract_chess_references(text)
        print("Classifications:")
        for ref in refs:
            print(f"  {ref.text:8} -> {ref.ref_type:10} (confidence: {ref.confidence:.2f})")

        annotated = annotate_chess_moves(text)
        print(f"Annotated: {annotated}")
        print("-" * 70)
