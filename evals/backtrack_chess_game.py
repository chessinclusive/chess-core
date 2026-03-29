"""
Backtrack Chess Game Evaluation

This evaluation tests an LLM's ability to generate a sequence of chess moves
that results in a given target FEN position.

Task: Given a FEN position, generate moves (for both white and black) that
lead from the starting position to the target FEN.

Dataset: 110games (The 110 Most Fantastic Moves Ever Played)
- Extracts FEN positions at the "most important move" from each game
- Model must reconstruct a valid path to reach that position

Scoring (all deterministic, no LLM judge needed):
1. Validity Score (0-1): Are all predicted moves legal?
2. Position Match Score (0-1): Does the final position match the target FEN?
3. Simplicity Score (0-1): Efficiency of move count (fewer moves = higher score)
4. Piece Accuracy Score (0-1): What percentage of pieces are correctly placed?

Usage:
    python backtrack_chess_game.py --test
    python backtrack_chess_game.py --predictor azure:gpt-5.3-chat
    python backtrack_chess_game.py --limit 10
"""

import os
import re
import json
import glob
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import chess
from dotenv import load_dotenv

from ai import (
    get_model,
    GenerationConfig,
    get_predictor_models,
    print_model_status
)


# Configuration
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "evals" / "results" / "backtrack"

# Dataset path - 110games ONLY
GAMES_110_DIR = DATA_DIR / "110_games_krabbe" / "clean"

# Scoring constants
MAX_REASONABLE_MOVES = 80  # Maximum moves for simplicity scoring


@dataclass
class BacktrackSample:
    """A single backtrack evaluation sample."""
    sample_id: str
    target_fen: str
    move_number: int  # Move number where FEN was extracted
    side_to_move: str  # "white" or "black"
    metadata: dict = field(default_factory=dict)


@dataclass
class BacktrackScores:
    """Scores for a backtrack prediction."""
    validity_score: float  # 0-1: Are all moves legal?
    position_match_score: float  # 0-1: Does final position match target?
    simplicity_score: float  # 0-1: Efficiency of move count
    piece_accuracy_score: float  # 0-1: Percentage of pieces correctly placed

    # Additional details
    total_moves: int
    legal_moves: int
    illegal_moves: int
    final_fen: str
    error_message: str = ""


@dataclass
class BacktrackResult:
    """Result of evaluating a single backtrack sample."""
    sample: BacktrackSample
    prediction: str
    parsed_moves: list
    scores: BacktrackScores
    predictor_model: str = ""


# =============================================================================
# Data Loader - 110games Dataset
# =============================================================================

def load_110games() -> list[BacktrackSample]:
    """
    Load FEN positions from the 110games dataset.

    For each game, extracts the FEN position at the "most important move"
    by replaying the game up to that point.
    """
    samples = []
    json_files = glob.glob(str(GAMES_110_DIR / "*.json"))

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            games = json.load(f)

        for game in games:
            game_id = game.get("id", "unknown")
            most_important = game.get("most_important_move", {})
            move_number = most_important.get("move_number", 0)
            side = most_important.get("side", "white")
            moves = game.get("moves", [])

            if not moves or move_number == 0:
                continue

            # Replay the game to get FEN at the important move position
            target_fen = _get_fen_at_position(moves, move_number, side)

            if not target_fen:
                continue

            samples.append(BacktrackSample(
                sample_id=str(game_id),
                target_fen=target_fen,
                move_number=move_number,
                side_to_move=side,
                metadata={
                    "players": game.get("players", {}),
                    "event": game.get("event", ""),
                    "site": game.get("site", ""),
                    "year": game.get("year", ""),
                    "important_move_san": most_important.get("san", "")
                }
            ))

    return samples


def _get_fen_at_position(moves: list, move_number: int, side: str) -> Optional[str]:
    """
    Replay moves to get FEN position just before the important move.

    Args:
        moves: List of move dicts with 'move', 'white', 'black' keys
        move_number: The move number where the important move occurs
        side: "white" or "black" - which side makes the important move

    Returns:
        FEN string at the position, or None if replay fails
    """
    board = chess.Board()

    try:
        for m in moves:
            current_move_num = m.get("move", 0)

            if current_move_num > move_number:
                break

            if current_move_num == move_number:
                # If it's white's important move, we want position before white moves
                if side == "white":
                    break
                else:
                    # If it's black's important move, play white's move first
                    white_move = m.get("white", "")
                    if white_move:
                        board.push_san(white_move)
                    break

            # Play both white and black moves for previous move numbers
            white_move = m.get("white", "")
            black_move = m.get("black", "")

            if white_move:
                board.push_san(white_move)
            if black_move:
                board.push_san(black_move)

        return board.fen()

    except (chess.InvalidMoveError, chess.AmbiguousMoveError, ValueError) as e:
        return None


# =============================================================================
# Move Parsing - Strict SAN Notation
# =============================================================================

def parse_moves_strict(prediction: str) -> tuple[list[str], str]:
    """
    Parse move sequence from model prediction with STRICT SAN notation validation.

    Expected format: "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"

    Returns:
        tuple: (list of parsed moves, error message if any)
    """
    if not prediction or not prediction.strip():
        return [], "Empty prediction"

    text = prediction.strip()

    # Remove common explanatory text patterns
    text = re.sub(r'^(Here|The|A|This).*?:', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\n.*', '', text)  # Take only first line if multi-line

    # Remove move numbers: "1.", "2.", "1...", "15." etc.
    text = re.sub(r'\d+\.{1,3}\s*', ' ', text)

    # Remove result indicators
    text = re.sub(r'(1-0|0-1|1/2-1/2|\*)', '', text)

    # Remove annotations: !, ?, !!, ??, !?, ?!, +, #
    text = re.sub(r'[!?]+', '', text)

    # Remove comments in parentheses, brackets, braces
    text = re.sub(r'\([^)]*\)', '', text)
    text = re.sub(r'\[[^\]]*\]', '', text)
    text = re.sub(r'\{[^}]*\}', '', text)

    # Split by whitespace and commas
    tokens = re.split(r'[\s,;]+', text)

    # Strict SAN pattern for chess moves
    san_pattern = re.compile(
        r'^('
        r'[KQRBN][a-h]?[1-8]?x?[a-h][1-8]'  # Piece moves: Nf3, Bxe5, Rad1, N1c3
        r'|[a-h]x?[a-h]?[1-8](=[QRBN])?'     # Pawn moves: e4, exd5, e8=Q
        r'|O-O-O|O-O'                         # Castling
        r'|0-0-0|0-0'                         # Alternative castling notation
        r')[+#]?$'                            # Optional check/mate symbols
    )

    moves = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue

        # Normalize castling notation
        token = token.replace('0-0-0', 'O-O-O').replace('0-0', 'O-O')

        # Remove trailing check/mate symbols for validation, add back if needed
        clean_token = token.rstrip('+#')

        if san_pattern.match(token):
            moves.append(token)
        elif san_pattern.match(clean_token):
            moves.append(clean_token)

    if not moves:
        return [], "No valid chess moves found in prediction"

    return moves, ""


# =============================================================================
# Scoring Functions
# =============================================================================

def validate_moves(moves: list[str], target_fen: str) -> BacktrackScores:
    """
    Validate a sequence of moves and compute all scores.

    Args:
        moves: List of moves in SAN notation
        target_fen: Target FEN position to reach

    Returns:
        BacktrackScores with all computed metrics
    """
    board = chess.Board()  # Start from initial position

    legal_moves = 0
    illegal_moves = 0
    error_message = ""

    # Try to apply each move
    for i, move_san in enumerate(moves):
        try:
            # Remove check/mate symbols for parsing
            clean_san = move_san.rstrip('+#')
            move = board.parse_san(clean_san)
            board.push(move)
            legal_moves += 1
        except (chess.InvalidMoveError, chess.AmbiguousMoveError, chess.IllegalMoveError) as e:
            illegal_moves += 1
            if not error_message:
                error_message = f"Move {i+1} '{move_san}': {type(e).__name__}"
            # Stop on first illegal move
            break

    total_moves = len(moves)
    final_fen = board.fen()

    # 1. Validity Score: 1.0 only if ALL moves are legal
    if illegal_moves == 0 and total_moves > 0:
        validity_score = 1.0
    elif total_moves > 0:
        validity_score = legal_moves / total_moves
    else:
        validity_score = 0.0

    # 2. Position Match Score: Compare final position to target
    position_match_score = compute_position_match(final_fen, target_fen)

    # 3. Simplicity Score: Fewer moves = better (only if valid and matches)
    if validity_score == 1.0 and position_match_score >= 0.99:
        # Perfect match: score based on move efficiency
        simplicity_score = max(0.0, 1.0 - (total_moves / MAX_REASONABLE_MOVES))
    elif validity_score == 1.0 and position_match_score >= 0.8:
        # Close match: partial simplicity credit
        simplicity_score = max(0.0, 0.5 * (1.0 - (total_moves / MAX_REASONABLE_MOVES)))
    else:
        simplicity_score = 0.0

    # 4. Piece Accuracy Score: How many pieces are in correct positions
    piece_accuracy_score = compute_piece_accuracy(final_fen, target_fen)

    return BacktrackScores(
        validity_score=round(validity_score, 4),
        position_match_score=round(position_match_score, 4),
        simplicity_score=round(simplicity_score, 4),
        piece_accuracy_score=round(piece_accuracy_score, 4),
        total_moves=total_moves,
        legal_moves=legal_moves,
        illegal_moves=illegal_moves,
        final_fen=final_fen,
        error_message=error_message
    )


def compute_position_match(final_fen: str, target_fen: str) -> float:
    """
    Compute how well the final position matches the target.

    Returns 1.0 if piece positions and side to move match exactly.
    """
    try:
        final_board = chess.Board(final_fen)
        target_board = chess.Board(target_fen)
    except ValueError:
        return 0.0

    # Compare piece placement (first FEN component)
    final_pieces = final_fen.split()[0]
    target_pieces = target_fen.split()[0]

    if final_pieces == target_pieces:
        # Check side to move
        final_turn = final_fen.split()[1] if len(final_fen.split()) > 1 else 'w'
        target_turn = target_fen.split()[1] if len(target_fen.split()) > 1 else 'w'

        if final_turn == target_turn:
            return 1.0
        else:
            return 0.95  # Pieces match but wrong side to move

    # Calculate piece placement similarity
    return compute_piece_accuracy(final_fen, target_fen)


def compute_piece_accuracy(final_fen: str, target_fen: str) -> float:
    """
    Compute what percentage of squares have the correct piece.
    """
    try:
        final_board = chess.Board(final_fen)
        target_board = chess.Board(target_fen)
    except ValueError:
        return 0.0

    correct = 0
    for square in chess.SQUARES:
        if final_board.piece_at(square) == target_board.piece_at(square):
            correct += 1

    return correct / 64


# =============================================================================
# Predictor
# =============================================================================

class BacktrackPredictor:
    """Predictor for generating move sequences to reach target positions."""

    def __init__(self, model_identifier: str):
        self._model_identifier = model_identifier
        self.model = get_model(model_identifier)

    @property
    def model_identifier(self) -> str:
        return self._model_identifier

    def predict(self, sample: BacktrackSample) -> str:
        """Generate a sequence of moves to reach the target FEN position."""
        prompt = self._build_prompt(sample)
        system_prompt = self._get_system_prompt()

        try:
            config = GenerationConfig(max_tokens=4096)
            response = self.model.generate(prompt, system_prompt, config)
            return response.text
        except Exception as e:
            print(f"    Prediction error: {e}")
            return ""

    def _get_system_prompt(self) -> str:
        return """You are a chess expert. Generate a sequence of chess moves that leads from the starting position to a given target position.

STRICT OUTPUT FORMAT:
- Use standard algebraic notation (SAN) ONLY
- Format: 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 ...
- Include move numbers
- Use proper piece symbols: K, Q, R, B, N (uppercase)
- Use lowercase for files: a-h
- Use numbers for ranks: 1-8
- Captures: use 'x' (e.g., Bxe5, exd5)
- Castling: O-O (kingside) or O-O-O (queenside)
- Promotion: e8=Q
- Do NOT include check (+) or checkmate (#) symbols
- Do NOT include annotations (!, ?, etc.)
- Do NOT include any explanations or comments

OUTPUT ONLY THE MOVE SEQUENCE, NOTHING ELSE."""

    def _build_prompt(self, sample: BacktrackSample) -> str:
        return f"""Generate chess moves from the starting position to reach this target position:

TARGET FEN: {sample.target_fen}

The position occurs around move {sample.move_number} with {sample.side_to_move} to move.

Output the complete move sequence in standard algebraic notation:"""


# =============================================================================
# Evaluation Runner
# =============================================================================

class BacktrackEvaluationRunner:
    """Runs the backtrack evaluation pipeline."""

    def __init__(self, predictor: BacktrackPredictor, output_dir: Path = OUTPUT_DIR):
        self.predictor = predictor
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        samples: list[BacktrackSample],
        save_incremental: bool = True
    ) -> list[BacktrackResult]:
        """Run evaluation on a list of samples."""
        results = []
        dataset_name = "110games"

        model_suffix = self.predictor.model_identifier.replace(":", "_").replace("/", "_")
        output_file = self.output_dir / f"{dataset_name}_{model_suffix}_results.json"

        # Load existing results
        existing_ids = set()
        if output_file.exists():
            with open(output_file, "r", encoding="utf-8") as f:
                existing = json.load(f)
                existing_ids = {r["sample"]["sample_id"] for r in existing.get("results", [])}
                results = [
                    BacktrackResult(
                        sample=BacktrackSample(**r["sample"]),
                        prediction=r["prediction"],
                        parsed_moves=r["parsed_moves"],
                        scores=BacktrackScores(**r["scores"]),
                        predictor_model=r.get("predictor_model", "")
                    )
                    for r in existing.get("results", [])
                ]

        print(f"\nEvaluating 110games: {len(samples)} samples")
        print(f"  Predictor: {self.predictor.model_identifier}")
        if existing_ids:
            print(f"  Already processed: {len(existing_ids)} samples")

        for i, sample in enumerate(samples):
            if sample.sample_id in existing_ids:
                print(f"  [{i+1}/{len(samples)}] Skipping game {sample.sample_id} (already processed)")
                continue

            print(f"\n  [{i+1}/{len(samples)}] Game {sample.sample_id}")
            print(f"    Target: Move {sample.move_number}, {sample.side_to_move} to play")
            print(f"    FEN: {sample.target_fen[:50]}...")

            # Get prediction (single call per sample)
            prediction = self.predictor.predict(sample)

            # Parse moves with strict notation
            parsed_moves, parse_error = parse_moves_strict(prediction)

            if parse_error:
                print(f"    Parse error: {parse_error}")

            print(f"    Parsed: {len(parsed_moves)} moves")
            if parsed_moves:
                preview = ' '.join(parsed_moves[:8])
                print(f"    Preview: {preview}{'...' if len(parsed_moves) > 8 else ''}")

            # Score the prediction
            scores = validate_moves(parsed_moves, sample.target_fen)

            # Display results
            v_icon = "PASS" if scores.validity_score == 1.0 else "FAIL"
            m_icon = "PASS" if scores.position_match_score >= 0.99 else "FAIL"

            print(f"    Validity:  [{v_icon}] {scores.validity_score:.2f} ({scores.legal_moves}/{scores.total_moves} legal)")
            print(f"    Match:     [{m_icon}] {scores.position_match_score:.2f}")
            print(f"    Simplicity:      {scores.simplicity_score:.2f}")
            print(f"    Piece Accuracy:  {scores.piece_accuracy_score:.2f}")

            if scores.error_message:
                print(f"    Error: {scores.error_message}")

            result = BacktrackResult(
                sample=sample,
                prediction=prediction,
                parsed_moves=parsed_moves,
                scores=scores,
                predictor_model=self.predictor.model_identifier
            )
            results.append(result)

            if save_incremental:
                self._save_results(results, output_file)

        self._save_results(results, output_file)
        return results

    def _save_results(self, results: list[BacktrackResult], output_file: Path):
        """Save results to file."""
        if not results:
            return

        # Calculate summary statistics
        validity_scores = [r.scores.validity_score for r in results]
        match_scores = [r.scores.position_match_score for r in results]
        simplicity_scores = [r.scores.simplicity_score for r in results]
        accuracy_scores = [r.scores.piece_accuracy_score for r in results]

        perfect_matches = sum(1 for s in match_scores if s >= 0.99)
        all_valid = sum(1 for s in validity_scores if s == 1.0)

        summary = {
            "dataset": "110games",
            "predictor_model": self.predictor.model_identifier,
            "total_samples": len(results),
            "perfect_position_matches": perfect_matches,
            "all_moves_valid": all_valid,
            "mean_validity_score": round(sum(validity_scores) / len(results), 4),
            "mean_position_match_score": round(sum(match_scores) / len(results), 4),
            "mean_simplicity_score": round(sum(simplicity_scores) / len(results), 4),
            "mean_piece_accuracy_score": round(sum(accuracy_scores) / len(results), 4),
        }

        output_data = {
            "summary": summary,
            "results": [
                {
                    "sample": asdict(r.sample),
                    "prediction": r.prediction,
                    "parsed_moves": r.parsed_moves,
                    "scores": asdict(r.scores),
                    "predictor_model": r.predictor_model
                }
                for r in results
            ]
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)


# =============================================================================
# Main Entry Point
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Backtrack Chess Game Evaluation (110games dataset)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python backtrack_chess_game.py --test
  python backtrack_chess_game.py --predictor azure:gpt-5.3-chat
  python backtrack_chess_game.py --limit 10

Dataset: 110games (The 110 Most Fantastic Moves Ever Played)

Scoring (deterministic, no LLM judge):
  - Validity (0-1): Are all predicted moves legal?
  - Position Match (0-1): Does final position match target FEN?
  - Simplicity (0-1): Efficiency of move count (fewer = better)
  - Piece Accuracy (0-1): Percentage of pieces correctly placed
        """
    )

    parser.add_argument(
        "--predictor", "-p",
        nargs="+",
        default=None,
        help="Predictor model(s) to evaluate. If not specified, uses all enabled models."
    )

    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="Limit number of samples"
    )

    parser.add_argument(
        "--test", "-t",
        action="store_true",
        help="Quick test mode: run only 3 samples"
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List configured models and exit"
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Load environment
    env_path = BASE_DIR / ".env"
    load_dotenv(env_path)

    if args.list_models:
        print_model_status()
        return 0

    print("=" * 70)
    print("BACKTRACK CHESS GAME EVALUATION")
    print("=" * 70)
    print("Dataset: 110games (The 110 Most Fantastic Moves Ever Played)")
    print("Task: Generate moves that lead from starting position to target FEN")
    print("Scoring: Validity, Position Match, Simplicity, Piece Accuracy")
    print("=" * 70)

    # Get predictor models
    if args.predictor:
        predictor_models = args.predictor
    else:
        predictor_models = get_predictor_models()
        if not predictor_models:
            print("\nError: No predictor models configured.")
            return 1

    print(f"\nPredictor models ({len(predictor_models)}):")
    for m in predictor_models:
        print(f"  - {m}")

    # Load 110games dataset
    print("\nLoading 110games dataset...")
    samples = load_110games()
    print(f"  Loaded: {len(samples)} positions")

    if not samples:
        print("Error: No samples loaded from 110games dataset")
        return 1

    # Apply limit
    limit = args.limit
    if args.test:
        limit = 3
        print("\n*** TEST MODE: Running only 3 samples ***")

    if limit:
        samples = samples[:limit]
        print(f"Limited to {limit} samples")

    # Run evaluations for each predictor model
    all_summaries = []

    for predictor_model in predictor_models:
        print(f"\n{'=' * 70}")
        print(f"PREDICTOR: {predictor_model}")
        print("=" * 70)

        try:
            predictor = BacktrackPredictor(predictor_model)
        except Exception as e:
            print(f"Error initializing predictor: {e}")
            continue

        runner = BacktrackEvaluationRunner(predictor)
        results = runner.run(samples)

        if results:
            perfect = sum(1 for r in results if r.scores.position_match_score >= 0.99)
            valid = sum(1 for r in results if r.scores.validity_score == 1.0)
            mean_validity = sum(r.scores.validity_score for r in results) / len(results)
            mean_match = sum(r.scores.position_match_score for r in results) / len(results)
            mean_accuracy = sum(r.scores.piece_accuracy_score for r in results) / len(results)

            summary = {
                "predictor": predictor_model,
                "total": len(results),
                "perfect_matches": perfect,
                "all_valid": valid,
                "mean_validity": mean_validity,
                "mean_match": mean_match,
                "mean_accuracy": mean_accuracy
            }
            all_summaries.append(summary)

            print(f"\n{'-' * 40}")
            print(f"SUMMARY for {predictor_model}:")
            print(f"  Perfect position matches: {perfect}/{len(results)} ({100*perfect/len(results):.1f}%)")
            print(f"  All moves valid: {valid}/{len(results)} ({100*valid/len(results):.1f}%)")
            print(f"  Mean validity: {mean_validity:.3f}")
            print(f"  Mean position match: {mean_match:.3f}")
            print(f"  Mean piece accuracy: {mean_accuracy:.3f}")

    # Print comparison table
    if len(all_summaries) > 1:
        print("\n" + "=" * 70)
        print("COMPARISON ACROSS ALL MODELS")
        print("=" * 70)
        print(f"{'Model':<45} {'Perfect':<12} {'Valid':<12} {'Accuracy':<10}")
        print("-" * 70)
        for s in sorted(all_summaries, key=lambda x: x['mean_accuracy'], reverse=True):
            print(f"{s['predictor']:<45} {s['perfect_matches']}/{s['total']:<8} {s['all_valid']}/{s['total']:<8} {s['mean_accuracy']:.3f}")

    print("\n" + "=" * 70)
    print("Evaluation complete!")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    exit(main())
