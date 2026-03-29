"""
Solve the Position Evaluation

This evaluation tests an LLM's ability to predict the next chess move(s) given a position.
Uses LLM-as-a-judge to score responses.

Scoring:
- Absolute correctness: 1 (correct), 0 (incorrect), -1 (hallucination/no prediction)
- Probabilistic correctness: 0.0 to 1.0

Datasets:
1. 110games: Predict the "most_important_move" given the game moves up to that point
2. Blindfold_puzzles: Predict the next 3 moves given a FEN position
3. PuzzleBook: Predict the answer given a FEN position
"""

import os
import json
import glob
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from abc import ABC, abstractmethod
import concurrent.futures

from dotenv import load_dotenv

from ai import (
    get_model,
    AIModel,
    GenerationConfig,
    get_predictor_models,
    get_judge_models,
    list_all_configured_models,
    print_model_status
)


# Configuration
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "evals" / "results"

# Dataset paths
GAMES_110_DIR = DATA_DIR / "110_games_krabbe" / "clean"
BLINDFOLD_PUZZLES_PATH = DATA_DIR / "puzzles" / "blindfoldpuzzles.txt"
PUZZLE_BOOK_POSITIONS_PATH = DATA_DIR / "puzzle_book" / "extracted_puzzles.json"
PUZZLE_BOOK_ANSWERS_PATH = DATA_DIR / "puzzle_book" / "extracted_answers.json"
MODELS_CONFIG_PATH = BASE_DIR / "evals" / "models.json"


def load_models_from_file() -> dict:
    """Load model configuration from evals/models.json."""
    if not MODELS_CONFIG_PATH.exists():
        print(f"Warning: models.json not found at {MODELS_CONFIG_PATH}")
        return {}

    with open(MODELS_CONFIG_PATH, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as e:
            print(f"Error parsing models.json: {e}")
            return {}


def get_predictor_models_from_file() -> list[str]:
    data = load_models_from_file()
    models = [m.get("id") for m in data.get("predictor_models", []) if m.get("enabled", False) and m.get("id")]
    return models


def get_judge_models_from_file() -> list[str]:
    data = load_models_from_file()
    models = [m.get("id") for m in data.get("judge_models", []) if m.get("enabled", False) and m.get("id")]
    return models


@dataclass
class EvalSample:
    """A single evaluation sample."""
    dataset: str
    sample_id: str
    input_position: str  # FEN or move sequence
    expected_answer: str
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalResult:
    """Result of evaluating a single sample."""
    sample: EvalSample
    prediction: str
    absolute_score: int  # 1, 0, or -1
    probabilistic_score: float  # 0.0 to 1.0
    judge_reasoning: str = ""
    predictor_model: str = ""


# =============================================================================
# Data Loaders
# =============================================================================

def load_110games() -> list[EvalSample]:
    """Load 110 games dataset."""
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
            expected_move = most_important.get("san", "")

            if not expected_move:
                continue

            # Build move sequence up to (but not including) the important move
            moves = game.get("moves", [])
            move_sequence = []

            for m in moves:
                if m["move"] < move_number:
                    move_sequence.append(f"{m['move']}. {m['white']} {m.get('black', '')}")
                elif m["move"] == move_number:
                    if side == "white":
                        # We want to predict white's move, so include up to black's previous
                        break
                    else:
                        # Include white's move this turn, predict black's response
                        move_sequence.append(f"{m['move']}. {m['white']}")
                        break

            input_position = " ".join(move_sequence).strip()

            samples.append(EvalSample(
                dataset="110games",
                sample_id=str(game_id),
                input_position=input_position,
                expected_answer=expected_move,
                metadata={
                    "players": game.get("players", {}),
                    "event": game.get("event", ""),
                    "year": game.get("year", ""),
                    "move_number": move_number,
                    "side_to_move": side
                }
            ))

    return samples


def load_blindfold_puzzles() -> list[EvalSample]:
    """Load blindfold puzzles dataset."""
    samples = []

    with open(BLINDFOLD_PUZZLES_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Parse triplets (skip empty lines)
    i = 0
    sample_id = 0
    while i < len(lines):
        # Skip empty lines
        while i < len(lines) and lines[i].strip() == "":
            i += 1

        if i + 2 >= len(lines):
            break

        players = lines[i].strip()
        fen = lines[i + 1].strip()
        moves = lines[i + 2].strip()

        if fen and moves:
            sample_id += 1
            samples.append(EvalSample(
                dataset="blindfold_puzzles",
                sample_id=str(sample_id),
                input_position=fen,
                expected_answer=moves,
                metadata={"players": players}
            ))

        i += 3

    return samples


def load_puzzle_book() -> list[EvalSample]:
    """Load puzzle book dataset."""
    samples = []

    # Load positions
    with open(PUZZLE_BOOK_POSITIONS_PATH, "r", encoding="utf-8") as f:
        positions_data = json.load(f)

    # Load answers
    with open(PUZZLE_BOOK_ANSWERS_PATH, "r", encoding="utf-8") as f:
        answers_data = json.load(f)

    # Create lookup by game_number
    answers_lookup = {
        ans["game_number"]: ans
        for ans in answers_data.get("answers", [])
    }

    for pos in positions_data.get("positions", []):
        game_number = pos.get("game_number", "")
        fen = pos.get("position", "")
        play = pos.get("play", "")

        if not fen or not game_number:
            continue

        # Find matching answer
        answer_data = answers_lookup.get(game_number, {})
        curated_answer = answer_data.get("curated_answer", "")

        if not curated_answer:
            continue

        samples.append(EvalSample(
            dataset="puzzle_book",
            sample_id=game_number,
            input_position=fen,
            expected_answer=curated_answer,
            metadata={
                "white_player": pos.get("white_player", ""),
                "black_player": pos.get("black_player", ""),
                "tournament_year": pos.get("tournament_year", ""),
                "side_to_move": play,
                "raw_answer": answer_data.get("raw_answer", "")
            }
        ))

    return samples


# =============================================================================
# Predictor Model
# =============================================================================

class PredictorModel(ABC):
    """Abstract base class for predictor models."""

    @property
    @abstractmethod
    def model_identifier(self) -> str:
        """Return the model identifier."""
        pass

    @abstractmethod
    def predict(self, sample: EvalSample) -> str:
        """Predict the next move(s) given a position."""
        pass


class UnifiedPredictor(PredictorModel):
    """Unified predictor supporting multiple AI providers."""

    def __init__(self, model_identifier: str):
        """
        Initialize predictor with any supported model.

        Args:
            model_identifier: Model identifier like "azure:gpt-5.3-chat",
                            "gemini:gemini-2.0-flash", "anthropic:claude-sonnet-4-20250514"
        """
        self._model_identifier = model_identifier
        self.model = get_model(model_identifier)

    @property
    def model_identifier(self) -> str:
        return self._model_identifier

    def predict(self, sample: EvalSample) -> str:
        """Predict the next move(s) given a position."""
        if sample.dataset == "110games":
            prompt = self._build_110games_prompt(sample)
        elif sample.dataset == "blindfold_puzzles":
            prompt = self._build_blindfold_prompt(sample)
        else:  # puzzle_book
            prompt = self._build_puzzlebook_prompt(sample)

        system_prompt = "You are a chess grandmaster. Analyze positions and provide the best move(s) in standard algebraic notation."

        try:
            # Use high token limit to account for reasoning models (GPT-5.x)
            # which consume tokens for internal chain-of-thought before output
            config = GenerationConfig(max_tokens=4096)
            response = self.model.generate(prompt, system_prompt, config)
            return response.text
        except Exception as e:
            print(f"Prediction error for sample {sample.sample_id}: {e}")
            return ""

    def _build_110games_prompt(self, sample: EvalSample) -> str:
        side = sample.metadata.get("side_to_move", "white")
        return f"""Given the following chess game moves, predict the next move for {side}.

Game moves so far:
{sample.input_position}

What is the best next move for {side}? Provide ONLY the move in standard algebraic notation (e.g., "Nxf7+" or "Qd8#"). No explanation."""

    def _build_blindfold_prompt(self, sample: EvalSample) -> str:
        return f"""Given the following chess position in FEN notation, predict the next 3 best moves.

FEN: {sample.input_position}

Provide ONLY the next 3 moves in standard algebraic notation, space-separated (e.g., "Qxh7+ Kxh7 Rh3#"). No explanation."""

    def _build_puzzlebook_prompt(self, sample: EvalSample) -> str:
        side = sample.metadata.get("side_to_move", "white")
        return f"""Given the following chess position in FEN notation, find the winning combination for {side}.

FEN: {sample.input_position}

Provide the solution moves in standard algebraic notation (e.g., "1.Qxh7+ Kxh7 2.Rh3#"). No explanation."""


# =============================================================================
# Judge Model (LLM-as-a-Judge)
# =============================================================================

class JudgeModel:
    """LLM-as-a-Judge for scoring predictions."""

    def __init__(self, model_identifier: str = "azure:gpt-5.3-chat"):
        """
        Initialize judge with any supported model.

        Args:
            model_identifier: Model identifier like "azure:gpt-5.3-chat"
        """
        self.model_identifier = model_identifier
        self.model = get_model(model_identifier)

    def judge(self, sample: EvalSample, prediction: str) -> tuple[int, float, str]:
        """
        Judge a prediction against the expected answer.

        Returns:
            tuple: (absolute_score, probabilistic_score, reasoning)
                - absolute_score: 1 (correct), 0 (incorrect), -1 (hallucination/no prediction)
                - probabilistic_score: 0.0 to 1.0
                - reasoning: Judge's explanation
        """
        if not prediction or prediction.strip() == "":
            return -1, 0.0, "No prediction provided"

        prompt = f"""You are an expert chess judge evaluating a model's prediction for a chess puzzle.

POSITION (FEN or move sequence):
{sample.input_position}

EXPECTED ANSWER (ground truth):
{sample.expected_answer}

MODEL'S PREDICTION:
{prediction}

EVALUATION CRITERIA:
1. Focus on whether the FIRST MOVE matches the expected answer - this is most important
2. Notation variations are acceptable (e.g., "Nf7+" vs "Nxf7+", "Qxh7" vs "Qh7", with/without check symbols)
3. Alternative winning lines may be correct if they achieve the same tactical goal (checkmate, winning material)
4. For multi-move sequences, evaluate if the key tactical idea matches
5. A hallucination is ONLY when moves are clearly illegal in the position or use nonsensical notation

SCORING GUIDE:
- absolute_score = 1: First move matches (with notation flexibility) OR alternative winning move that's equally strong
- absolute_score = 0: First move is different and not a winning alternative
- absolute_score = -1: ONLY for clearly illegal moves, gibberish notation, or no prediction

- probabilistic_score:
  * 1.0: First move correct AND full sequence matches the tactical idea
  * 0.7-0.9: First move correct, rest partially matches
  * 0.4-0.6: First move is a reasonable alternative but not the main line
  * 0.1-0.3: Some tactical awareness but wrong execution
  * 0.0: Completely wrong or hallucinated

Provide your evaluation in JSON format:
{{
    "absolute_score": <1, 0, or -1>,
    "probabilistic_score": <float 0.0 to 1.0>,
    "reasoning": "<brief explanation>"
}}

Return ONLY the JSON object, no other text."""

        try:
            # Use high token limit to account for reasoning models (GPT-5.x)
            config = GenerationConfig(max_tokens=4096)
            response = self.model.generate(prompt, config=config)
            response_text = response.text

            # Parse JSON from response
            if response_text.startswith("```"):
                lines = response_text.split("\n")
                response_text = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

            result = json.loads(response_text)

            absolute_score = int(result.get("absolute_score", 0))
            probabilistic_score = float(result.get("probabilistic_score", 0.0))
            reasoning = result.get("reasoning", "")

            # Validate ranges
            absolute_score = max(-1, min(1, absolute_score))
            probabilistic_score = max(0.0, min(1.0, probabilistic_score))

            return absolute_score, probabilistic_score, reasoning

        except Exception as e:
            print(f"Judge error for sample {sample.sample_id}: {e}")
            return 0, 0.0, f"Judge error: {str(e)}"


# =============================================================================
# Evaluation Runner
# =============================================================================

class EvaluationRunner:
    """Runs the evaluation pipeline."""

    def __init__(
        self,
        predictor: PredictorModel,
        judge: JudgeModel,
        output_dir: Path = OUTPUT_DIR
    ):
        self.predictor = predictor
        self.judge = judge
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        samples: list[EvalSample],
        dataset_name: str,
        save_incremental: bool = True
    ) -> list[EvalResult]:
        """Run evaluation on a list of samples."""
        results = []

        # Include model name in output filename for multi-model comparison
        model_suffix = self.predictor.model_identifier.replace(":", "_").replace("/", "_")
        output_file = self.output_dir / f"{dataset_name}_{model_suffix}_results.json"

        # Load existing results if any
        if output_file.exists():
            with open(output_file, "r", encoding="utf-8") as f:
                existing = json.load(f)
                existing_ids = {r["sample"]["sample_id"] for r in existing.get("results", [])}
                results = [
                    EvalResult(
                        sample=EvalSample(**r["sample"]),
                        prediction=r["prediction"],
                        absolute_score=r["absolute_score"],
                        probabilistic_score=r["probabilistic_score"],
                        judge_reasoning=r.get("judge_reasoning", ""),
                        predictor_model=r.get("predictor_model", "")
                    )
                    for r in existing.get("results", [])
                ]
        else:
            existing_ids = set()

        print(f"\nEvaluating {dataset_name}: {len(samples)} samples")
        print(f"  Predictor: {self.predictor.model_identifier}")
        print(f"  Judge: {self.judge.model_identifier}")
        if existing_ids:
            print(f"  Already processed: {len(existing_ids)} samples")

        for i, sample in enumerate(samples):
            if sample.sample_id in existing_ids:
                print(f"  [{i+1}/{len(samples)}] Skipping {sample.sample_id} (already processed)")
                continue

            print(f"\n  [{i+1}/{len(samples)}] Sample {sample.sample_id}")
            print(f"    Expected: {sample.expected_answer[:80]}{'...' if len(sample.expected_answer) > 80 else ''}")

            # Get prediction
            prediction = self.predictor.predict(sample)
            print(f"    Predicted: {prediction[:80]}{'...' if len(prediction) > 80 else ''}")

            # Judge the prediction
            absolute_score, probabilistic_score, reasoning = self.judge.judge(sample, prediction)

            # Display score with visual indicator
            score_icon = "pass" if absolute_score == 1 else ("FAIL" if absolute_score == 0 else "HALL")
            print(f"    Result: [{score_icon}] absolute={absolute_score}, prob={probabilistic_score:.2f}")

            result = EvalResult(
                sample=sample,
                prediction=prediction,
                absolute_score=absolute_score,
                probabilistic_score=probabilistic_score,
                judge_reasoning=reasoning,
                predictor_model=self.predictor.model_identifier
            )
            results.append(result)

            # Save incrementally
            if save_incremental:
                self._save_results(results, output_file, dataset_name)

        # Final save
        self._save_results(results, output_file, dataset_name)

        return results

    def _save_results(self, results: list[EvalResult], output_file: Path, dataset_name: str):
        """Save results to file."""
        # Calculate summary statistics
        absolute_scores = [r.absolute_score for r in results]
        probabilistic_scores = [r.probabilistic_score for r in results]

        summary = {
            "dataset": dataset_name,
            "predictor_model": self.predictor.model_identifier,
            "judge_model": self.judge.model_identifier,
            "total_samples": len(results),
            "absolute_correct": sum(1 for s in absolute_scores if s == 1),
            "absolute_incorrect": sum(1 for s in absolute_scores if s == 0),
            "absolute_hallucination": sum(1 for s in absolute_scores if s == -1),
            "absolute_accuracy": sum(1 for s in absolute_scores if s == 1) / len(results) if results else 0,
            "probabilistic_mean": sum(probabilistic_scores) / len(results) if results else 0,
            "probabilistic_median": sorted(probabilistic_scores)[len(results)//2] if results else 0
        }

        output_data = {
            "summary": summary,
            "results": [
                {
                    "sample": asdict(r.sample),
                    "prediction": r.prediction,
                    "absolute_score": r.absolute_score,
                    "probabilistic_score": r.probabilistic_score,
                    "judge_reasoning": r.judge_reasoning,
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
        description="Evaluate LLM chess position solving ability",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with all models from .env (PREDICTOR_MODELS)
  python solve_the_position.py

  # Run with specific model
  python solve_the_position.py --predictor azure:gpt-5.3-chat

  # Run multiple models
  python solve_the_position.py --predictor azure:gpt-5.3-chat gemini:gemini-2.0-flash

  # Run specific dataset only
  python solve_the_position.py --dataset 110games

  # Use different judge model
  python solve_the_position.py --judge azure:gpt-5.3-chat

  # Show configured models and exit
  python solve_the_position.py --list-models

Available model formats:
  azure:MODEL_NAME        - Azure OpenAI (e.g., azure:gpt-5.3-chat, azure:gpt-4o)
  gemini:MODEL_NAME       - Google Gemini (e.g., gemini:gemini-2.0-flash)
  anthropic:MODEL_NAME    - Anthropic Claude (e.g., anthropic:claude-sonnet-4-20250514)
  azure-claude:MODEL_NAME - Claude via Azure AI

Environment Configuration (.env):
  PREDICTOR_MODELS=azure:gpt-5.3-chat,gemini:gemini-2.0-flash
  JUDGE_MODELS=azure:gpt-5.3-chat
        """
    )

    parser.add_argument(
        "--predictor", "-p",
        nargs="+",
        default=None,
        help="Predictor model(s) to evaluate. If not specified, uses PREDICTOR_MODELS from .env"
    )

    parser.add_argument(
        "--judge", "-j",
        default=None,
        help="Judge model for scoring. If not specified, uses first model from JUDGE_MODELS in .env"
    )

    parser.add_argument(
        "--dataset", "-d",
        nargs="+",
        choices=["110games", "blindfold_puzzles", "puzzle_book", "all"],
        default=["all"],
        help="Dataset(s) to evaluate (default: all)"
    )

    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="Limit number of samples per dataset"
    )

    parser.add_argument(
        "--test", "-t",
        action="store_true",
        help="Quick test mode: run only 5 samples per dataset"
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

    # Load environment variables
    env_path = BASE_DIR / ".env"
    load_dotenv(env_path)

    # Handle --list-models
    if args.list_models:
        print_model_status()
        return 0

    print("="*60)
    print("Chess Position Solving Evaluation")
    print("="*60)

    # Get predictor models from args or evals/models.json (not .env)
    if args.predictor:
        predictor_models = args.predictor
    else:
        predictor_models = get_predictor_models_from_file()
        if not predictor_models:
            print("\nWarning: No predictor models found in models.json. Falling back to .env list (if configured).")
            predictor_models = get_predictor_models()

    if not predictor_models:
        print("\nError: No predictor models configured (models.json and .env both empty).")
        return 1

    # Get judge model from args or evals/models.json (not .env)
    if args.judge:
        judge_model_id = args.judge
    else:
        judge_models = get_judge_models_from_file()
        if judge_models:
            judge_model_id = judge_models[0]
        else:
            print("\nWarning: No judge models found in models.json. Falling back to .env list (if configured).")
            judge_models = get_judge_models()
            judge_model_id = judge_models[0] if judge_models else predictor_models[0]

    print(f"\nPredictor models: {', '.join(predictor_models)}")
    print(f"Judge model: {judge_model_id}")

    # Load datasets
    print("\nLoading datasets...")

    all_datasets = {}

    if "all" in args.dataset or "110games" in args.dataset:
        try:
            all_datasets["110games"] = load_110games()
            print(f"  110games: {len(all_datasets['110games'])} samples")
        except Exception as e:
            print(f"  110games: Failed to load - {e}")

    if "all" in args.dataset or "blindfold_puzzles" in args.dataset:
        try:
            all_datasets["blindfold_puzzles"] = load_blindfold_puzzles()
            print(f"  blindfold_puzzles: {len(all_datasets['blindfold_puzzles'])} samples")
        except Exception as e:
            print(f"  blindfold_puzzles: Failed to load - {e}")

    if "all" in args.dataset or "puzzle_book" in args.dataset:
        try:
            all_datasets["puzzle_book"] = load_puzzle_book()
            print(f"  puzzle_book: {len(all_datasets['puzzle_book'])} samples")
        except Exception as e:
            print(f"  puzzle_book: Failed to load - {e}")

    # Apply limit if specified (--test sets limit to 5)
    limit = args.limit
    if args.test:
        limit = 5
        print("\n*** TEST MODE: Running only 5 samples per dataset ***")

    if limit:
        for name in all_datasets:
            all_datasets[name] = all_datasets[name][:limit]
        print(f"Limited to {limit} samples per dataset")

    # Run evaluations for each predictor model (parallel across predictors)
    all_summaries = []

    def evaluate_predictor_model(predictor_model: str):
        print(f"\n{'='*60}")
        print(f"Evaluating predictor: {predictor_model}")
        print("="*60)

        try:
            predictor = UnifiedPredictor(predictor_model)
        except Exception as e:
            print(f"Error initializing predictor {predictor_model}: {e}")
            return []

        try:
            judge = JudgeModel(judge_model_id)
        except Exception as e:
            print(f"Error initializing judge model for {predictor_model}: {e}")
            return []

        runner = EvaluationRunner(predictor, judge)

        thread_summaries = []
        for dataset_name, samples in all_datasets.items():
            if not samples:
                continue

            results = runner.run(samples, dataset_name)

            if results:
                correct = sum(1 for r in results if r.absolute_score == 1)
                prob_mean = sum(r.probabilistic_score for r in results) / len(results)

                summary = {
                    "predictor": predictor_model,
                    "dataset": dataset_name,
                    "total": len(results),
                    "correct": correct,
                    "accuracy": 100 * correct / len(results),
                    "prob_mean": prob_mean
                }
                thread_summaries.append(summary)

                print(f"\n{dataset_name} Summary:")
                print(f"  Accuracy: {correct}/{len(results)} ({summary['accuracy']:.1f}%)")
                print(f"  Mean probabilistic score: {prob_mean:.3f}")

        return thread_summaries

    # Execute predictor evaluations in parallel, one thread per model
    max_workers = len(predictor_models) if predictor_models else 1
    print(f"\nRunning with {max_workers} worker threads for {len(predictor_models)} predictor models")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_model = {
            executor.submit(evaluate_predictor_model, predictor_model): predictor_model
            for predictor_model in predictor_models
        }
        for future in concurrent.futures.as_completed(future_to_model):
            predictor_model = future_to_model[future]
            try:
                predictor_summaries = future.result()
                all_summaries.extend(predictor_summaries)
            except Exception as e:
                print(f"Error during evaluation of {predictor_model}: {e}")

    # Print final comparison
    if len(predictor_models) > 1 and all_summaries:
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        print(f"{'Model':<40} {'Dataset':<20} {'Accuracy':<10} {'Prob Mean':<10}")
        print("-"*80)
        for s in all_summaries:
            print(f"{s['predictor']:<40} {s['dataset']:<20} {s['accuracy']:.1f}%{'':<5} {s['prob_mean']:.3f}")

    print("\n" + "="*60)
    print("Evaluation complete!")
    print(f"Results saved to: {OUTPUT_DIR}")

    return 0


if __name__ == "__main__":
    exit(main())
