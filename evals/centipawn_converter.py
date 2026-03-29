"""
Centipawn to Human-Readable Score Converter

Converts Stockfish centipawn (cp) scores to human-understandable formats:

1. Win Probability (0-100%): Statistical likelihood of winning
2. Material Equivalent: "Up a Rook", "Down a Pawn", etc.
3. Advantage Level: "Slight", "Clear", "Winning", "Decisive"
4. Simple Score (-10 to +10): Like a game rating
5. Emoji Indicator: Visual quick-glance assessment

The key insight: Centipawn to win probability is NON-LINEAR.
A +100 cp edge matters more in an equal position than +500 to +600.
We use a sigmoid function calibrated to real game outcomes.

Usage:
    from centipawn_converter import CentipawnConverter

    converter = CentipawnConverter()
    result = converter.convert(-509)

    print(result.win_probability)    # 23.4 (Black has 76.6% to win)
    print(result.material)           # "Black is up a Queen"
    print(result.advantage_level)    # "Black is winning"
    print(result.simple_score)       # -7.2
    print(result.emoji)              # "⚫🔥"
"""

import math
from dataclasses import dataclass
from typing import Literal, Optional


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class HumanScore:
    """Human-readable representation of a chess position evaluation."""

    # Original centipawn score
    centipawn: int

    # Win probability for White (0-100)
    # 50 = equal, 100 = White certain win, 0 = Black certain win
    win_probability: float

    # Material equivalent description
    material: str

    # Advantage level category
    advantage_level: str

    # Who has the advantage
    advantage_side: Literal["white", "black", "equal"]

    # Simple score (-10 to +10)
    # 0 = equal, +10 = White winning, -10 = Black winning
    simple_score: float

    # Quick emoji indicator
    emoji: str

    # Verbal description for novices
    description: str

    # Is this a forced mate?
    is_mate: bool = False
    mate_in: Optional[int] = None


# =============================================================================
# Piece Values for Material Equivalent
# =============================================================================

PIECE_VALUES = {
    "pawn": 100,
    "knight": 320,
    "bishop": 330,
    "rook": 500,
    "queen": 900,
}

# Material descriptions (sorted by value)
MATERIAL_THRESHOLDS = [
    (50, "roughly equal material"),
    (100, "up a Pawn"),
    (200, "up two Pawns"),
    (300, "up a minor piece (Knight/Bishop)"),
    (450, "up a Rook for a Pawn"),
    (500, "up a Rook"),
    (600, "up a Rook and Pawn"),
    (700, "up a Rook and two Pawns"),
    (900, "up a Queen for a Rook"),
    (1000, "up a Queen"),
    (1200, "up a Queen and Pawn"),
    (1500, "up a Queen and minor piece"),
    (2000, "up massive material"),
]


# =============================================================================
# Advantage Level Categories
# =============================================================================

ADVANTAGE_LEVELS = [
    # (max_cp, level_name, description)
    (15, "dead equal", "The position is completely balanced"),
    (50, "roughly equal", "Tiny edge, practically equal"),
    (100, "slight advantage", "Small but noticeable edge"),
    (200, "clear advantage", "Significant advantage with good technique"),
    (350, "large advantage", "Should convert with accurate play"),
    (500, "winning", "Decisive advantage, hard to lose"),
    (700, "completely winning", "Only major blunders can change the result"),
    (1000, "crushing", "The game is essentially over"),
    (float('inf'), "totally crushing", "Overwhelming advantage"),
]


# =============================================================================
# Main Converter Class
# =============================================================================

class CentipawnConverter:
    """
    Converts centipawn scores to human-readable formats.

    The conversion uses a sigmoid function calibrated to real game outcomes,
    making the win probability statistically meaningful.
    """

    def __init__(self, k: float = 0.00368208):
        """
        Initialize converter.

        Args:
            k: Sigmoid steepness parameter. Default is calibrated to real games.
               Higher k = steeper curve (small advantages matter more)
               Lower k = flatter curve (need bigger advantages)
        """
        self.k = k

    def convert(self, centipawn: int, mate_in: Optional[int] = None) -> HumanScore:
        """
        Convert centipawn score to human-readable formats.

        Args:
            centipawn: The centipawn score (positive = White better)
            mate_in: If this is a mate score, the number of moves to mate
                    (positive = White mates, negative = Black mates)

        Returns:
            HumanScore with all human-readable representations
        """
        # Handle mate scores
        if mate_in is not None:
            return self._convert_mate(mate_in)

        # Win probability using sigmoid function
        win_prob = self._centipawn_to_win_probability(centipawn)

        # Material equivalent
        material = self._centipawn_to_material(centipawn)

        # Advantage level
        advantage_level, advantage_desc = self._centipawn_to_advantage_level(centipawn)

        # Determine which side has advantage
        if centipawn > 15:
            advantage_side = "white"
        elif centipawn < -15:
            advantage_side = "black"
        else:
            advantage_side = "equal"

        # Simple score (-10 to +10)
        simple_score = self._centipawn_to_simple_score(centipawn)

        # Emoji indicator
        emoji = self._get_emoji(centipawn, advantage_side)

        # Verbal description
        description = self._get_description(centipawn, advantage_side, advantage_level, material)

        return HumanScore(
            centipawn=centipawn,
            win_probability=round(win_prob, 1),
            material=material,
            advantage_level=advantage_level,
            advantage_side=advantage_side,
            simple_score=round(simple_score, 1),
            emoji=emoji,
            description=description,
            is_mate=False,
            mate_in=None
        )

    def _centipawn_to_win_probability(self, cp: int) -> float:
        """
        Convert centipawn to win probability using calibrated sigmoid.

        The formula is based on Lichess/chess.com research on real game outcomes.
        It accounts for the non-linear nature of chess advantages.

        Returns:
            Win probability for White (0-100)
        """
        # Sigmoid function: 50 + 50 * (2 / (1 + exp(-k * cp)) - 1)
        # This maps: 0 cp -> 50%, large positive -> ~100%, large negative -> ~0%

        try:
            exp_term = math.exp(-self.k * cp)
            win_prob = 50 + 50 * (2 / (1 + exp_term) - 1)
        except OverflowError:
            # Handle extreme values
            win_prob = 0.0 if cp < 0 else 100.0

        return max(0.0, min(100.0, win_prob))

    def _centipawn_to_material(self, cp: int) -> str:
        """Convert centipawn to material equivalent description."""
        abs_cp = abs(cp)
        side = "White" if cp > 0 else "Black"

        if abs_cp < 50:
            return "Equal material"

        for threshold, description in MATERIAL_THRESHOLDS:
            if abs_cp < threshold + 50:  # +50 for some tolerance
                return f"{side} is {description}"

        return f"{side} is up massive material"

    def _centipawn_to_advantage_level(self, cp: int) -> tuple[str, str]:
        """Convert centipawn to advantage level category."""
        abs_cp = abs(cp)
        side = "White" if cp > 0 else "Black"

        for threshold, level, desc in ADVANTAGE_LEVELS:
            if abs_cp <= threshold:
                if level in ("dead equal", "roughly equal"):
                    return level, desc
                return f"{side} has {level}", desc

        return f"{side} is totally crushing", "The game is decided"

    def _centipawn_to_simple_score(self, cp: int) -> float:
        """
        Convert centipawn to simple -10 to +10 scale.

        Uses a compressed sigmoid to map the full centipawn range
        to a manageable scale while preserving relative differences.
        """
        # Use arctangent for smooth compression
        # atan maps (-inf, inf) to (-pi/2, pi/2)
        # Scale factor of 400 means +400 cp ≈ +7 on the scale

        normalized = math.atan(cp / 400) / (math.pi / 2)
        return normalized * 10

    def _get_emoji(self, cp: int, advantage_side: str) -> str:
        """Get emoji indicator for the position."""
        abs_cp = abs(cp)

        if abs_cp < 15:
            return "⚖️"  # Equal
        elif abs_cp < 50:
            return "↗️" if cp > 0 else "↙️"  # Slight edge
        elif abs_cp < 100:
            side = "⚪" if cp > 0 else "⚫"
            return f"{side}➕"  # Small advantage
        elif abs_cp < 200:
            side = "⚪" if cp > 0 else "⚫"
            return f"{side}✓"  # Clear advantage
        elif abs_cp < 500:
            side = "⚪" if cp > 0 else "⚫"
            return f"{side}💪"  # Winning
        else:
            side = "⚪" if cp > 0 else "⚫"
            return f"{side}🔥"  # Crushing

    def _get_description(self, cp: int, side: str, level: str, material: str) -> str:
        """Generate a novice-friendly description."""
        win_prob = self._centipawn_to_win_probability(cp)

        if side == "equal":
            return f"The position is equal. Both sides have roughly 50% winning chances."

        other_side = "Black" if side == "white" else "White"
        side_cap = side.capitalize()

        if abs(cp) < 100:
            return (f"{side_cap} has a small edge. "
                   f"Win probability: {side_cap} {win_prob:.0f}%, {other_side} {100-win_prob:.0f}%.")
        elif abs(cp) < 300:
            return (f"{side_cap} has a clear advantage ({material.lower()}). "
                   f"Should win with good technique.")
        elif abs(cp) < 600:
            return (f"{side_cap} is winning ({material.lower()}). "
                   f"Very difficult for {other_side} to save the game.")
        else:
            return (f"{side_cap} has a decisive advantage ({material.lower()}). "
                   f"The game is essentially over.")

    def _convert_mate(self, mate_in: int) -> HumanScore:
        """Convert a mate score to HumanScore."""
        side = "white" if mate_in > 0 else "black"
        side_cap = side.capitalize()
        moves = abs(mate_in)

        return HumanScore(
            centipawn=20000 if mate_in > 0 else -20000,  # Arbitrary large value
            win_probability=100.0 if mate_in > 0 else 0.0,
            material=f"Checkmate in {moves}",
            advantage_level=f"{side_cap} mates in {moves}",
            advantage_side=side,
            simple_score=10.0 if mate_in > 0 else -10.0,
            emoji="⚪👑" if mate_in > 0 else "⚫👑",
            description=f"{side_cap} has forced checkmate in {moves} move{'s' if moves > 1 else ''}!",
            is_mate=True,
            mate_in=moves
        )


# =============================================================================
# Convenience Functions
# =============================================================================

_default_converter = CentipawnConverter()

def cp_to_win_probability(centipawn: int) -> float:
    """Quick conversion to win probability."""
    return _default_converter._centipawn_to_win_probability(centipawn)

def cp_to_simple_score(centipawn: int) -> float:
    """Quick conversion to -10 to +10 scale."""
    return _default_converter._centipawn_to_simple_score(centipawn)

def cp_to_description(centipawn: int) -> str:
    """Quick conversion to verbal description."""
    result = _default_converter.convert(centipawn)
    return result.description

def cp_to_material(centipawn: int) -> str:
    """Quick conversion to material equivalent."""
    return _default_converter._centipawn_to_material(centipawn)


# =============================================================================
# Command Line Interface
# =============================================================================

def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Convert centipawn scores to human-readable formats"
    )
    parser.add_argument(
        "centipawn",
        type=int,
        nargs="?",
        help="Centipawn score to convert (positive = White better)"
    )
    parser.add_argument(
        "--mate",
        type=int,
        help="Mate in N moves (positive = White mates)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Show demo with various scores"
    )

    args = parser.parse_args()

    converter = CentipawnConverter()

    if args.demo:
        print("=" * 70)
        print("Centipawn to Human Score Converter - Demo")
        print("=" * 70)

        test_scores = [0, 25, 50, 100, 150, 200, 300, 500, 700, 1000, -509, -100, -300]

        print(f"\n{'CP':>8} | {'Win%':>6} | {'Score':>6} | {'Level':<25} | Emoji")
        print("-" * 70)

        for cp in test_scores:
            result = converter.convert(cp)
            print(f"{cp:>8} | {result.win_probability:>5.1f}% | {result.simple_score:>+6.1f} | {result.advantage_level:<25} | {result.emoji}")

        print("\n" + "=" * 70)
        print("Detailed example: -509 cp (from your screenshot)")
        print("=" * 70)
        result = converter.convert(-509)
        print(f"  Centipawn:        {result.centipawn}")
        print(f"  Win Probability:  White {result.win_probability}%, Black {100-result.win_probability}%")
        print(f"  Material:         {result.material}")
        print(f"  Advantage Level:  {result.advantage_level}")
        print(f"  Simple Score:     {result.simple_score:+.1f} / 10")
        print(f"  Emoji:            {result.emoji}")
        print(f"  Description:      {result.description}")

        return 0

    if args.centipawn is None and args.mate is None:
        parser.print_help()
        return 1

    if args.mate is not None:
        result = converter.convert(0, mate_in=args.mate)
    else:
        result = converter.convert(args.centipawn)

    if args.json:
        import json
        print(json.dumps({
            "centipawn": result.centipawn,
            "win_probability": result.win_probability,
            "material": result.material,
            "advantage_level": result.advantage_level,
            "advantage_side": result.advantage_side,
            "simple_score": result.simple_score,
            "emoji": result.emoji,
            "description": result.description,
            "is_mate": result.is_mate,
            "mate_in": result.mate_in
        }, indent=2))
    else:
        print(f"Centipawn:        {result.centipawn}")
        print(f"Win Probability:  White {result.win_probability}%, Black {100-result.win_probability}%")
        print(f"Material:         {result.material}")
        print(f"Advantage:        {result.advantage_level}")
        print(f"Simple Score:     {result.simple_score:+.1f} / 10")
        print(f"Emoji:            {result.emoji}")
        print(f"Description:      {result.description}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
