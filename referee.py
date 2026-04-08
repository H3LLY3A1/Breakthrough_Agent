import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from config import DEFAULT_COLS, DEFAULT_DEPTH, DEFAULT_ROWS, P1, P2
from core.board import board_to_str, create_board, read_board
from core.moves import apply_move, get_moves
from core.rules import check_winner, other

Move = Tuple[int, int, int, int]


def _build_agent_command(
    python_exe: str,
    root: Path,
    player: str,
    depth: int,
    heuristic: str,
    engine: str,
    use_ab: bool,
    use_null_move: bool,
) -> List[str]:
    cmd = [
        python_exe,
        str(root / "main.py"),
        "--extended",
        "--player",
        player,
        "-d",
        str(depth),
    ]

    if player == P1:
        cmd += ["-h1", heuristic]
    else:
        cmd += ["-h2", heuristic]

    if engine != "minmax":
        cmd += ["--engine", engine]
    if not use_ab:
        cmd.append("--no-ab")
    if not use_null_move:
        cmd.append("--no-null-move")

    return cmd


def _send_board(proc: subprocess.Popen[str], board: List[List[str]]) -> None:
    assert proc.stdin is not None
    proc.stdin.write(board_to_str(board))
    proc.stdin.write("\n\n")
    proc.stdin.flush()


def _read_move(proc: subprocess.Popen[str]) -> str:
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Agent did not return any output.")
    return line.strip()


def _parse_move(text: str) -> Optional[Move]:
    parts = text.split()
    if len(parts) != 4:
        return None
    try:
        return tuple(int(part) for part in parts)  # type: ignore[return-value]
    except ValueError:
        return None


def _start_agent(command: List[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        bufsize=1,
    )


def run_match(
    depth: int,
    h1: str,
    h2: str,
    engine: str,
    use_ab: bool,
    use_null_move: bool,
    rows: int,
    cols: int,
    board: Optional[List[List[str]]] = None,
    python_exe: str = sys.executable,
) -> None:
    root = Path(__file__).resolve().parent
    current_board = board if board is not None else create_board(rows, cols)

    cmd_b = _build_agent_command(python_exe, root, P1, depth, h1, engine, use_ab, use_null_move)
    cmd_w = _build_agent_command(python_exe, root, P2, depth, h2, engine, use_ab, use_null_move)

    agent_b = _start_agent(cmd_b)
    agent_w = _start_agent(cmd_w)

    try:
        current = P1
        rounds = 0

        while True:
            winner = check_winner(current_board)
            if winner is not None:
                break

            if not get_moves(current_board, current):
                winner = other(current)
                break

            agent = agent_b if current == P1 else agent_w
            _send_board(agent, current_board)
            response = _read_move(agent)

            if response.startswith("DONE"):
                parts = response.split()
                winner = parts[1] if len(parts) > 1 else other(current)
                break

            move = _parse_move(response)
            if move is None:
                raise RuntimeError(f"Invalid move from agent {current}: {response!r}")

            legal_moves = get_moves(current_board, current)
            if move not in legal_moves:
                raise RuntimeError(f"Illegal move from agent {current}: {move}")

            current_board = apply_move(current_board, move, current)
            if current == P2:
                rounds += 1
            current = other(current)

        print(board_to_str(current_board))
        print(f"Rundy: {rounds} | Zwycięzca: {winner}")
    finally:
        for proc in (agent_b, agent_w):
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="referee",
        description="Arbiter for two Breakthrough extended agents.",
    )
    parser.add_argument("-d", "--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("-h1", "--heuristic1", default="adaptive")
    parser.add_argument("-h2", "--heuristic2", default="adaptive")
    parser.add_argument("--engine", choices=["minmax", "negamax"], default="minmax")
    parser.add_argument("--no-ab", action="store_true")
    parser.add_argument("--no-null-move", action="store_true")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS)
    parser.add_argument("--board-file", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    board = None
    if args.board_file is not None:
        board = read_board(args.board_file.read_text(encoding="utf-8").splitlines())

    run_match(
        depth=args.depth,
        h1=args.heuristic1,
        h2=args.heuristic2,
        engine=args.engine,
        use_ab=not args.no_ab,
        use_null_move=not args.no_null_move,
        rows=args.rows,
        cols=args.cols,
        board=board,
    )


if __name__ == "__main__":
    main()
