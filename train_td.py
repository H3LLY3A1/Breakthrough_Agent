import argparse
import random
from typing import List, Optional, Tuple

from config import P1, P2
from core.board import copy_board, create_board
from core.moves import apply_move, get_moves
from core.rules import check_winner, other
from algorithm import minmax as minmax_engine
from algorithm import negamax as negamax_engine
from algorithm.heuristics import (
    HEURISTICS,
    advancement,
    auto_calibrate_feature_scales,
    structure,
    threat_safety,
    material,
    get_learned_feature_scales,
    h_learned,
    load_learned_weights,
    save_learned_weights,
    td_update,
)


def _pick_engine(name: str):
    return negamax_engine if name == 'negamax' else minmax_engine


Sample = Tuple[List[List[str]], str]


def _choose_move(engine_name: str, engine, board, depth, current, use_ab, use_null_move):
    if engine_name == 'negamax':
        return engine.choose_move(
            board, depth, current, h_learned,
            use_ab=use_ab,
            use_null_move=use_null_move,
        )
    return engine.choose_move(board, depth, current, h_learned, use_ab)


def _choose_move_with_hfn(engine_name: str, engine, board, depth, current,
                          hfn, use_ab, use_null_move):
    if engine_name == 'negamax':
        return engine.choose_move(
            board, depth, current, hfn,
            use_ab=use_ab,
            use_null_move=use_null_move,
        )
    return engine.choose_move(board, depth, current, hfn, use_ab)


def _apply_random_opening(board, start_player: str, opening_plies: int):
    current = start_player
    for _ in range(max(0, opening_plies)):
        winner = check_winner(board)
        if winner is not None:
            break
        legal = get_moves(board, current)
        if not legal:
            break
        board = apply_move(board, random.choice(legal), current)
        current = other(current)
    return board, current


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _shaping_reward( # oblicza nagrodę kształtującą na podstawie zmian w cechach między dwoma stanami planszy
    prev_board,
    next_board,
    player: str,
    shape_adv: float,
    shape_mat: float,
    shape_struct: float,
    shape_threat: float,
    shape_clip: float,
) -> float:
    adv_delta = advancement(next_board, player) - advancement(prev_board, player) # ocena postępu: im bliżej celu, tym lepiej
    mat_delta = material(next_board, player) - material(prev_board, player) # ocena materiału: różnica w liczbie pionków, im więcej naszych pionków w porównaniu do przeciwnika, tym lepiej
    struct_delta = structure(next_board, player) - structure(prev_board, player) # ocena struktury: zmiany w formacji pionków, np. tworzenie silnych formacji lub unikanie słabych
    threat_delta = threat_safety(next_board, player) - threat_safety(prev_board, player) # ocena zagrożeń: zmiany w bezpieczeństwie naszych pionków, np. unikanie sytuacji, w których przeciwnik może łatwo zbić nasze pionki

    r = (
        shape_adv * adv_delta
        + shape_mat * mat_delta
        + shape_struct * struct_delta
        + shape_threat * threat_delta
    )
    return _clip(r, -shape_clip, shape_clip) # ogranicza nagrodę kształtującą do zakresu [-shape_clip, shape_clip]


def _collect_samples( # zbiera próbki stanów planszy i graczy z gier samodzielnych, używając wybranego silnika do generowania ruchów
    episodes: int,
    depth: int,
    engine_name: str,
    use_ab: bool,
    use_null_move: bool,
    epsilon: float,
    sample_cap: int,
    opening_plies: int,
) -> List[Sample]:
    engine = _pick_engine(engine_name)
    samples: List[Sample] = []

    for _ in range(episodes):
        if len(samples) >= sample_cap:
            break
        board = create_board()
        current = P1
        engine.reset_stats()
        board, current = _apply_random_opening(board, current, opening_plies)

        while True:
            winner = check_winner(board)
            if winner is not None:
                break

            legal = get_moves(board, current)
            if not legal:
                break

            samples.append((copy_board(board), current))
            if len(samples) >= sample_cap:
                break

            if random.random() < epsilon:
                move = random.choice(legal)
            else:
                move = _choose_move(engine_name, engine, board, depth, current, use_ab, use_null_move)

            if move is None:
                break

            board = apply_move(board, move, current)
            current = other(current)

    return samples


def train(
    episodes: int,
    depth: int,
    engine_name: str,
    use_ab: bool,
    use_null_move: bool,
    epsilon: float,
    lr: float,
    gamma: float,
    seed: int,
    auto_scale: bool,
    scale_samples: int,
    scale_episodes: int,
    opening_plies: int,
    opponent_pool: List[str],
    reward_shaping: bool,
    shape_weight: float,
    shape_adv: float,
    shape_mat: float,
    shape_struct: float,
    shape_threat: float,
    shape_clip: float,
) -> None:
    random.seed(seed)
    load_learned_weights()

    engine = _pick_engine(engine_name)

    if auto_scale:
        samples = _collect_samples(
            episodes=scale_episodes,
            depth=max(1, depth - 1),
            engine_name=engine_name,
            use_ab=use_ab,
            use_null_move=use_null_move,
            epsilon=max(epsilon, 0.2),
            sample_cap=scale_samples,
            opening_plies=opening_plies,
        )
        scales = auto_calibrate_feature_scales(samples)
        print(f"Auto-calibrated feature scales from {len(samples)} samples: {scales}")
    else:
        print(f"Using existing feature scales: {get_learned_feature_scales()}")

    p1_wins = 0
    p2_wins = 0

    for ep in range(1, episodes + 1):
        board = create_board()
        current = P1
        winner = None
        engine.reset_stats()

        learned_player = P1 if random.random() < 0.5 else P2
        opponent_h_name = random.choice(opponent_pool)
        opponent_hfn = HEURISTICS[opponent_h_name]
        board, current = _apply_random_opening(board, current, opening_plies)

        while True:
            winner = check_winner(board)
            if winner is not None:
                break

            legal = get_moves(board, current)
            if not legal:
                winner = other(current)
                break

            if current == learned_player:
                if random.random() < epsilon: # losowy ruch dla eksploracji
                    move = random.choice(legal)
                else: # ruch według aktualnej heurystyki i silnika
                    move = _choose_move(engine_name, engine, board, depth, current, use_ab, use_null_move)
            else:
                move = _choose_move_with_hfn( # ruch przeciwnika według wybranej heurystyki
                    engine_name, engine, board, depth, current,
                    opponent_hfn, use_ab, use_null_move,
                )

            if move is None:
                winner = other(current)
                break

            next_board = apply_move(board, move, current)
            next_winner = check_winner(next_board)

            if current == learned_player:
                if next_winner == learned_player:
                    terminal_reward = 1.0 # nagroda za wygraną
                elif next_winner == other(learned_player):
                    terminal_reward = -1.0 # kara za przegraną
                else:
                    terminal_reward = 0.0 # brak nagrody w przypadku kontynuacji gry

                shaping = 0.0
                if reward_shaping and next_winner is None:
                    shaping = _shaping_reward(
                        board,
                        next_board,
                        learned_player,
                        shape_adv=shape_adv,
                        shape_mat=shape_mat,
                        shape_struct=shape_struct,
                        shape_threat=shape_threat,
                        shape_clip=shape_clip,
                    )

                reward = terminal_reward + shape_weight * shaping

                td_update(
                    board,
                    next_board,
                    learned_player,
                    reward=reward,
                    terminal=(next_winner is not None),
                    lr=lr,
                    gamma=gamma,
                )

            board = next_board
            current = other(current)

        if winner == P1:
            p1_wins += 1
        elif winner == P2:
            p2_wins += 1

        if ep % max(1, episodes // 10) == 0:
            print(
                f"Episode {ep}/{episodes} | "
                f"P1 wins: {p1_wins} | P2 wins: {p2_wins} | "
                f"last_opp={opponent_h_name}"
            )

    save_learned_weights()
    print("Saved updated weights to algorithm/learned_weights.json")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='train_td',
        description='Self-play TD(0) training for learned heuristic weights.',
    )
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--depth', type=int, default=2)
    p.add_argument('--engine', choices=['minmax', 'negamax'], default='negamax')
    p.add_argument('--no-ab', action='store_true')
    p.add_argument('--no-null-move', action='store_true')
    p.add_argument('--epsilon', type=float, default=0.10)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--gamma', type=float, default=0.95)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-auto-scale', action='store_true')
    p.add_argument('--scale-samples', type=int, default=3000)
    p.add_argument('--scale-episodes', type=int, default=100)
    p.add_argument('--opening-plies', type=int, default=4)
    p.add_argument('--opponents', default='adaptive,corridor,balanced,learned')
    p.add_argument('--reward-shaping', action='store_true')
    p.add_argument('--shape-weight', type=float, default=0.25)
    p.add_argument('--shape-adv', type=float, default=0.008)
    p.add_argument('--shape-mat', type=float, default=0.015)
    p.add_argument('--shape-struct', type=float, default=0.004)
    p.add_argument('--shape-threat', type=float, default=0.004)
    p.add_argument('--shape-clip', type=float, default=0.05)
    return p


def main() -> None:
    args = build_parser().parse_args()
    pool = [name.strip() for name in args.opponents.split(',') if name.strip()]
    for name in pool:
        if name not in HEURISTICS:
            raise ValueError(f"Unknown heuristic in --opponents: {name}")

    train(
        episodes=args.episodes,
        depth=args.depth,
        engine_name=args.engine,
        use_ab=not args.no_ab,
        use_null_move=not args.no_null_move,
        epsilon=args.epsilon,
        lr=args.lr,
        gamma=args.gamma,
        seed=args.seed,
        auto_scale=not args.no_auto_scale,
        scale_samples=args.scale_samples,
        scale_episodes=args.scale_episodes,
        opening_plies=args.opening_plies,
        opponent_pool=pool,
        reward_shaping=args.reward_shaping,
        shape_weight=args.shape_weight,
        shape_adv=args.shape_adv,
        shape_mat=args.shape_mat,
        shape_struct=args.shape_struct,
        shape_threat=args.shape_threat,
        shape_clip=args.shape_clip,
    )


if __name__ == '__main__':
    main()
