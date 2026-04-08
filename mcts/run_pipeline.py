"""
═══════════════════════════════════════════════════════════════════════
CATAN TRADE MCTS — Full Pipeline
═══════════════════════════════════════════════════════════════════════

  1. VALIDATE   — Run the hand tracker against omniscient data
  2. EXTRACT    — Pull trade training samples from game replays
  3. TRAIN      — Train the acceptance model and proposal policy
  4. SEARCH     — Run MCTS to find optimal trades at any game state

Usage:
  python -m mcts.run_pipeline --games-dir games --phase validate
  python -m mcts.run_pipeline --games-dir games --phase extract
  python -m mcts.run_pipeline --phase train
  python -m mcts.run_pipeline --phase search --game-file games/122373638.json --turn 30
  python -m mcts.run_pipeline --games-dir games --phase all
"""

import argparse
import glob
import json
import os
import sys
import time
import numpy as np
from pathlib import Path
from collections import Counter

import torch

from data.state import CatanState
from data.encoder import StateEncoder
from data.replay import GameReplay
from data.scoring import compute_label
from data.enums import Resource

from mcts.hand_tracker import HandTracker
from mcts.trade_encoder import Trade, TradeEncoder, generate_candidate_trades
from mcts.trade_models import (
    TradeAcceptanceModel, TradeProposalPolicy,
    generate_acceptance_samples, generate_proposal_samples,
    extract_trade_events, _get_log_entries,
    train_acceptance_model, train_proposal_policy,
)
from mcts.search import TradeMCTS, find_best_trade


# ═══════════════════════════════════════════════
# Colonist.io event parsing for hand tracking
# ═══════════════════════════════════════════════

def _parse_event_for_tracking(event: dict, observer_color: int) -> list[dict]:
    """
    Parse a single Colonist.io event into hand-tracker operations.

    Returns a list of tracker operations like:
      {'op': 'gain', 'color': 1, 'resource': 3, 'amount': 2}
      {'op': 'steal', 'thief': 3, 'victim': 1, 'resource': 4}  # known
      {'op': 'steal', 'thief': 3, 'victim': 1, 'resource': None}  # unknown
      {'op': 'set_hand', 'color': 1, 'cards': [1, 2, 5]}
    """
    ops = []
    sc = event.get('stateChange', {})
    log_entries = _get_log_entries(event)

    for log in log_entries:
        ltype = log['type']
        text = log['text']

        # ── Resource distribution (type 47) ──
        if ltype == 47:
            color = text.get('playerColor')
            cards = text.get('cardsToBroadcast', [])
            if color is not None and cards:
                for res in cards:
                    ops.append({'op': 'gain', 'color': color, 'resource': res, 'amount': 1})

        # ── Robber steal — three log entries per steal event ──
        # Type 14: steal visible to thief — cardEnums has the stolen cards,
        #          playerColor = VICTIM, specificRecipients = [thief]
        # Type 15: steal visible to victim — similar
        # Type 16: steal visible to others — cardBacks only (hidden),
        #          playerColorThief, playerColorVictim
        elif ltype == 16:
            thief = text.get('playerColorThief')
            victim = text.get('playerColorVictim')
            if thief is not None and victim is not None:
                # This is the "others see" log entry
                # If observer is thief or victim, we'll get type 14/15 with actual cards
                if observer_color != thief and observer_color != victim:
                    ops.append({
                        'op': 'steal', 'thief': thief, 'victim': victim,
                        'resource': None,
                    })

        elif ltype == 14:
            # Steal visible to thief — playerColor = victim who lost the card
            recipients = log.get('specificRecipients', [])
            victim = text.get('playerColor')
            card_enums = text.get('cardEnums', [])
            # The thief is in specificRecipients (or the 'from' field)
            thief = log.get('from')
            if thief is not None and victim is not None and card_enums:
                if observer_color == thief:
                    # Observer IS the thief — we know what was stolen
                    for card in card_enums:
                        ops.append({
                            'op': 'steal', 'thief': thief, 'victim': victim,
                            'resource': card,
                        })

        elif ltype == 15:
            # In steal context (specificRecipients set, not broadcast):
            # this is the victim's view of the steal
            recipients = log.get('specificRecipients', [])
            if recipients:  # only in steal context, not general discard
                thief = text.get('playerColor')  # confusingly, this is the THIEF here
                card_enums = text.get('cardEnums', [])
                if observer_color in recipients and thief is not None and card_enums:
                    # Observer IS the victim
                    victim = observer_color
                    for card in card_enums:
                        ops.append({
                            'op': 'steal', 'thief': thief, 'victim': victim,
                            'resource': card,
                        })

        # ── Discards on 7 (type 55 with areResourceCards) ──
        elif ltype == 55:
            if text.get('areResourceCards', False):
                color = text.get('playerColor')
                cards = text.get('cardEnums', [])
                if color is not None and cards:
                    card_counts = Counter(cards)
                    for res, amt in card_counts.items():
                        ops.append({'op': 'loss', 'color': color, 'resource': res, 'amount': amt})

        # ── Bank trade (type 116) ──
        elif ltype == 116:
            color = text.get('playerColor')
            given = text.get('givenCardEnums', [])
            received = text.get('receivedCardEnums', [])
            if color is not None:
                given_counts = Counter(given)
                received_counts = Counter(received)
                ops.append({
                    'op': 'bank_trade', 'color': color,
                    'gives': dict(given_counts), 'receives': dict(received_counts),
                })

        # ── Player trade completed (type 117) ──
        elif ltype == 117:
            creator = text.get('playerColorCreator')
            accepter = text.get('playerColorOffered')
            offered = text.get('offeredCardEnums', [])
            wanted = text.get('wantedCardEnums', [])
            if creator is not None and accepter is not None:
                ops.append({
                    'op': 'player_trade',
                    'player_a': creator,
                    'gives_a': dict(Counter(offered)),
                    'player_b': accepter,
                    'gives_b': dict(Counter(wanted)),
                })

    # ── Also check if playerStates has direct hand updates ──
    # (We prefer the log-based tracking, but this serves as a cross-check)

    return ops


# ═══════════════════════════════════════════════
# Phase 1: VALIDATE — Hand tracker accuracy
# ═══════════════════════════════════════════════

def validate_hand_tracker(games_dir: str, max_games: int = 100):
    """
    Run the partial-observation hand tracker alongside the omniscient
    game state and verify the true hand is always within the particle set.
    """
    print("\n" + "="*60)
    print("PHASE 1: Hand Tracker Validation")
    print("="*60)

    files = sorted(glob.glob(os.path.join(games_dir, '*.json')))[:max_games]
    print(f"Validating against {len(files)} games...")

    if not files:
        print(f"  ⚠ No JSON files found in {games_dir}")
        print(f"  Check that the path is correct and contains *.json files")
        return 0.0

    total_checks = 0
    total_hits = 0
    total_particles = []
    total_steal_events = 0
    games_with_errors = 0
    games_processed = 0

    for fi, fpath in enumerate(files):
        try:
            with open(fpath) as f:
                game_data = json.load(f)

            replay = GameReplay(game_data)
            play_order = replay.play_order

            if len(play_order) != 4:
                continue

            topo = replay.base_state.topology
            if topo.num_hexes != 19 or topo.num_corners != 54:
                continue

            # Pick a random player as our observer
            observer = play_order[0]
            tracker = HandTracker(observer, play_order)

            # Walk through events
            state = replay.base_state.copy()
            game_errors = 0

            for event in replay.events:
                # Parse event for tracking operations
                track_ops = _parse_event_for_tracking(event, observer)

                for op in track_ops:
                    if op['op'] == 'gain':
                        tracker.observe_resource_gain(op['color'], op['resource'], op['amount'])
                    elif op['op'] == 'loss':
                        tracker.observe_resource_loss(op['color'], op['resource'], op['amount'])
                    elif op['op'] == 'steal':
                        total_steal_events += 1
                        tracker.observe_steal(op['thief'], op['victim'], op['resource'])
                    elif op['op'] == 'bank_trade':
                        tracker.observe_bank_trade(op['color'], op['gives'], op['receives'])
                    elif op['op'] == 'player_trade':
                        tracker.observe_trade(
                            op['player_a'], op['gives_a'],
                            op['player_b'], op['gives_b'],
                        )

                # Apply event to omniscient state
                state.apply_event(event)

                # Verify every 10 events
                if state.events_applied % 10 == 0:
                    for color in play_order:
                        if color == observer:
                            continue

                        true_hand = state.players[color].resource_counts
                        total_checks += 1

                        found = False
                        for particle in tracker.particles:
                            if particle.hands[color].resource_counts == true_hand:
                                found = True
                                break

                        if found:
                            total_hits += 1
                        else:
                            game_errors += 1

                    total_particles.append(tracker.num_particles)

            if game_errors > 0:
                games_with_errors += 1
            games_processed += 1

        except Exception as e:
            if fi < 5:
                print(f"  Error processing {Path(fpath).name}: {e}")
                import traceback
                traceback.print_exc()
            continue

        if (fi + 1) % 20 == 0:
            acc = total_hits / max(total_checks, 1) * 100
            avg_p = np.mean(total_particles) if total_particles else 0
            print(f"  [{fi+1}/{len(files)}] Accuracy: {acc:.2f}% | "
                  f"Avg particles: {avg_p:.1f} | Steals: {total_steal_events}")

    accuracy = total_hits / max(total_checks, 1) * 100
    avg_particles = np.mean(total_particles) if total_particles else 0
    max_particles = max(total_particles) if total_particles else 0

    print(f"\n{'─'*40}")
    print(f"Hand Tracker Validation Results:")
    print(f"  Games processed: {games_processed}")
    print(f"  Total checks:    {total_checks}")
    print(f"  Accuracy:        {accuracy:.2f}%")
    print(f"  Games w/ errors: {games_with_errors}")
    print(f"  Steal events:    {total_steal_events}")
    print(f"  Avg particles:   {avg_particles:.1f}")
    print(f"  Max particles:   {max_particles}")
    print(f"{'─'*40}")

    if total_checks == 0:
        print("  ⚠ No checks were performed — verify event parsing")
    elif accuracy < 95:
        print("  ⚠ Accuracy below 95% — check event parsing logic")
    else:
        print("  ✓ Hand tracker is reliable for MCTS use")

    return accuracy


# ═══════════════════════════════════════════════
# Phase 2: EXTRACT — Training data
# ═══════════════════════════════════════════════

def extract_training_data(games_dir: str, output_dir: str = 'trade_data', max_games: int = None):
    print("\n" + "="*60)
    print("PHASE 2: Trade Data Extraction")
    print("="*60)

    os.makedirs(output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(games_dir, '*.json')))
    if max_games:
        files = files[:max_games]

    print(f"Processing {len(files)} games...")

    encoder = TradeEncoder()
    accept_features, accept_labels = [], []
    proposal_features, proposal_labels = [], []
    games_ok = 0

    for fi, fpath in enumerate(files):
        try:
            for sample in generate_acceptance_samples(fpath, encoder):
                accept_features.append(sample['features'])
                accept_labels.append(sample['accepted'])

            for sample in generate_proposal_samples(fpath, encoder):
                proposal_features.append(sample['features'])
                proposal_labels.append(sample['label'])

            games_ok += 1
        except Exception as e:
            if fi < 5:
                print(f"  Error on {Path(fpath).name}: {e}")
            continue

        if (fi + 1) % 500 == 0:
            print(f"  [{fi+1}/{len(files)}] games={games_ok}, "
                  f"accept={len(accept_labels)}, proposal={len(proposal_labels)}")

    if accept_features:
        X = np.stack(accept_features)
        y = np.array(accept_labels, dtype=np.float32)
        np.savez_compressed(os.path.join(output_dir, 'acceptance_data.npz'), features=X, labels=y)
        print(f"\n  Acceptance: {len(y)} samples, accept rate: {y.mean()*100:.1f}%, dim: {X.shape[1]}")
    else:
        print("  ⚠ No acceptance samples extracted")

    if proposal_features:
        X = np.stack(proposal_features)
        y = np.array(proposal_labels, dtype=np.float32)
        np.savez_compressed(os.path.join(output_dir, 'proposal_data.npz'), features=X, labels=y)
        print(f"  Proposal:   {len(y)} samples, trade rate: {y.mean()*100:.1f}%")
    else:
        print("  ⚠ No proposal samples extracted")

    print(f"\n  Saved to {output_dir}/")
    return output_dir


# ═══════════════════════════════════════════════
# Phase 3: TRAIN
# ═══════════════════════════════════════════════

def train_models(data_dir: str = 'trade_data', model_dir: str = 'trade_models',
                 epochs: int = 50, device: str = 'cpu'):
    print("\n" + "="*60)
    print("PHASE 3: Model Training")
    print("="*60)

    os.makedirs(model_dir, exist_ok=True)

    accept_path = os.path.join(data_dir, 'acceptance_data.npz')
    if os.path.exists(accept_path):
        print("\nTraining acceptance model...")
        data = np.load(accept_path)
        X, y = data['features'], data['labels']
        print(f"  Data: {X.shape[0]} samples, {X.shape[1]} features, accept rate: {y.mean()*100:.1f}%")

        model, history = train_acceptance_model(X, y, epochs=epochs, device=device)
        torch.save(model.state_dict(), os.path.join(model_dir, 'acceptance_model.pt'))
        print(f"  Final val_acc: {history['val_acc'][-1]:.4f}")
    else:
        print(f"  ⚠ No acceptance data at {accept_path}")

    proposal_path = os.path.join(data_dir, 'proposal_data.npz')
    if os.path.exists(proposal_path):
        print("\nTraining proposal policy...")
        data = np.load(proposal_path)
        X, y = data['features'], data['labels']
        print(f"  Data: {X.shape[0]} samples, {X.shape[1]} features")

        model, history = train_proposal_policy(X, y, epochs=epochs, device=device)
        torch.save(model.state_dict(), os.path.join(model_dir, 'proposal_policy.pt'))
        print(f"  Saved to {model_dir}/")
    else:
        print(f"  ⚠ No proposal data at {proposal_path}")


# ═══════════════════════════════════════════════
# Phase 4: SEARCH
# ═══════════════════════════════════════════════

def run_search(game_file: str, turn: int = 30, perspective: int = 0,
               model_dir: str = 'trade_models', iterations: int = 2000):
    print("\n" + "="*60)
    print("PHASE 4: MCTS Trade Search")
    print("="*60)

    replay = GameReplay.from_file(game_file)
    state = replay.replay_to_turn(turn)
    play_order = replay.play_order
    perspective_color = play_order[perspective]

    print(f"\nGame state at turn {turn}:")
    print(state.summary())
    print(f"\nSearching from Player {perspective_color}'s perspective...")

    # Build hand tracker by walking events up to this turn
    tracker = HandTracker(perspective_color, play_order)
    base_state = replay.base_state.copy()
    turn_event_idx = replay._turn_boundaries[min(turn, len(replay._turn_boundaries) - 1)]

    for i in range(turn_event_idx):
        event = replay.events[i]
        track_ops = _parse_event_for_tracking(event, perspective_color)

        for op in track_ops:
            if op['op'] == 'gain':
                tracker.observe_resource_gain(op['color'], op['resource'], op['amount'])
            elif op['op'] == 'loss':
                tracker.observe_resource_loss(op['color'], op['resource'], op['amount'])
            elif op['op'] == 'steal':
                tracker.observe_steal(op['thief'], op['victim'], op['resource'])
            elif op['op'] == 'bank_trade':
                tracker.observe_bank_trade(op['color'], op['gives'], op['receives'])
            elif op['op'] == 'player_trade':
                tracker.observe_trade(
                    op['player_a'], op['gives_a'],
                    op['player_b'], op['gives_b'],
                )

        base_state.apply_event(event)

    print(f"  Hand tracker: {tracker.num_particles} particles, "
          f"uncertainty: {tracker.uncertainty_level:.2f}")

    # Load models if available
    acceptance_model = None
    proposal_policy = None
    te = TradeEncoder()

    accept_path = os.path.join(model_dir, 'acceptance_model.pt')
    if os.path.exists(accept_path):
        acceptance_model = TradeAcceptanceModel(te.total_feature_size)
        acceptance_model.load_state_dict(torch.load(accept_path, weights_only=True))
        acceptance_model.eval()
        print("  Loaded acceptance model")

    proposal_path = os.path.join(model_dir, 'proposal_policy.pt')
    if os.path.exists(proposal_path):
        proposal_policy = TradeProposalPolicy(te.total_feature_size)
        proposal_policy.load_state_dict(torch.load(proposal_path, weights_only=True))
        proposal_policy.eval()
        print("  Loaded proposal policy")

    print(f"\nRunning MCTS with {iterations} iterations...")
    start = time.time()

    best_trade = find_best_trade(
        state=state,
        perspective_color=perspective_color,
        hand_tracker=tracker,
        acceptance_model=acceptance_model,
        proposal_policy=proposal_policy,
        iterations=iterations,
        verbose=True,
    )

    elapsed = time.time() - start
    print(f"Search completed in {elapsed:.2f}s")

    if best_trade is not None:
        print(f"\n→ Best trade: {best_trade}")
    else:
        print(f"\n→ Recommendation: Don't trade this turn")

    # Show what actually happened
    print(f"\n── What actually happened in the game ──")
    with open(game_file) as f:
        game_data = json.load(f)
    trade_events = extract_trade_events(game_data)
    for te_data in trade_events:
        if te_data['proposer_color'] == perspective_color:
            ev_state = replay.replay_to_event(te_data['event_idx'])
            if abs(ev_state.current_turn - turn) <= 2:
                offering = ', '.join(f'{v} {Resource(k).name}' for k, v in te_data['offering'].items())
                requesting = ', '.join(f'{v} {Resource(k).name}' for k, v in te_data['requesting'].items())
                completed = "✓ completed" if te_data['completed'] else "✗ rejected"
                print(f"  Turn ~{ev_state.current_turn}: offered [{offering}] for [{requesting}] — {completed}")

    return best_trade


# ═══════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Catan Trade MCTS Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m mcts.run_pipeline --games-dir games --phase validate
  python -m mcts.run_pipeline --games-dir games --phase extract
  python -m mcts.run_pipeline --phase train
  python -m mcts.run_pipeline --phase search --game-file games/122373638.json --turn 30
  python -m mcts.run_pipeline --games-dir games --phase all
        """,
    )
    parser.add_argument('--games-dir', type=str, default='games', help='Directory with game JSONs')
    parser.add_argument('--phase', type=str, default='all',
                        choices=['validate', 'extract', 'train', 'search', 'all'])
    parser.add_argument('--max-games', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--game-file', type=str, help='Game JSON for search phase')
    parser.add_argument('--turn', type=int, default=30)
    parser.add_argument('--iterations', type=int, default=2000)
    parser.add_argument('--data-dir', type=str, default='trade_data')
    parser.add_argument('--model-dir', type=str, default='trade_models')

    args = parser.parse_args()

    if args.phase in ('validate', 'all'):
        validate_hand_tracker(args.games_dir, args.max_games or 100)

    if args.phase in ('extract', 'all'):
        extract_training_data(args.games_dir, args.data_dir, args.max_games)

    if args.phase in ('train', 'all'):
        train_models(args.data_dir, args.model_dir, args.epochs, args.device)

    if args.phase in ('search', 'all'):
        game_file = args.game_file
        if not game_file:
            files = sorted(glob.glob(os.path.join(args.games_dir, '*.json')))
            if files:
                game_file = files[0]
        if game_file:
            run_search(game_file, args.turn, model_dir=args.model_dir, iterations=args.iterations)
        else:
            print("  ⚠ No game file specified for search phase")


if __name__ == '__main__':
    main()
