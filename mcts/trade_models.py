"""
Trade models for MCTS:

1. TradeAcceptanceModel — P(accept | state, trade, responder)
2. TradeProposalPolicy — P(trade | state, proposer)

Colonist.io event format:
  - gameLogState type 118 = trade offer (playerColor, offeredCardEnums, wantedCardEnums)
  - gameLogState type 117 = trade completed (playerColorCreator, playerColorOffered)
  - gameLogState type 116 = bank trade (playerColor, givenCardEnums, receivedCardEnums)
  - tradeState.activeOffers.{id}.playerResponses = {color: 0=pending, 1=accept, 2=reject}
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from typing import Iterator, Optional
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from data.state import CatanState
from data.encoder import StateEncoder
from data.replay import GameReplay
from data.enums import Resource

from mcts.trade_encoder import Trade, TradeEncoder


# ═══════════════════════════════════════════════
# Colonist.io event parsing helpers
# ═══════════════════════════════════════════════

def _get_log_entries(event: dict) -> list[dict]:
    """Extract all gameLogState entries from an event."""
    sc = event.get('stateChange', {})
    gls = sc.get('gameLogState', {})
    entries = []
    for key in sorted(gls.keys(), key=lambda k: int(k) if k.isdigit() else 0):
        entry = gls[key]
        if isinstance(entry, dict) and 'text' in entry:
            text = entry.get('text', {})
            if isinstance(text, dict):
                entries.append({
                    'log_key': key,
                    'from': entry.get('from'),
                    'type': text.get('type'),
                    'text': text,
                    'toSpectators': entry.get('toSpectators'),
                    'specificRecipients': entry.get('specificRecipients'),
                })
    return entries


def _cards_to_resource_counts(card_list: list[int]) -> dict[int, int]:
    """Convert [1, 2, 2, 4] → {1: 1, 2: 2, 4: 1}."""
    counts = {}
    for card in card_list:
        counts[card] = counts.get(card, 0) + 1
    return counts


# ═══════════════════════════════════════════════
# Training data extraction from game replays
# ═══════════════════════════════════════════════

def extract_trade_events(game_data: dict) -> list[dict]:
    """
    Walk the event log and extract trade-related events.

    Colonist.io trade flow:
    1. Type 118 (TRADE_OFFER): player proposes a trade
       - tradeState.activeOffers has offer details
    2. playerResponses update: others accept (1) or reject (2)
    3. Type 117 (TRADE_COMPLETED): trade goes through
       - has playerColorCreator, playerColorOffered

    Type 116 = bank trade (separate from player trades)
    """
    events = game_data['data']['eventHistory']['events']
    trade_events = []

    # Track active offers and their details
    known_offers: dict[str, dict] = {}

    for i, event in enumerate(events):
        sc = event.get('stateChange', {})
        log_entries = _get_log_entries(event)

        # ── Track trade offers from tradeState ──
        trade_state = sc.get('tradeState', {})
        active_offers = trade_state.get('activeOffers', {})

        for offer_id, offer_data in active_offers.items():
            if offer_data is None:
                # Offer removed (expired/cancelled)
                if offer_id in known_offers:
                    offer = known_offers[offer_id]
                    if not offer.get('completed', False):
                        trade_events.append({
                            'event_idx': offer['event_idx'],
                            'proposer_color': offer['creator'],
                            'offering': _cards_to_resource_counts(offer.get('offeredResources', [])),
                            'requesting': _cards_to_resource_counts(offer.get('wantedResources', [])),
                            'responses': offer.get('player_responses', {}),
                            'completed': False,
                            'completion_event_idx': i,
                        })
                    del known_offers[offer_id]
                continue

            if isinstance(offer_data, dict):
                if 'creator' in offer_data:
                    # New offer with full details
                    known_offers[offer_id] = {
                        'creator': offer_data['creator'],
                        'offeredResources': offer_data.get('offeredResources', []),
                        'wantedResources': offer_data.get('wantedResources', []),
                        'player_responses': {},
                        'event_idx': i,
                        'completed': False,
                    }

                # Track response updates (0=pending, 1=accept, 2=reject)
                responses = offer_data.get('playerResponses', {})
                if offer_id in known_offers and responses:
                    for color_str, response_val in responses.items():
                        color = int(color_str)
                        if response_val == 1:
                            known_offers[offer_id]['player_responses'][color] = True
                        elif response_val == 2:
                            known_offers[offer_id]['player_responses'][color] = False

        # ── Check for trade completions (type 117) ──
        for log in log_entries:
            if log['type'] == 117:
                text = log['text']
                creator = text.get('playerColorCreator')
                accepter = text.get('playerColorOffered')
                offered = text.get('offeredCardEnums', [])
                wanted = text.get('wantedCardEnums', [])

                if creator is not None and accepter is not None:
                    # Find the matching active offer
                    matching_id = None
                    for oid, odata in known_offers.items():
                        if odata['creator'] == creator:
                            matching_id = oid
                            break

                    responses = {}
                    offer_event_idx = i
                    if matching_id and matching_id in known_offers:
                        responses = dict(known_offers[matching_id].get('player_responses', {}))
                        offer_event_idx = known_offers[matching_id]['event_idx']
                        known_offers[matching_id]['completed'] = True

                    responses[accepter] = True

                    trade_events.append({
                        'event_idx': offer_event_idx,
                        'proposer_color': creator,
                        'accepter_color': accepter,
                        'offering': _cards_to_resource_counts(offered),
                        'requesting': _cards_to_resource_counts(wanted),
                        'responses': responses,
                        'completed': True,
                        'completion_event_idx': i,
                    })

    return trade_events


def generate_acceptance_samples(
    game_path: str | Path,
    encoder: Optional[TradeEncoder] = None,
) -> Iterator[dict]:
    """Generate (features, accepted) samples for the acceptance model."""
    encoder = encoder or TradeEncoder()

    with open(game_path, 'r') as f:
        game_data = json.load(f)

    replay = GameReplay(game_data)
    if replay.winner_color is None or len(replay.play_order) != 4:
        return

    topo = replay.base_state.topology
    if topo.num_hexes != 19 or topo.num_corners != 54 or topo.num_edges != 72:
        return

    trade_events = extract_trade_events(game_data)
    if not trade_events:
        return

    for te in trade_events:
        if te['proposer_color'] is None:
            continue
        if not te['offering'] or not te['requesting']:
            continue

        state = replay.replay_to_event(te['event_idx'])
        proposer_color = te['proposer_color']

        for color in state.player_colors:
            if color == proposer_color:
                continue

            trade = Trade(
                proposer_color=proposer_color,
                responder_color=color,
                offering=te['offering'],
                requesting=te['requesting'],
            )

            features = encoder.encode_for_acceptance(state, trade, color)
            accepted = float(te['responses'].get(color, False))

            yield {
                'features': features,
                'accepted': accepted,
                'proposer_color': proposer_color,
                'responder_color': color,
                'trade_completed': te['completed'],
                'turn': state.current_turn,
            }


def generate_proposal_samples(
    game_path: str | Path,
    encoder: Optional[TradeEncoder] = None,
) -> Iterator[dict]:
    """Generate samples for the proposal policy."""
    encoder = encoder or TradeEncoder()

    with open(game_path, 'r') as f:
        game_data = json.load(f)

    replay = GameReplay(game_data)
    if replay.winner_color is None or len(replay.play_order) != 4:
        return

    topo = replay.base_state.topology
    if topo.num_hexes != 19 or topo.num_corners != 54 or topo.num_edges != 72:
        return

    trade_events = extract_trade_events(game_data)

    # Map trades to approximate turns
    trade_by_turn: dict[int, dict] = {}
    for te in trade_events:
        state_at = replay.replay_to_event(te['event_idx'])
        turn = state_at.current_turn
        if turn not in trade_by_turn:
            trade_by_turn[turn] = te

    for turn_idx in range(1, len(replay._turn_boundaries)):
        state = replay.replay_to_turn(turn_idx)
        if state.is_setup_phase():
            continue

        current_player = state.current_player_color

        if state.current_turn in trade_by_turn:
            te = trade_by_turn[state.current_turn]
            if te['proposer_color'] == current_player:
                for color in state.player_colors:
                    if color == current_player:
                        continue
                    trade = Trade(
                        proposer_color=current_player,
                        responder_color=color,
                        offering=te['offering'],
                        requesting=te['requesting'],
                    )
                    features = encoder.encode_for_proposal(state, trade, current_player)
                    yield {
                        'features': features,
                        'label': 1.0,
                        'proposer_color': current_player,
                        'turn': state.current_turn,
                    }
                    break
                continue

        features = encoder.encode_for_proposal(state, None, current_player)
        yield {
            'features': features,
            'label': 0.0,
            'proposer_color': current_player,
            'turn': state.current_turn,
        }


# ═══════════════════════════════════════════════
# PyTorch models
# ═══════════════════════════════════════════════

class TradeAcceptanceModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 2)
        self.fc4 = nn.Linear(hidden_dim // 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        h = F.relu(self.bn1(self.fc1(x)))
        h = self.dropout(h)
        residual = self.skip(h)
        h = F.relu(self.bn2(self.fc2(h)))
        h = self.dropout(h) + residual
        h = F.relu(self.bn3(self.fc3(h)))
        h = self.dropout(h)
        return torch.sigmoid(self.fc4(h)).squeeze(-1)

    def predict(self, features: np.ndarray) -> float:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            return self.forward(x).item()


class TradeProposalPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 2)
        self.fc4 = nn.Linear(hidden_dim // 2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        h = F.relu(self.bn1(self.fc1(x)))
        h = self.dropout(h)
        h = F.relu(self.bn2(self.fc2(h)))
        h = self.dropout(h)
        h = F.relu(self.bn3(self.fc3(h)))
        h = self.dropout(h)
        return self.fc4(h).squeeze(-1)

    def score_trades(self, features_list: list[np.ndarray]) -> list[float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(np.stack(features_list), dtype=torch.float32)
            return self.forward(x).tolist()


# ═══════════════════════════════════════════════
# Training utilities
# ═══════════════════════════════════════════════

class TradeDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def train_acceptance_model(
    features: np.ndarray, labels: np.ndarray,
    epochs: int = 50, batch_size: int = 256, lr: float = 1e-3,
    val_split: float = 0.15, device: str = 'cpu',
) -> tuple[TradeAcceptanceModel, dict]:
    n = len(labels)
    indices = np.random.permutation(n)
    val_n = int(n * val_split)
    val_idx, train_idx = indices[:val_n], indices[val_n:]

    train_ds = TradeDataset(features[train_idx], labels[train_idx])
    val_ds = TradeDataset(features[val_idx], labels[val_idx])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    model = TradeAcceptanceModel(features.shape[1]).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X, y in train_dl:
            X, y = X.to(device), y.to(device)
            loss = criterion(model(X), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            train_loss += loss.item() * len(y)
        train_loss /= len(train_ds)

        model.eval()
        val_loss, all_preds, all_labels = 0.0, [], []
        with torch.no_grad():
            for X, y in val_dl:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                val_loss += criterion(pred, y).item() * len(y)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        val_loss /= len(val_ds)
        acc = sum((1 if p > 0.5 else 0) == int(l) for p, l in zip(all_preds, all_labels)) / len(all_labels)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(acc)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs} — train: {train_loss:.4f}, val: {val_loss:.4f}, acc: {acc:.4f}')

    return model, history


def train_proposal_policy(
    features: np.ndarray, labels: np.ndarray,
    epochs: int = 50, batch_size: int = 256, lr: float = 1e-3,
    val_split: float = 0.15, device: str = 'cpu',
) -> tuple[TradeProposalPolicy, dict]:
    n = len(labels)
    indices = np.random.permutation(n)
    val_n = int(n * val_split)
    val_idx, train_idx = indices[:val_n], indices[val_n:]

    train_ds = TradeDataset(features[train_idx], labels[train_idx])
    val_ds = TradeDataset(features[val_idx], labels[val_idx])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    model = TradeProposalPolicy(features.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X, y in train_dl:
            X, y = X.to(device), y.to(device)
            loss = criterion(model(X), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            train_loss += loss.item() * len(y)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X, y in val_dl:
                X, y = X.to(device), y.to(device)
                val_loss += criterion(model(X), y).item() * len(y)
        val_loss /= len(val_ds)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs} — train: {train_loss:.4f}, val: {val_loss:.4f}')

    return model, history
