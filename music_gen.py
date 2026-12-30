import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from music21 import chord, converter, corpus, instrument, interval, note, pitch, stream, tempo

SEQ_LEN = 32
MIDI_DIR = Path("midi_songs")
CHECKPOINT = Path("music_model.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- 1. Data collection and preprocessing ----------
def find_files(limit):
    """Use your own MIDI files if present, else the Bach pieces bundled with music21."""
    own = sorted(p for p in MIDI_DIR.glob("**/*") if p.suffix.lower() in (".mid", ".midi"))
    if own:
        print(f"Using {len(own)} MIDI files from {MIDI_DIR}/")
        return own[:limit]
    print("No MIDI files found, using the Bach corpus from music21")
    return corpus.getComposer("bach")[:limit]


def to_tokens(path):
    """Turn one piece into tokens such as '48.64|1.0' (pitches | length in beats)."""
    score = converter.parse(path)
    # Move every piece to C major / A minor so the model has less to learn
    key = score.analyze("key")
    target = pitch.Pitch("C" if key.mode == "major" else "A")
    score = score.transpose(interval.Interval(key.tonic, target))

    tokens = []
    for el in score.chordify().flatten().notes:
        midis = sorted({p.midi for p in el.pitches})
        if len(midis) > 2:  # keep bass and melody to limit the vocabulary
            midis = [midis[0], midis[-1]]
        length = min(max(round(float(el.duration.quarterLength) * 4) / 4, 0.25), 4.0)
        tokens.append(".".join(map(str, midis)) + f"|{length}")
    return tokens


def load_songs(limit):
    songs = []
    for i, path in enumerate(find_files(limit), 1):
        try:
            tokens = to_tokens(path)
            if len(tokens) > SEQ_LEN:
                songs.append(tokens)
        except Exception as err:
            print(f"Skipped {path}: {err}")
        if i % 20 == 0:
            print(f"Processed {i} files")
    if len(songs) < 2:
        raise SystemExit("Need at least 2 usable pieces to train.")
    return songs


def make_dataset(songs, to_id):
    x, y = [], []
    for song in songs:
        ids = [to_id[t] for t in song]
        for i in range(len(ids) - SEQ_LEN):
            x.append(ids[i:i + SEQ_LEN])
            y.append(ids[i + 1:i + SEQ_LEN + 1])  # same window shifted by one
    return TensorDataset(torch.tensor(x), torch.tensor(y))


# ---------- 2. Model ----------
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 128)
        self.lstm = nn.LSTM(128, 256, num_layers=2, batch_first=True, dropout=0.3)
        self.out = nn.Linear(256, vocab_size)

    def forward(self, x, state=None):
        h, state = self.lstm(self.embed(x), state)
        return self.out(h), state


# ---------- 3. Training ----------
def run_epoch(model, loader, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits, _ = model(x)
            loss = loss_fn(logits.flatten(0, 1), y.flatten())
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
    return total / count


def train(epochs, limit):
    songs = load_songs(limit)
    vocab = sorted({t for song in songs for t in song})
    to_id = {t: i for i, t in enumerate(vocab)}

    random.seed(42)
    random.shuffle(songs)
    n_val = max(1, len(songs) // 10)  # split by piece, so no overlap
    train_loader = DataLoader(make_dataset(songs[n_val:], to_id), batch_size=64, shuffle=True)
    val_loader = DataLoader(make_dataset(songs[:n_val], to_id), batch_size=64)
    print(f"Pieces: {len(songs)} | Vocabulary: {len(vocab)} | Device: {DEVICE}")

    model = MusicLSTM(len(vocab)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn)
        print(f"Epoch {epoch}/{epochs}  train {train_loss:.3f}  val {val_loss:.3f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "vocab": vocab,
                        "seeds": [s[:SEQ_LEN] for s in songs]}, CHECKPOINT)
    print(f"Best model saved to {CHECKPOINT}")


# ---------- 4. Generation and MIDI export ----------
@torch.no_grad()
def generate(length, temperature, bpm, output):
    if not CHECKPOINT.exists():
        raise SystemExit("Train the model first: python music_gen.py train")
    data = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    vocab = data["vocab"]
    to_id = {t: i for i, t in enumerate(vocab)}
    model = MusicLSTM(len(vocab)).to(DEVICE)
    model.load_state_dict(data["model"])
    model.eval()

    seed = random.choice(data["seeds"])[:8]
    x = torch.tensor([[to_id[t] for t in seed]], device=DEVICE)
    state, result = None, []
    for _ in range(length):
        logits, state = model(x, state)
        scores = logits[0, -1] / temperature
        top, idx = scores.topk(min(20, len(vocab)))
        x = idx[torch.multinomial(top.softmax(0), 1)].view(1, 1)
        result.append(vocab[x.item()])

    part = stream.Part()
    part.append(instrument.Piano())
    part.append(tempo.MetronomeMark(number=bpm))
    for token in result:
        pitches, beats = token.split("|")
        midis = [int(p) for p in pitches.split(".")]
        el = note.Note(midis[0]) if len(midis) == 1 else chord.Chord(midis)
        el.duration.quarterLength = float(beats)
        part.append(el)
    part.write("midi", fp=output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM music generator")
    parser.add_argument("mode", choices=["train", "generate"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--limit", type=int, default=150, help="max pieces to load")
    parser.add_argument("--length", type=int, default=200, help="notes to generate")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--bpm", type=int, default=90)
    parser.add_argument("--output", default="generated.mid")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.epochs, args.limit)
    else:
        generate(args.length, args.temperature, args.bpm, args.output)
