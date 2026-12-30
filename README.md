# AI Music Generation (CodeAlpha Task 3)

An LSTM learns note patterns from classical music and generates new MIDI pieces.

## Run
    pip install -r requirements.txt
    python music_gen.py train
    python music_gen.py generate

To train on your own data, put `.mid` files in a `midi_songs/` folder.
Without it, the Bach pieces bundled with music21 are used.

## How it works
1. **Data:** MIDI files, or the music21 Bach corpus (MusicXML).
2. **Preprocessing:** transpose to C major / A minor, turn each piece into
   (pitches, duration) tokens, keeping bass and melody.
3. **Model:** embedding, 2-layer LSTM, linear output; predicts the next token.
4. **Training:** cross-entropy loss; the best model on unseen pieces is saved.
5. **Generation:** top-k sampling with temperature, then export to MIDI.

## Play the output
Open `generated.mid` in MuseScore (which can also export WAV/MP3) or any MIDI player.
