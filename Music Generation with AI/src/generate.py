# src/generate.py
import pickle
import numpy as np
import argparse
import os
from music21 import instrument, note, chord, stream
from tensorflow.keras.models import load_model

MODEL_DIR = "models"
NOTES_FILE = "data/notes.pkl"
DEFAULT_OUTPUT = "generated.mid"

def sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-9) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

def generate(output_path=DEFAULT_OUTPUT, length=500, temperature=1.0):
    # load notes and mapping
    with open(NOTES_FILE, "rb") as f:
        notes = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "note_to_int.pkl"), "rb") as f:
        note_to_int = pickle.load(f)
    int_to_note = {v: k for k, v in note_to_int.items()}
    n_vocab = len(note_to_int)

    # pick a random seed sequence
    seq_length = 100
    start = np.random.randint(0, len(notes) - seq_length - 1)
    pattern = notes[start:start + seq_length]
    network_input = [note_to_int[n] for n in pattern]

    # load model (try to find final_model.h5)
    model_path = os.path.join(MODEL_DIR, "final_model.h5")
    if not os.path.exists(model_path):
        # try to find a weights file
        candidates = [f for f in os.listdir(MODEL_DIR) if f.endswith(".hdf5")]
        if not candidates:
            raise RuntimeError("No model found in models/. Train a model first.")
        model_path = os.path.join(MODEL_DIR, candidates[-1])
    model = load_model(model_path)

    prediction_output = []
    for i in range(length):
        input_seq = np.reshape(network_input, (1, len(network_input), 1)) / float(n_vocab)
        prediction = model.predict(input_seq, verbose=0)[0]
        index = sample(prediction, temperature)
        result = int_to_note[index]
        prediction_output.append(result)
        network_input.append(index)
        network_input = network_input[1:]

    # convert predictions to MIDI
    offset = 0
    output_notes = []
    for pattern in prediction_output:
        if "." in pattern or pattern.isdigit():
            notes_in_chord = pattern.split(".")
            notes_in_chord = [int(n) for n in notes_in_chord]
            c = chord.Chord(notes_in_chord)
            c.offset = offset
            output_notes.append(c)
        else:
            n = note.Note(pattern)
            n.offset = offset
            n.storedInstrument = instrument.Piano()
            output_notes.append(n)
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=output_path)
    print("Saved generated MIDI to", output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUTPUT)
    parser.add_argument("--len", type=int, default=500)
    parser.add_argument("--temp", type=float, default=1.0)
    args = parser.parse_args()
    generate(output_path=args.out, length=args.len, temperature=args.temp)
