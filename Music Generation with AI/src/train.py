# src/train.py
import pickle
import numpy as np
import os
import argparse
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

NOTES_FILE = "data/notes.pkl"
MODEL_DIR = "models"
SEQ_LENGTH = 100  # you can reduce to 50 for smaller datasets / faster runs

def prepare_sequences(notes, seq_length=SEQ_LENGTH):
    pitchnames = sorted(set(notes))
    n_vocab = len(pitchnames)
    note_to_int = {note: number for number, note in enumerate(pitchnames)}

    network_input = []
    network_output = []
    for i in range(len(notes) - seq_length):
        seq_in = notes[i:i + seq_length]
        seq_out = notes[i + seq_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    if n_patterns == 0:
        raise RuntimeError("Not enough notes to create training sequences. Reduce SEQ_LENGTH or add more MIDI files.")

    X = np.reshape(network_input, (n_patterns, seq_length, 1)) / float(n_vocab)
    y = to_categorical(network_output, num_classes=n_vocab)
    return X, y, note_to_int, pitchnames, n_vocab

def create_model(input_shape, n_vocab):
    model = Sequential()
    model.add(LSTM(512, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(512))
    model.add(Dense(256, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab, activation="softmax"))
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model

def main(epochs=50, batch_size=64):
    with open(NOTES_FILE, "rb") as f:
        notes = pickle.load(f)
    X, y, note_to_int, pitchnames, n_vocab = prepare_sequences(notes)
    model = create_model((X.shape[1], X.shape[2]), n_vocab)

    os.makedirs(MODEL_DIR, exist_ok=True)
    mapping_path = os.path.join(MODEL_DIR, "note_to_int.pkl")
    with open(mapping_path, "wb") as f:
        pickle.dump(note_to_int, f)
    print(f"Saved mapping to {mapping_path}")

    checkpoint_path = os.path.join(MODEL_DIR, "weights-epoch{epoch:02d}-loss{loss:.4f}.hdf5")
    checkpoint = ModelCheckpoint(filepath=checkpoint_path, monitor="loss", verbose=1, save_best_only=True, mode="min")

    model.fit(X, y, epochs=epochs, batch_size=batch_size, callbacks=[checkpoint])
    final_model_path = os.path.join(MODEL_DIR, "final_model.h5")
    model.save(final_model_path)
    print("Training complete. Saved model to", final_model_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM on MIDI notes.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    main(epochs=args.epochs, batch_size=args.batch)
